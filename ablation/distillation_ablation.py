import os
import argparse
import csv
import random
import subprocess
import sys
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.datasets_txt import PairTxtDataset
from utils.metrics import compute_eer, tar_at_far
from utils.head import Arcface_Head

from models.stage1_mobileFacenet import MobileFaceNet
from models.resnet18_encoder import ResNet18Encoder
from models.stage2 import Stage2Fusion
from models.student_fusion import Stage2FusionStudent_BottleneckGate

DISTILL_VARIANTS = ("cls", "emb", "rel", "emb_rel", "full_no_ramp", "full")
BASELINE_WEIGHTS = {"dkd": 1.0, "fgd": 1.0, "semckd": 10.0, "rkd": 1.0, "sp": 1.0}
COMPARISON_VARIANTS = (*BASELINE_WEIGHTS, "full")
CONFIDENCE_SCALE_VARIANTS = ("full", "rel_uniform_matched", "rel_confidence_matched")
VARIANT_GROUPS = {"all": DISTILL_VARIANTS, "comparison": COMPARISON_VARIANTS,
                  "confidence_scale": CONFIDENCE_SCALE_VARIANTS}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


# -------------------------
# pair scores
# -------------------------
def build_pair_scores(feats: np.ndarray, labels: np.ndarray):
    feats = feats.astype(np.float32)
    labels = labels.astype(np.int64)
    sim = feats @ feats.T  # feats already L2-normalized => cosine
    n = labels.shape[0]
    i, j = np.triu_indices(n, k=1)
    scores = sim[i, j].astype(np.float32)
    pair_labels = (labels[i] == labels[j]).astype(np.int32)
    return scores, pair_labels


def get_tar_value(tar_ret):
    # tar_at_far: some impl returns float, some returns dict
    if isinstance(tar_ret, dict):
        return float(tar_ret.get("TAR", tar_ret.get("tar", 0.0)))
    return float(tar_ret)


@torch.no_grad()
def evaluate_eer_tar(cnn_palm, cnn_vein, fusion, loader, device, far_list,
                    classifier=None, ce_fn=None, desc="Val"):
    cnn_palm.eval()
    cnn_vein.eval()
    fusion.eval()

    feats, labs = [], []
    total_loss, correct, seen = 0.0, 0, 0

    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False)
    for palm, vein, y in pbar:
        palm = palm.to(device, non_blocking=True)
        vein = vein.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)

        fp = cnn_palm(palm, return_spatial=False)
        fv = cnn_vein(vein, return_spatial=False)
        z = fusion(fp, fv)
        z = F.normalize(z, dim=1)

        # loss & acc
        if classifier is not None and ce_fn is not None:
            logit = classifier(z, y_dev)
            total_loss += ce_fn(logit, y_dev).item() * palm.size(0)
            correct += (logit.argmax(1) == y_dev).sum().item()

        feats.append(z.cpu().numpy())
        labs.append(y.numpy())
        seen += palm.size(0)

    feats = np.vstack(feats)
    labs = np.concatenate(labs, axis=0)
    val_loss = total_loss / max(seen, 1)
    val_acc = correct / max(seen, 1)

    scores, pair_labels = build_pair_scores(feats, labs)

    pos = int((pair_labels == 1).sum())
    neg = int((pair_labels == 0).sum())
    if pos == 0 or neg == 0:
        msg = f"[WARN] Validation pairs invalid for EER/TAR: pos_pairs={pos}, neg_pairs={neg}."
        return float("nan"), [(far, float("nan")) for far in far_list], msg, val_loss, val_acc

    eer = compute_eer(scores, pair_labels, is_similarity=True)
    tar_list = []
    for far in far_list:
        tar_ret = tar_at_far(scores, pair_labels, far, is_similarity=True)
        tar_list.append((far, get_tar_value(tar_ret)))

    return float(eer), tar_list, "", val_loss, val_acc


# -------------------------
# KD losses (concise)
# -------------------------
def cosine_kd_per_sample(z_s, z_t):
    z_s = F.normalize(z_s, dim=1)
    z_t = F.normalize(z_t, dim=1)
    return 1.0 - (z_s * z_t).sum(dim=1)  # (B,)


def sim_matrix(z):
    z = F.normalize(z, dim=1)
    return z @ z.T


def weighted_relational_kd(z_s, z_t, w, *, normalize_weights=False, report_scale=False):
    """Match batch similarity matrices with confidence-product weights."""
    pair_weights = (w[:, None] * w[None, :]).detach()
    if normalize_weights:
        mean_weight = pair_weights.mean()
        # A batch with zero confidence mass has no pair preference.
        pair_weights = (torch.where(mean_weight > 0, pair_weights, 1.0)
                        / torch.where(mean_weight > 0, mean_weight, 1.0))
    loss = ((sim_matrix(z_s) - sim_matrix(z_t)).square() * pair_weights).mean()
    return (loss, pair_weights.mean()) if report_scale else loss


def batch_gram(features):
    features = features.flatten(1)
    return features @ features.T


def similarity_preserving_loss(z_student, z_teacher):
    student = F.normalize(batch_gram(z_student), dim=1)
    teacher = F.normalize(batch_gram(z_teacher.detach()), dim=1)
    return F.mse_loss(student, teacher)


def rkd_relations(embeddings):
    distances = torch.cdist(embeddings, embeddings, compute_mode="donot_use_mm_for_euclid_dist")
    mean_distance = distances.sum() / (distances > 0).sum().clamp_min(1)
    directions = F.normalize(embeddings[None, :, :] - embeddings[:, None, :], dim=-1)
    angles = directions @ directions.transpose(1, 2)
    return distances / mean_distance.clamp_min(1e-12), angles


def rkd_loss(z_student, z_teacher):
    student_distances, student_angles = rkd_relations(z_student)
    teacher_distances, teacher_angles = rkd_relations(z_teacher.detach())
    return (F.smooth_l1_loss(student_distances, teacher_distances)
            + 2.0 * F.smooth_l1_loss(student_angles, teacher_angles))


def dkd_loss(student_logits, teacher_logits, labels, temperature):
    def split_logits(logits):
        logits = logits / temperature
        target = logits.gather(1, labels[:, None])
        other = logits[~target_mask].reshape(logits.size(0), logits.size(1) - 1)
        return torch.cat([target, other.logsumexp(dim=1, keepdim=True)], dim=1), other

    target_mask = F.one_hot(labels, num_classes=student_logits.size(1)).bool()
    s_target, s_other = split_logits(student_logits)
    t_target, t_other = split_logits(teacher_logits.detach())
    target_loss = F.kl_div(F.log_softmax(s_target, dim=1), F.softmax(t_target, dim=1), reduction="batchmean")
    other_loss = F.kl_div(F.log_softmax(s_other, dim=1), F.softmax(t_other, dim=1), reduction="batchmean")
    return temperature ** 2 * (target_loss + 8.0 * other_loss)


def feature_taps(layers):
    features = [None] * len(layers)
    for index, layer in enumerate(layers):
        def save_feature(_module, _inputs, output, index=index):
            features[index] = output
        layer.register_forward_hook(save_feature)
    return features


class FGDFeatureLoss(nn.Module):
    """Apply the existing whole-ROI FGD adaptation at the last spatial layer."""

    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        self.align = (nn.Conv2d(student_channels, teacher_channels, 1)
                      if student_channels != teacher_channels else nn.Identity())
        self.context_masks = nn.ModuleList(nn.Conv2d(teacher_channels, 1, 1) for _ in range(2))
        middle = teacher_channels // 2
        self.context_projections = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(teacher_channels, middle, 1),
                nn.LayerNorm([middle, 1, 1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(middle, teacher_channels, 1),
            )
            for _ in range(2)
        )
        for mask, projection in zip(self.context_masks, self.context_projections):
            nn.init.kaiming_uniform_(mask.weight, mode="fan_in")
            nn.init.zeros_(projection[-1].weight)

    @staticmethod
    def attention(features):
        magnitudes = features.abs()
        spatial = magnitudes.mean(dim=1, keepdim=True).flatten(2)
        spatial = (spatial.size(-1) * F.softmax(spatial / 0.5, dim=2)).reshape_as(features[:, :1])
        channels = features.size(1) * F.softmax(magnitudes.mean(dim=(2, 3)) / 0.5, dim=1)
        return spatial, channels[:, :, None, None]

    def forward(self, student, teacher):
        teacher = teacher.detach()
        student = self.align(F.adaptive_avg_pool2d(student, teacher.shape[-2:]))
        spatial_s, channels_s = self.attention(student)
        spatial_t, channels_t = self.attention(teacher)
        # The full ROI is foreground because training has no bounding boxes.
        feature_loss = ((student - teacher).square() * spatial_t * channels_t).sum()
        mask_loss = (spatial_s - spatial_t).abs().sum() + (channels_s - channels_t).abs().sum()
        contextual = []
        for features, mask, projection in zip((student, teacher), self.context_masks, self.context_projections):
            weights = F.softmax(mask(features).flatten(2), dim=2).transpose(1, 2)
            context = (features.flatten(2) @ weights).unsqueeze(-1)
            contextual.append(features + projection(context))
        relation_loss = (contextual[0] - contextual[1]).square().sum()
        return (0.001 * feature_loss + 0.001 * mask_loss + 0.000005 * relation_loss) / student.size(0)


class SemCKDFeatureLoss(nn.Module):
    """Use per-sample attention to match each student layer to teacher layers."""

    def __init__(self, student_channels, teacher_channels, batch_size):
        super().__init__()
        dim = max(batch_size // 4, 1)
        self.queries = nn.ModuleList(self.make_projection(batch_size, dim) for _ in student_channels)
        self.keys = nn.ModuleList(self.make_projection(batch_size, dim) for _ in teacher_channels)
        self.regressors = nn.ModuleList(
            nn.ModuleList(self.make_regressor(s, t) for t in teacher_channels) for s in student_channels
        )

    @staticmethod
    def make_projection(batch_size, dim):
        return nn.Sequential(nn.Linear(batch_size, 2 * dim), nn.ReLU(inplace=True), nn.Linear(2 * dim, dim))

    @staticmethod
    def make_regressor(student_channels, teacher_channels):
        middle = 2 * teacher_channels
        return nn.Sequential(
            nn.Conv2d(student_channels, middle, 1, bias=False),
            nn.BatchNorm2d(middle),
            nn.ReLU(inplace=True),
            nn.Conv2d(middle, middle, 3, padding=1, bias=False),
            nn.BatchNorm2d(middle),
            nn.ReLU(inplace=True),
            nn.Conv2d(middle, teacher_channels, 1, bias=False),
        )

    def forward(self, student, teacher):
        teacher = [features.detach() for features in teacher]
        queries = torch.stack([F.normalize(proj(batch_gram(f)), dim=1) for proj, f in zip(self.queries, student)], dim=1)
        keys = torch.stack([F.normalize(proj(batch_gram(f)), dim=1) for proj, f in zip(self.keys, teacher)], dim=2)
        attention = F.softmax(queries @ keys, dim=2)
        loss = student[0].new_zeros(())
        for i, (student_features, regressors) in enumerate(zip(student, self.regressors)):
            for j, (teacher_features, regressor) in enumerate(zip(teacher, regressors)):
                shape = tuple(min(s, t) for s, t in zip(student_features.shape[-2:], teacher_features.shape[-2:]))
                predicted = regressor(F.adaptive_avg_pool2d(student_features, shape))
                target = F.adaptive_avg_pool2d(teacher_features, shape)
                per_sample = (predicted - target).square().flatten(1).mean(dim=1)
                loss = loss + (attention[:, i, j] * per_sample).mean()
        return loss / len(student)


def setup_spatial_distillation(variant, students, teachers, batch_size):
    losses, student_features, teacher_features = [], [], []
    for student, teacher in zip(students, teachers):
        if variant == "fgd":
            loss = FGDFeatureLoss(student.out_dim, teacher.out_dim)
            student_layers = (student.eca,)
            teacher_layers = (teacher.project,)
        else:
            loss = SemCKDFeatureLoss((32, 64, 64, student.out_dim), (64, 128, 256, teacher.out_dim), batch_size)
            student_layers = (student.conv_3, student.conv_4, student.conv_5, student.eca)
            backbone = teacher.backbone
            teacher_layers = (backbone.layer1, backbone.layer2, backbone.layer3, teacher.project)
        losses.append(loss)
        student_features.append(feature_taps(student_layers))
        teacher_features.append(feature_taps(teacher_layers))
    return nn.ModuleList(losses), student_features, teacher_features


def ramp(epoch, ramp_epochs):
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, epoch / float(ramp_epochs))


def safe_torch_load(path, device):
    # Avoid torch.load warning in newer PyTorch if possible
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def audit_summary(split, labels, predictions, confidence, training_weights, threshold):
    wrong = predictions != labels
    high = confidence >= threshold
    high_wrong = high & wrong

    def pair_mass(weights):
        return max(0.0, float((weights.sum() ** 2 - weights @ weights) / 2))

    count = len(labels)
    other_count = count - int(high_wrong.sum())
    total_pairs = count * (count - 1) // 2
    affected_pairs = total_pairs - other_count * (other_count - 1) // 2
    total_weight = pair_mass(training_weights)
    affected_weight = max(0.0, total_weight - pair_mass(training_weights[~high_wrong]))
    return {
        "split": split,
        "high_conf_threshold": threshold,
        "samples": count,
        "wrong": int(wrong.sum()),
        "high_conf": int(high.sum()),
        "high_conf_wrong": int(high_wrong.sum()),
        "high_conf_wrong_fraction": float(high_wrong.mean()),
        "error_rate_among_high_conf": float(high_wrong.sum() / high.sum()) if high.any() else None,
        "mean_training_weight_high_conf_wrong": float(training_weights[high_wrong].mean()) if high_wrong.any() else None,
        "mean_training_weight_other": float(training_weights[~high_wrong].mean()) if (~high_wrong).any() else None,
        "pair_fraction_touching_high_conf_wrong": affected_pairs / total_pairs if total_pairs else None,
        "pair_weight_fraction_touching_high_conf_wrong": affected_weight / total_weight if total_weight > 0 else None,
    }


@torch.inference_mode()
def audit_teacher(args, splits, palm_encoder, vein_encoder, fusion, classifier, device):
    output_dir = Path(args.save_dir)
    prediction_path = output_dir / "teacher_predictions.csv"
    summaries = []
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "palm", "vein", "true_label", "predicted_label",
                         "confidence", "true_label_probability", "training_confidence", "high_conf_wrong"])
        for name, dataset in splits:
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.test_num_workers)
            split_rows = []
            offset = 0
            for palm, vein, y in tqdm(loader, desc=f"Teacher audit ({name})"):
                y = y.to(device)
                embedding = fusion(palm_encoder(palm.to(device)), vein_encoder(vein.to(device)))
                # The diagnostic prediction has no label-dependent angular margin.
                probabilities = F.softmax(classifier(embedding), dim=1)
                confidence, predicted = probabilities.max(dim=1)
                true_probability = probabilities.gather(1, y[:, None]).squeeze(1)
                training_confidence = F.softmax(classifier(embedding, y), dim=1).amax(dim=1)
                rows = zip(y.tolist(), predicted.tolist(), confidence.tolist(),
                           true_probability.tolist(), training_confidence.tolist())
                for label, prediction, conf, true_prob, train_conf in rows:
                    palm_path, vein_path, _ = dataset.samples[offset]
                    split_rows.append((label, prediction, conf, train_conf))
                    writer.writerow([name, palm_path, vein_path, label, prediction, conf, true_prob,
                                     train_conf, int(prediction != label and conf >= args.high_conf_threshold)])
                    offset += 1
            labels, predictions, confidences, weights = np.asarray(split_rows, dtype=np.float64).T
            summaries.append(audit_summary(name, labels, predictions, confidences, weights,
                                           args.high_conf_threshold))
    summary_path = output_dir / "teacher_confidence_audit.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Teacher audit saved: {prediction_path} and {summary_path}")


def main():
    parser = argparse.ArgumentParser("Distill MobileFaceNet student from ResNet18 teacher")
    parser.add_argument("--mode", choices=["train", "test", "teacher_audit"], default="train")
    parser.add_argument("--variant", choices=[*DISTILL_VARIANTS, *BASELINE_WEIGHTS,
                        *CONFIDENCE_SCALE_VARIANTS[1:], *VARIANT_GROUPS])
    parser.add_argument("--high_conf_threshold", type=float, default=0.9)
    parser.add_argument("--train_list", type=str, default="data_txt/polyu_phase2_train.txt")
    parser.add_argument("--val_list", type=str, default="data_txt/polyu_phase2_val.txt")
    parser.add_argument("--teacher_ckpt", type=str, default="outputs/polyu_models/stage2_best.pth")
    parser.add_argument("--save_dir", type=str, default="outputs/models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)

    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--far_list", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])

    # distill weights
    parser.add_argument("--lambda_emb", type=float, default=2.0)
    parser.add_argument("--lambda_rel", type=float, default=2.0)
    parser.add_argument("--lambda_cls", type=float, default=1.0)
    parser.add_argument("--ramp_epochs", type=int, default=20)
    parser.add_argument("--lambda_baseline", type=float, help="Override the selected baseline loss weight")
    parser.add_argument("--dkd_temperature", type=float, default=4.0)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--palm_list", type=str, default=None)
    parser.add_argument("--vein_list", type=str, default=None)
    parser.add_argument("--pair_txt", type=str, default=None)
    parser.add_argument("--test_batch_size", type=int, default=32)
    parser.add_argument("--test_num_workers", type=int, default=4)
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--failure_csv", default=None)
    parser.add_argument("--top_k", type=int, default=100)
    args = parser.parse_args()
    if args.mode == "teacher_audit":
        if args.variant is not None:
            parser.error("Teacher audit does not take --variant")
        if not 0 <= args.high_conf_threshold <= 1:
            parser.error("--high_conf_threshold must lie in [0, 1]")
    elif args.variant is None:
        parser.error("--variant is required for training or testing")
    if args.mode == "test":
        if args.variant in VARIANT_GROUPS:
            parser.error("Test one variant and checkpoint at a time")
        for name in ("ckpt", "palm_list", "vein_list", "pair_txt"):
            if not getattr(args, name):
                parser.error(f"--{name} is required in test mode")
        command = [
            sys.executable, str(ROOT / "test.py"),
            "--backbone", "mobilefacenet",
            "--ckpt", args.ckpt,
            "--palm_list", args.palm_list,
            "--vein_list", args.vein_list,
            "--pair_txt", args.pair_txt,
            "--batch_size", str(args.test_batch_size),
            "--num_workers", str(args.test_num_workers),
            "--top_k", str(args.top_k),
        ]
        if args.out_csv:
            command.extend(["--out_csv", args.out_csv])
        if args.failure_csv:
            command.extend(["--failure_csv", args.failure_csv])
        subprocess.run(command, cwd=ROOT, check=True)
        return

    if args.variant in VARIANT_GROUPS:
        if args.run_name:
            parser.error("--run_name requires a single variant")
        if args.lambda_baseline is not None:
            parser.error("--lambda_baseline requires a single baseline variant")
        for variant in VARIANT_GROUPS[args.variant]:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--variant", variant], cwd=ROOT, check=True)
        return

    is_baseline = args.variant in BASELINE_WEIGHTS
    if args.lambda_baseline is not None and (not is_baseline or not args.lambda_baseline >= 0):
        parser.error("--lambda_baseline requires a baseline variant and a nonnegative weight")
    if args.variant == "dkd" and not args.dkd_temperature > 0:
        parser.error("--dkd_temperature must be positive")
    baseline_weight = BASELINE_WEIGHTS.get(args.variant, 0.0) if args.lambda_baseline is None else args.lambda_baseline
    use_emb, use_rel, use_confidence, use_ramp = {
        "cls": (False, False, False, False),
        "emb": (True, False, False, True),
        "rel": (False, True, False, True),
        "emb_rel": (True, True, False, True),
        "full_no_ramp": (True, True, True, False),
        **{variant: (True, True, True, True) for variant in CONFIDENCE_SCALE_VARIANTS},
    }.get(args.variant, (False, False, False, True))
    run_prefix = "teacher_audit" if args.mode == "teacher_audit" else f"distill_{args.variant}"
    run_name = args.run_name or f"{run_prefix}_seed{args.seed}"
    args.save_dir = os.path.join(args.save_dir, run_name) if run_name else args.save_dir
    os.makedirs(args.save_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------
    # num_classes from train_list
    # -------------------------
    label_set = set()
    with open(args.train_list, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 3:
                label_set.add(int(p[2]))
    num_classes = max(label_set) + 1 if label_set else 0
    if args.variant == "dkd" and num_classes < 2:
        parser.error("DKD requires at least two output classes")
    print(f"[Info] num_classes = {num_classes}")

    # -------------------------
    # transforms (match teacher style)
    # -------------------------
    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    train_transform = tf_val if args.mode == "teacher_audit" else tf_train
    train_set = PairTxtDataset(args.train_list, transform_palm=train_transform, transform_vein=train_transform)
    val_set = PairTxtDataset(args.val_list, transform_palm=tf_val, transform_vein=tf_val)
    if args.mode == "teacher_audit":
        if not train_set or not val_set:
            parser.error("Teacher audit requires nonempty training and validation lists")
        if not {label for _, _, label in val_set.samples}.issubset(label_set):
            parser.error("Teacher audit requires validation labels from the training classes")

    # -------------------------
    # Teacher: ResNet18 + Stage2Fusion + classifier (all in ckpt)
    # -------------------------
    cnn_palm_T = ResNet18Encoder(input_channel=3, input_size=224).to(device)
    cnn_vein_T = ResNet18Encoder(input_channel=3, input_size=224).to(device)
    feat_dim_T = cnn_palm_T.out_dim

    fusion_T = Stage2Fusion(in_dim_global=feat_dim_T, out_dim_final=512, final_l2norm=True).to(device)
    classifier_T = Arcface_Head(embedding_size=512, num_classes=num_classes, s=30.0, m=0.20).to(device)

    ckpt = safe_torch_load(args.teacher_ckpt, device)
    if ckpt.get("backbone") and ckpt.get("backbone") != "resnet18":
        print(f"[WARN] teacher checkpoint backbone is {ckpt.get('backbone')}, expected resnet18")
    cnn_palm_T.load_state_dict(ckpt["cnn_palm"], strict=True)
    cnn_vein_T.load_state_dict(ckpt["cnn_vein"], strict=True)
    fusion_T.load_state_dict(ckpt["fusion"], strict=True)
    classifier_T.load_state_dict(ckpt["classifier"], strict=True)

    for m in [cnn_palm_T, cnn_vein_T, fusion_T, classifier_T]:
        m.eval()
        for p in m.parameters():
            p.requires_grad = False

    if args.mode == "teacher_audit":
        audit_teacher(args, (("train", train_set), ("val", val_set)),
                      cnn_palm_T, cnn_vein_T, fusion_T, classifier_T, device)
        return

    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, "runs_distill", run_name))
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=4, pin_memory=True, worker_init_fn=seed_worker,
        generator=make_generator(args.seed)
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True, worker_init_fn=seed_worker,
        generator=make_generator(args.seed + 1)
    )

    # -------------------------
    # Student: MobileFaceNet + bottleneck-gated fusion + classifier
    # -------------------------
    cnn_palm_S = MobileFaceNet(input_channel=3, input_size=224).to(device)
    cnn_vein_S = MobileFaceNet(input_channel=3, input_size=224).to(device)
    feat_dim_S = cnn_palm_S.out_dim

    fusion_S = Stage2FusionStudent_BottleneckGate(
        in_dim_global=feat_dim_S, out_dim_final=512, bottleneck=128, gate_hidden=32, final_l2norm=True
    ).to(device)
    classifier_S = Arcface_Head(embedding_size=512, num_classes=num_classes, s=30.0, m=0.20).to(device)

    spatial_losses = nn.ModuleList()
    if args.variant in {"fgd", "semckd"}:
        with torch.random.fork_rng(devices=[]):
            spatial_losses, student_features, teacher_features = setup_spatial_distillation(
                args.variant, (cnn_palm_S, cnn_vein_S), (cnn_palm_T, cnn_vein_T), args.batch_size
            )
        spatial_losses.to(device)

    clipped_params = (list(cnn_palm_S.parameters()) + list(cnn_vein_S.parameters())
                      + list(fusion_S.parameters()) + list(spatial_losses.parameters()))
    optimizer = torch.optim.AdamW(clipped_params + list(classifier_S.parameters()), lr=args.lr, weight_decay=args.wd)
    ce = nn.CrossEntropyLoss()

    best_eer = 1e9
    best_path = os.path.join(args.save_dir, "student_best_distill.pth")
    conf_stats_path = os.path.join(args.save_dir, "teacher_confidence_stats.csv")
    val_metrics_path = os.path.join(args.save_dir, "val_metrics.csv")
    report_scale = args.variant in CONFIDENCE_SCALE_VARIANTS
    if report_scale:
        scale_path = Path(args.save_dir) / "relation_scale.csv"
        scale_path.write_text("epoch,mean_pair_weight,mean_rel_loss,lambda_rel,mean_rel_contribution\n", encoding="utf-8")
    with open(conf_stats_path, "w", encoding="utf-8") as f:
        f.write("epoch,count,mean,std,min,p10,p50,p90,max\n")
    with open(val_metrics_path, "w", encoding="utf-8") as f:
        f.write("epoch,loss,acc,eer,tar_1e-03,tar_1e-04,tar_1e-05\n")

    # -------------------------
    # Train
    # -------------------------
    for epoch in range(1, args.epochs + 1):
        cnn_palm_S.train()
        cnn_vein_S.train()
        fusion_S.train()
        classifier_S.train()

        w = ramp(epoch, args.ramp_epochs) if use_ramp else 1.0
        lam_emb = args.lambda_emb * w if use_emb else 0.0
        lam_rel = args.lambda_rel * w if use_rel else 0.0

        epoch_loss = 0.0
        epoch_cls = 0.0
        epoch_emb = 0.0
        epoch_rel = 0.0
        epoch_pair_weight = 0.0
        epoch_baseline = 0.0
        correct = 0
        seen = 0
        conf_values = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        for palm, vein, y in pbar:
            palm = palm.to(device, non_blocking=True)
            vein = vein.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # ---- teacher forward (no grad) ----
            z_T = None
            conf = None
            if use_emb or use_rel or is_baseline:
                with torch.no_grad():
                    fp_T = cnn_palm_T(palm, return_spatial=False)
                    fv_T = cnn_vein_T(vein, return_spatial=False)
                    z_T = fusion_T(fp_T, fv_T)
                    if use_emb or use_rel or args.variant == "dkd":
                        logit_T = classifier_T(z_T, y)
                    if use_emb or use_rel:
                        conf = F.softmax(logit_T, dim=1).max(dim=1).values.clamp(0.0, 1.0)
                        conf_values.append(conf.detach().cpu().numpy())

            # ---- student forward ----
            fp_S = cnn_palm_S(palm, return_spatial=False)
            fv_S = cnn_vein_S(vein, return_spatial=False)
            z_S = fusion_S(fp_S, fv_S)

            logit_S = classifier_S(z_S, y)
            loss_cls = ce(logit_S, y)

            loss_emb = torch.zeros((), device=device)
            if use_emb:
                emb_per = cosine_kd_per_sample(z_S, z_T)
                loss_emb = (
                    (emb_per * conf).sum() / (conf.sum() + 1e-6)
                    if use_confidence else emb_per.mean()
                )

            loss_rel = torch.zeros((), device=device)
            if use_rel:
                use_pair_confidence = use_confidence and args.variant != "rel_uniform_matched"
                rel_weights = conf if use_pair_confidence else torch.ones_like(conf)
                if report_scale:
                    loss_rel, mean_weight = weighted_relational_kd(
                        z_S, z_T, rel_weights, normalize_weights=args.variant == "rel_confidence_matched",
                        report_scale=True
                    )
                    epoch_pair_weight += mean_weight.item() * y.size(0)
                else:
                    loss_rel = weighted_relational_kd(z_S, z_T, rel_weights)

            loss = args.lambda_cls * loss_cls + lam_emb * loss_emb + lam_rel * loss_rel
            if is_baseline:
                if args.variant == "rkd":
                    baseline_loss = rkd_loss(z_S, z_T)
                elif args.variant == "sp":
                    baseline_loss = similarity_preserving_loss(z_S, z_T)
                elif args.variant == "dkd":
                    baseline_loss = dkd_loss(logit_S, logit_T, y, args.dkd_temperature)
                elif args.variant == "fgd":
                    baseline_loss = sum(loss_fn(s[0], t[0]) for loss_fn, s, t in
                                        zip(spatial_losses, student_features, teacher_features)) / len(spatial_losses)
                else:
                    baseline_loss = sum(loss_fn(s, t) for loss_fn, s, t in
                                        zip(spatial_losses, student_features, teacher_features)) / len(spatial_losses)
                loss = loss + w * baseline_weight * baseline_loss
                epoch_baseline += baseline_loss.detach().item() * y.size(0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clipped_params, 1.0)
            optimizer.step()

            bs = palm.size(0)
            epoch_loss += loss.item() * bs
            epoch_cls += loss_cls.item() * bs
            epoch_emb += loss_emb.item() * bs
            epoch_rel += loss_rel.item() * bs
            correct += (logit_S.argmax(1) == y).sum().item()
            seen += bs

            pbar.set_postfix(loss=f"{loss.item():.4f}", kd_w=f"{w:.2f}", emb=f"{lam_emb:.2f}", rel=f"{lam_rel:.2f}")

        avg_loss = epoch_loss / max(seen, 1)
        train_acc = correct / max(seen, 1)
        if conf_values:
            conf_epoch = np.concatenate(conf_values)
            with open(conf_stats_path, "a", encoding="utf-8") as f:
                f.write(
                    f"{epoch},{conf_epoch.size},{conf_epoch.mean():.6f},{conf_epoch.std():.6f},"
                    f"{conf_epoch.min():.6f},{np.percentile(conf_epoch, 10):.6f},"
                    f"{np.percentile(conf_epoch, 50):.6f},{np.percentile(conf_epoch, 90):.6f},"
                    f"{conf_epoch.max():.6f}\n"
                )
            if epoch == args.epochs:
                np.save(os.path.join(args.save_dir, "teacher_confidence_last_epoch.npy"), conf_epoch)
        print(f"Epoch [{epoch}/{args.epochs}] avg_loss={avg_loss:.4f} acc={train_acc*100:.2f}% | kd_w={w:.2f}")
        writer.add_scalar("train/loss", avg_loss, epoch)
        writer.add_scalar("train/loss_cls", epoch_cls / max(seen, 1), epoch)
        writer.add_scalar("train/loss_emb", epoch_emb / max(seen, 1), epoch)
        writer.add_scalar("train/loss_rel", epoch_rel / max(seen, 1), epoch)
        if report_scale:
            mean_rel_loss = epoch_rel / max(seen, 1)
            with scale_path.open("a", encoding="utf-8") as stream:
                csv.writer(stream).writerow([epoch, epoch_pair_weight / max(seen, 1), mean_rel_loss,
                                             lam_rel, lam_rel * mean_rel_loss])
        if is_baseline:
            writer.add_scalar(f"train/loss_{args.variant}", epoch_baseline / max(seen, 1), epoch)
        writer.add_scalar("train/acc", train_acc, epoch)

        # ---- eval every N epochs ----
        if epoch % args.eval_every == 0:
            eer, tar_list, warn, v_loss, v_acc = evaluate_eer_tar(
                cnn_palm_S, cnn_vein_S, fusion_S, val_loader, device, args.far_list,
                classifier=classifier_S, ce_fn=ce, desc=f"Val@{epoch}"
            )
            writer.add_scalar("val/loss", v_loss, epoch)
            writer.add_scalar("val/acc", v_acc, epoch)

            if warn:
                print(warn)
                print(f"[VAL] Epoch {epoch}: loss={v_loss:.4f} acc={v_acc*100:.2f}% EER=NaN")
            else:
                tar_str = " ".join([f"TAR@FAR={far:.0e}:{tar*100:.2f}%" for far, tar in tar_list])
                tar_dict = {far: tar for far, tar in tar_list}
                with open(val_metrics_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"{epoch},{v_loss:.8f},{v_acc:.8f},{eer:.8f},"
                        f"{tar_dict.get(1e-3, float('nan')):.8f},"
                        f"{tar_dict.get(1e-4, float('nan')):.8f},"
                        f"{tar_dict.get(1e-5, float('nan')):.8f}\n"
                    )
                writer.add_scalar("val/EER", eer, epoch)
                for far, tar in tar_list:
                    writer.add_scalar(f"val/TAR@FAR_{far:.0e}", tar, epoch)
                print(f"[VAL] Epoch {epoch}: loss={v_loss:.4f} acc={v_acc*100:.2f}% EER={eer*100:.2f}% | {tar_str}")

                if eer < best_eer:
                    best_eer = eer
                    torch.save({
                        "teacher_backbone": "resnet18",
                        "teacher_fusion": "stage2",
                        "student_backbone": "mobilefacenet",
                        "student_fusion": "bottleneck_gate",
                        "distill_variant": args.variant,
                        "training_args": vars(args),
                        "baseline_weight": baseline_weight,
                        "cnn_palm": cnn_palm_S.state_dict(),
                        "cnn_vein": cnn_vein_S.state_dict(),
                        "fusion": fusion_S.state_dict(),
                        "classifier": classifier_S.state_dict(),
                        "epoch": epoch,
                        "best_eer": best_eer
                    }, best_path)
                    print(f"[SAVE] best_eer={best_eer*100:.2f}% -> {best_path}")

    last_path = os.path.join(args.save_dir, "student_last_distill.pth")
    torch.save({
        "teacher_backbone": "resnet18",
        "teacher_fusion": "stage2",
        "student_backbone": "mobilefacenet",
        "student_fusion": "bottleneck_gate",
        "distill_variant": args.variant,
        "training_args": vars(args),
        "baseline_weight": baseline_weight,
        "cnn_palm": cnn_palm_S.state_dict(),
        "cnn_vein": cnn_vein_S.state_dict(),
        "fusion": fusion_S.state_dict(),
        "classifier": classifier_S.state_dict(),
        "epoch": args.epochs,
        "best_eer": best_eer
    }, last_path)
    writer.close()
    print(f"[DONE] last={last_path}, best={best_path}")


if __name__ == "__main__":
    main()
