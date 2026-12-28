# Lightweight Palmprint and Palm-Vein Verification via Cross-Modal Fusion and Knowledge Distillation

This repository provides the official PyTorch implementation of an asymmetric teacher–student framework for multimodal palmprint and palm-vein verification.

- **Teacher network**: Dual-branch ImageNet-initialized ResNet-18 encoders paired with symmetric Cross-Modal Attention (CMA) and Channel-Adaptive Fusion (CAF).
- **Student network**: Dual-branch lightweight MobileFaceNet encoders enhanced with Efficient Channel Attention (ECA) and a compact Bottleneck-Gated Fusion (BGF) head.
- **Knowledge distillation**: Frozen-teacher training combining ArcFace classification supervision with teacher-confidence-weighted feature distillation, batch-wise relational similarity distillation, and linear ramp-up scheduling.

## Repository Structure

```text
.
├── models/
│   ├── resnet18_encoder.py               # Teacher ResNet-18 branch encoder (256-D)
│   ├── stage1_mobileFacenet.py           # Student MobileFaceNet + ECA branch encoder (256-D)
│   ├── stage2.py                         # Teacher fusion module: CMA + CAF (512-D)
│   └── student_fusion.py                 # Student fusion head: Bottleneck-Gated Fusion (512-D)
├── utils/
│   ├── datasets_txt.py                   # Single-modality and paired dataset loaders
│   ├── head.py                           # Additive angular margin (ArcFace) classification head
│   ├── metrics.py                        # ROC/AUC, EER, and TAR@FAR verification metrics
│   └── protocol_stats.py                 # Split verification and genuine/impostor pair statistics
├── ablation/
│   ├── teacher_fusion_ablation.py        # Teacher fusion ablations (Concat / CMA / CAF / Full)
│   ├── student_architecture_ablation.py  # Student encoder & fusion head ablations (ECA / BGF / CAF)
│   └── distillation_ablation.py          # KD objective, confidence-scale, and KD baseline comparisons
├── prepare_data_txt.py                   # Deterministic identity-disjoint split generator & verifier
├── train_teacher.py                      # Stage 1 (unimodal) and Stage 2 (fusion) teacher training
├── train_student.py                      # Stage 3 confidence-weighted knowledge distillation training
├── test.py                               # Open-set held-out verification evaluation
├── lightweight_metrics.py                # Params, FLOPs, FP32 size, and GPU/CPU latency benchmark
├── requirements.txt                      # Python package dependencies
├── .gitignore
└── README.md
```

## 1. Environment Setup

Use a 64-bit Conda installation (Python 3.11) on Linux or Windows, and execute all commands from the repository root:

```sh
conda create -n pvf python=3.11 pip -y
conda activate pvf
```

Install a matching PyTorch and Torchvision build:

```sh
# CUDA 11.8 (NVIDIA GPU with compatible driver)
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

```sh
# CPU only
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Install project dependencies and verify the installation:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
python train_teacher.py --help
python train_student.py --help
python test.py --help
```

## 2. Dataset Preparation

Obtain the datasets from their original providers under their respective licenses. Place the prepared Region of Interest (ROI) images under `data/` using the layout below. Paired palmprint and palm-vein samples must share identical relative filenames, and file/directory names must not contain spaces.

| Dataset | Expected directory layout under `data/` | Reference source |
| --- | --- | --- |
| Tongji | `tongji/palm_session1/<palm>/`, `tongji/palm_session2/<palm>/`, `tongji/vein_session1/<palm>/`, `tongji/vein_session2/<palm>/` (e.g., `0001/01.bmp`) | [Palmprint release](https://cslinzhang.github.io/ContactlessPalm/) / [Palm-vein paper](https://www.mdpi.com/2073-8994/10/4/78) |
| CUMT-HMD | `CUMT/palmprint/<palm>/` and `CUMT/palmvein/<palm>/` (e.g., `001/001_0.jpg`) | [Dataset paper](https://html.rhhz.net/tis/html/202310002.htm) |
| PolyU Multispectral | `PolyU/Red/<palm>/` (palmprint) and `PolyU/NIR/<palm>/` (palm vein) (e.g., `0001/1_01_s.jpg`) | [PolyU documentation](https://archive.ph/3ka1f) |
| CASIA Multispectral | `CASIA/vi/<person>_<side>/` and `CASIA/ir/<person>_<side>/` (e.g., `001_l/001_l_01_roi.jpg`) | [CASIA dataset page](https://biometrics.idealtest.org/dbDetailForUser.do?id=5#/datasetDetail/6) |

- Tongji, CUMT-HMD, and PolyU use their official ROI images; CASIA uses offline-extracted ROI crops placed in the directory structure above.
- For flat Tongji ROI files numbered with five digits, group each consecutive block of 10 images into a four-digit palm directory per session (`00001.bmp` -> `0001/01.bmp`, `00010.bmp` -> `0001/10.bmp`, `00011.bmp` -> `0002/01.bmp`) identically for both modalities.

## 3. Generate and Verify Dataset Splits

Run [prepare_data_txt.py](prepare_data_txt.py) to generate single-modality and paired manifests in `data_txt/`. Passing `--verify-reference` validates the SHA-256 digest of all five generated manifests per dataset before writing them.

```sh
# Generate and verify splits for all four datasets
python prepare_data_txt.py --verify-reference

# Generate and verify a single dataset (CASIA | CUMT | PolyU | tongji)
python prepare_data_txt.py --dataset tongji --verify-reference
```

With fixed split seed `42`, 80% of identity groups form the development set (train/val) and 20% are held out for strictly identity-disjoint open-set testing. Within each development class having at least 4 pairs, `max(2, round(0.1 * n))` pairs (capped at `n - 1`) are assigned to validation and the rest to training.

| Dataset | Test-split grouping unit | Train / Val / Test classes | Train / Val / Test pairs | Test genuine / impostor pairs |
| --- | --- | --- | --- | --- |
| Tongji | Palm ID (across both sessions) | 480 / 480 / 120 | 8,640 / 960 / 2,400 | 22,800 / 2,856,000 |
| CUMT-HMD | Subject (one right palm each) | 232 / 232 / 58 | 1,856 / 464 / 580 | 2,610 / 165,300 |
| PolyU | Palm ID | 400 / 400 / 100 | 4,000 / 800 / 1,200 | 6,600 / 712,800 |
| CASIA | Subject prefix (left & right together) | 160 / 160 / 40 | 640 / 320 / 240 | 600 / 28,080 |

Verify class counts, train/test disjointness, and verification pair counts with [utils/protocol_stats.py](utils/protocol_stats.py):

```sh
python utils/protocol_stats.py \
  --pair-list tongji:train=data_txt/tongji_phase2_train.txt \
  --pair-list tongji:val=data_txt/tongji_phase2_val.txt \
  --pair-list tongji:test=data_txt/tongji_phase2_test.txt
```

## 4. Model Training

### Pretrained teacher initialization

Download the Torchvision ResNet-18 ImageNet-1K V1 weights to `pretrain/resnet18_imagenet1k_v1.pth`:

```sh
python -c "from pathlib import Path; from torch.hub import download_url_to_file; p = Path('pretrain/resnet18_imagenet1k_v1.pth'); p.parent.mkdir(exist_ok=True); download_url_to_file('https://download.pytorch.org/models/resnet18-f37072fd.pth', str(p), hash_prefix='f37072fd')"
```

### Three-stage training configuration

All input ROIs are resized to `224 x 224`, converted to 3-channel grayscale, and normalized with mean `0.5` and std `0.5` per channel. Training applies random rotation (`±10°`), translation (`±10%`), and brightness/contrast jitter (`0.2`). Both teacher and student output 512-D L2-normalized verification embeddings; the ArcFace head is used only during training.

| Stage | Modules | Optimization | Selection criterion |
| --- | --- | --- | --- |
| Stage 1 (Teacher unimodal) | [ResNet18Encoder](models/resnet18_encoder.py) + [Arcface_Head](utils/head.py) | Up to 50 epochs, batch size 32, SGD (`lr=1e-2`, momentum `0.9`, wd `1e-4`), cosine annealing, ArcFace `s=32, m=0.25`. | Highest validation accuracy (early-stopping patience 15). |
| Stage 2 (Teacher fusion) | Stage 1 encoders + [Stage2Fusion](models/stage2.py) (CMA + CAF) + [Arcface_Head](utils/head.py) | Up to 50 epochs, batch size 32, Adam (`enc_lr=1e-4`, `head_lr=1e-3`, wd `1e-4`), cosine annealing, ArcFace `s=30, m=0.20`. | Highest validation accuracy (early-stopping patience 15). |
| Stage 3 (Student distillation) | [MobileFaceNet](models/stage1_mobileFacenet.py) (+ECA) + [Stage2FusionStudent_BottleneckGate](models/student_fusion.py) (BGF) + [Arcface_Head](utils/head.py) | Frozen teacher, AdamW (`lr=1e-3`, wd `1e-4`), `lambda_cls=1.0`, `lambda_emb=2.0`, `lambda_rel=2.0`, confidence weighting, 20-epoch linear ramp-up, ArcFace `s=30, m=0.20`. | Lowest validation EER (evaluated every 5 epochs). |

### Manifest filename prefixes

| Dataset | Single-modality manifest prefix | Paired manifest prefix |
| --- | --- | --- |
| Tongji | `tongji` | `tongji` |
| CUMT-HMD | `CUMT` | `CUMT` |
| PolyU | `PolyU` | `polyu` |
| CASIA | `CASIA` | `CASIA` |

### Train teacher and student

Example on **Tongji** with random seed `42` (repeat with `--seed 44` and `--seed 46` for three-seed runs, or substitute the manifest prefixes above for `CUMT`, `PolyU`, or `CASIA`):

```sh
# Stage 1 + Stage 2: Teacher training
python train_teacher.py \
  --backbone resnet18 \
  --pretrained_path pretrain/resnet18_imagenet1k_v1.pth \
  --list_file_palm data_txt/tongji_palmprint_list.txt \
  --list_file_vein data_txt/tongji_palmvein_list.txt \
  --phase2_train data_txt/tongji_phase2_train.txt \
  --phase2_val data_txt/tongji_phase2_val.txt \
  --save_dir outputs/teacher_resnet18 \
  --run_name tongji_seed42 \
  --seed 42
```

Teacher checkpoints (`cnn_palm_phase1_best_demo.pth`, `cnn_vein_phase1_best_demo.pth`, `stage2_best.pth`) are saved under `outputs/teacher_resnet18/tongji_seed42/`. Pass `--skip_stage1` to reuse existing Stage 1 checkpoints in the same run directory, or `--pretrained_path=` for random initialization.

```sh
# Stage 3: Student knowledge distillation
python train_student.py \
  --train_list data_txt/tongji_phase2_train.txt \
  --val_list data_txt/tongji_phase2_val.txt \
  --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --save_dir outputs/student_mobilefacenet \
  --run_name tongji_seed42 \
  --seed 42 \
  --epochs 50 \
  --batch_size 32 \
  --eval_every 5 \
  --lr 0.001 \
  --wd 0.0001 \
  --lambda_cls 1.0 \
  --lambda_emb 2.0 \
  --lambda_rel 2.0 \
  --ramp_epochs 20
```

Student training saves `student_best_distill.pth`, `student_last_distill.pth`, `val_metrics.csv`, `teacher_confidence_stats.csv`, and TensorBoard logs under `outputs/student_mobilefacenet/tongji_seed42/`.

## 5. Open-Set Verification Evaluation

Evaluate trained checkpoints on the held-out test set using [test.py](test.py). It computes pairwise cosine similarity over all distinct unordered test sample pairs and reports AUC, EER, ACC@EER, and TAR at FAR `1e-5`, `1e-4`, `1e-3`, `1e-2`, and `1e-1` for palm-vein-only, palmprint-only, and fused embeddings.

```sh
# Evaluate distilled student
python test.py \
  --backbone mobilefacenet \
  --fusion bottleneck_gate \
  --ckpt outputs/student_mobilefacenet/tongji_seed42/student_best_distill.pth \
  --palm_list data_txt/tongji_palmprint_list.txt \
  --vein_list data_txt/tongji_palmvein_list.txt \
  --pair_txt data_txt/tongji_phase2_test.txt \
  --out_csv outputs/student_eval_tongji_seed42.csv

# Evaluate fusion teacher
python test.py \
  --backbone resnet18 \
  --fusion stage2 \
  --ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --palm_list data_txt/tongji_palmprint_list.txt \
  --vein_list data_txt/tongji_palmvein_list.txt \
  --pair_txt data_txt/tongji_phase2_test.txt \
  --out_csv outputs/teacher_eval_tongji_seed42.csv
```

Use a new `--out_csv` path per independent evaluation (results are appended per modality row). Add `--device cpu --num_workers 0` for CPU-only evaluation.

## 6. Ablation Studies and Knowledge Distillation Comparisons

Each script under `ablation/` supports both `--mode train` (default) and `--mode test`, and exposes full CLI options via `--help`.

### 6.1 Teacher fusion module ablation

[ablation/teacher_fusion_ablation.py](ablation/teacher_fusion_ablation.py) evaluates `concat_linear`, `cross_attention` (+CMA), `channel_adaptive` (+CAF), and `full` (CMA + CAF). Passing `--variant all` runs all four sequentially.

```sh
python ablation/teacher_fusion_ablation.py \
  --variant all \
  --list_file_palm data_txt/tongji_palmprint_list.txt \
  --list_file_vein data_txt/tongji_palmvein_list.txt \
  --phase2_train data_txt/tongji_phase2_train.txt \
  --phase2_val data_txt/tongji_phase2_val.txt \
  --save_dir outputs/ablation_teacher/tongji \
  --seed 42

python ablation/teacher_fusion_ablation.py \
  --mode test \
  --variant full \
  --ckpt outputs/ablation_teacher/tongji/teacher_fusion_full_seed42/stage2_best.pth \
  --palm_list data_txt/tongji_palmprint_list.txt \
  --vein_list data_txt/tongji_palmvein_list.txt \
  --pair_txt data_txt/tongji_phase2_test.txt \
  --out_csv outputs/ablation_teacher/tongji/full_seed42_test.csv
```

### 6.2 Student architecture and fusion head ablation

[ablation/student_architecture_ablation.py](ablation/student_architecture_ablation.py) evaluates `mobile_concat`, `mobile_eca_concat`, `mobile_gate`, `mobile_eca_gate` (BGF), and `mobile_eca_caf` (teacher CAF head). Use `--variant all` for the four core encoder/head ablations or `--variant fusion_heads` to compare BGF (`mobile_eca_gate`) against CAF (`mobile_eca_caf`).

```sh
python ablation/student_architecture_ablation.py \
  --variant all \
  --train_list data_txt/tongji_phase2_train.txt \
  --val_list data_txt/tongji_phase2_val.txt \
  --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --save_dir outputs/ablation_student_arch/tongji \
  --seed 42 --epochs 50 --batch_size 32

python ablation/student_architecture_ablation.py \
  --variant fusion_heads \
  --train_list data_txt/tongji_phase2_train.txt \
  --val_list data_txt/tongji_phase2_val.txt \
  --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --save_dir outputs/ablation_fusion_heads/tongji \
  --seed 42 --epochs 50 --batch_size 32

python ablation/student_architecture_ablation.py \
  --mode test \
  --variant mobile_eca_caf \
  --ckpt outputs/ablation_fusion_heads/tongji/student_arch_mobile_eca_caf_seed42/student_best_distill.pth \
  --palm_list data_txt/tongji_palmprint_list.txt \
  --vein_list data_txt/tongji_palmvein_list.txt \
  --pair_txt data_txt/tongji_phase2_test.txt \
  --out_csv outputs/ablation_fusion_heads/tongji/caf_seed42_test.csv
```

### 6.3 Knowledge distillation baselines and objective / confidence-scale ablations

[ablation/distillation_ablation.py](ablation/distillation_ablation.py) organizes three controlled experiment groups under the same frozen teacher, BGF student, split, optimizer, and validation EER selection:

- `--variant comparison`: compares five KD baselines (`dkd`, `fgd`, `semckd`, `rkd`, `sp`) against `full`. Default baseline multipliers are `1.0` for DKD/FGD/RKD/SP and `10.0` for SemCKD (overridable via `--lambda_baseline`; DKD temperature defaults to `--dkd_temperature 4.0`).
- `--variant all`: ablates distillation components (`cls`, `emb`, `rel`, `emb_rel`, `full_no_ramp`, `full`).
- `--variant confidence_scale`: compares relational pair weighting (`rel_uniform_matched`, `rel_confidence_matched`, `full`) and logs effective relational scales to `relation_scale.csv`.

```sh
# KD baseline comparisons
python ablation/distillation_ablation.py \
  --variant comparison \
  --train_list data_txt/tongji_phase2_train.txt \
  --val_list data_txt/tongji_phase2_val.txt \
  --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --save_dir outputs/distill_comparison/tongji \
  --seed 42 --epochs 50 --batch_size 32

# Distillation objective ablations
python ablation/distillation_ablation.py \
  --variant all \
  --train_list data_txt/tongji_phase2_train.txt \
  --val_list data_txt/tongji_phase2_val.txt \
  --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --save_dir outputs/distill_ablation/tongji \
  --seed 42 --epochs 50 --batch_size 32

# Scale-matched confidence weighting ablations
python ablation/distillation_ablation.py \
  --variant confidence_scale \
  --train_list data_txt/tongji_phase2_train.txt \
  --val_list data_txt/tongji_phase2_val.txt \
  --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth \
  --save_dir outputs/confidence_scale/tongji \
  --seed 42 --epochs 50 --batch_size 32

# Evaluate any trained variant checkpoint
python ablation/distillation_ablation.py \
  --mode test \
  --variant rkd \
  --ckpt outputs/distill_comparison/tongji/distill_rkd_seed42/student_best_distill.pth \
  --palm_list data_txt/tongji_palmprint_list.txt \
  --vein_list data_txt/tongji_palmvein_list.txt \
  --pair_txt data_txt/tongji_phase2_test.txt \
  --out_csv outputs/distill_comparison/tongji/rkd_seed42_test.csv
```

## 7. Model Complexity and Inference Latency Profiling

Use [lightweight_metrics.py](lightweight_metrics.py) to measure parameters (M), FLOPs (G, via `thop`), FP32 weight size (MB), and inference latency (mean, std, P50, P95) for the deployment-time dual-encoder fusion network (excluding the training-only ArcFace head). Pass `--ckpt <path>` to load trained weights prior to benchmarking.

```sh
# GPU profiling (batch size 1, 224x224)
python lightweight_metrics.py --model teacher --device cuda --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cuda --batch_size 1 --input_size 224 --warmup 50 --iters 200

# CPU profiling (1 thread and 4 threads)
python lightweight_metrics.py --model teacher --device cpu --threads 1 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cpu --threads 1 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model teacher --device cpu --threads 4 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cpu --threads 4 --batch_size 1 --input_size 224 --warmup 50 --iters 200
```
