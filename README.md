# Palmprint and Palm-Vein Fusion Verification

This repository implements an asymmetric teacher-student framework for lightweight palmprint and palm-vein verification via cross-modal fusion and confidence-weighted knowledge distillation. The teacher combines dual-branch ResNet-18 encoders with symmetric Cross-Modal Attention (CMA) and Channel-Adaptive Fusion (CAF); the lightweight student combines dual-branch MobileFaceNet+ECA encoders with Bottleneck-Gated Fusion (BGF).

## Repository Structure

```text
.
├── models/
│   ├── resnet18_encoder.py               # Teacher ResNet-18 branch encoder
│   ├── stage1_mobileFacenet.py           # Student MobileFaceNet + ECA branch encoder
│   ├── stage2.py                         # Teacher fusion module (CMA + CAF)
│   └── student_fusion.py                 # Student Bottleneck-Gated Fusion (BGF) head
├── utils/
│   ├── datasets_txt.py                   # Single-modality and paired dataset loaders
│   ├── head.py                           # ArcFace classification head
│   ├── metrics.py                        # EER, ROC/AUC, and TAR@FAR verification metrics
│   └── protocol_stats.py                 # Identity split and genuine/impostor pair statistics
├── ablation/
│   ├── teacher_fusion_ablation.py        # Teacher fusion module ablation (CMA / CAF)
│   ├── student_architecture_ablation.py  # Student encoder & fusion head ablation (ECA / BGF / CAF)
│   └── distillation_ablation.py          # KD objective, confidence-scale, and KD baseline comparisons
├── prepare_data_txt.py                   # Deterministic identity-disjoint split generator
├── train_teacher.py                      # Stage 1 (unimodal) & Stage 2 (fusion) teacher training
├── train_student.py                      # Stage 3 confidence-weighted feature & relational KD training
├── test.py                               # Open-set verification evaluation (unimodal & fused)
├── lightweight_metrics.py                # Params, FLOPs, FP32 size, and GPU/CPU latency benchmark
├── make_tsne_2x2_from_checkpoints.py     # 2x2 t-SNE feature distribution visualization
├── make_gradcam_from_checkpoints.py      # Teacher vs. student Grad-CAM response visualization
├── requirements.txt                      # Python dependencies
└── README.md
```

## 1. Environment Setup

Create a Python 3.11 Conda environment and run all commands from the repository root:

```sh
conda create -n pvf python=3.11 pip -y
conda activate pvf
```

Install a matching PyTorch and Torchvision build:

```sh
# CUDA 11.8 (NVIDIA GPU)
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

```sh
# CPU only
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies and verify the environment:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
python train_teacher.py --help
python train_student.py --help
python test.py --help
```

## 2. Dataset Layout

Obtain the datasets from their providers and place the prepared ROI images under `data/` using the structure below. Matching palmprint and palm-vein samples must share the same relative filenames (without spaces in filenames or directory names). Tongji, PolyU, and CUMT-HMD use their official ROI images; CASIA uses offline-extracted ROIs.

| Dataset | Expected layout under `data/` | Reference source |
| --- | --- | --- |
| CASIA Multispectral | `CASIA/vi/<person>_<side>/` and `CASIA/ir/<person>_<side>/`, e.g., `001_l/001_l_01_roi.jpg` | [CASIA dataset page](https://biometrics.idealtest.org/dbDetailForUser.do?id=5#/datasetDetail/6) |
| CUMT-HMD | `CUMT/palmprint/<palm>/` and `CUMT/palmvein/<palm>/`, e.g., `001/001_0.jpg` | [Dataset paper and access link](https://html.rhhz.net/tis/html/202310002.htm) |
| PolyU Multispectral | `PolyU/Red/<palm>/` (palmprint) and `PolyU/NIR/<palm>/` (palm vein), e.g., `0001/1_01_s.jpg` | [PolyU release documentation](https://archive.ph/3ka1f) |
| Tongji | `tongji/palm_session1/<palm>/`, `tongji/palm_session2/<palm>/`, `tongji/vein_session1/<palm>/`, and `tongji/vein_session2/<palm>/`, e.g., `0001/01.bmp` | [Palmprint release](https://cslinzhang.github.io/ContactlessPalm/) and [palm-vein dataset paper](https://www.mdpi.com/2073-8994/10/4/78) |

For flat Tongji ROI files following the official five-digit numbering, group each block of 10 images into a four-digit palm directory per session (`00001.bmp` -> `0001/01.bmp`, `00010.bmp` -> `0001/10.bmp`, `00011.bmp` -> `0002/01.bmp`) for both modalities.

## 3. Generate and Verify Dataset Splits

Run [prepare_data_txt.py](prepare_data_txt.py) to generate single-modality and paired split manifests under `data_txt/`. Passing `--verify-reference` checks the SHA-256 fingerprint of each dataset's five generated manifests before writing them.

```sh
# Generate all four reference splits
python prepare_data_txt.py --verify-reference

# Generate a single dataset split (e.g., tongji)
python prepare_data_txt.py --dataset tongji --verify-reference
```

The split seed is fixed to `42`. For each dataset, 80% of sorted and shuffled groups are assigned to development (train/val) and 20% are held out for open-set testing. Within each training-side palm class with at least 4 pairs, `max(2, round(0.1 * pair_count))` pairs (capped at `pair_count - 1`) are allocated to validation.

| Dataset | Test-split grouping unit | Train / Val / Test classes | Train / Val / Test pairs |
| --- | --- | --- | --- |
| CASIA | Participant prefix (left & right palms together) | 160 / 160 / 40 | 640 / 320 / 240 |
| CUMT-HMD | Participant (one right palm per subject) | 232 / 232 / 58 | 1,856 / 464 / 580 |
| PolyU | Palm ID | 400 / 400 / 100 | 4,000 / 800 / 1,200 |
| Tongji | Palm ID across both sessions | 480 / 480 / 120 | 8,640 / 960 / 2,400 |

Use [utils/protocol_stats.py](utils/protocol_stats.py) to verify class counts, train/test disjointness, and genuine/impostor verification pair counts:

```sh
python utils/protocol_stats.py --pair-list tongji:train=data_txt/tongji_phase2_train.txt --pair-list tongji:val=data_txt/tongji_phase2_val.txt --pair-list tongji:test=data_txt/tongji_phase2_test.txt
```

## 4. Training

The teacher uses two ImageNet-initialized [ResNet-18 encoders](models/resnet18_encoder.py), [Stage2Fusion](models/stage2.py) (CMA + CAF), and an [ArcFace head](utils/head.py). The student uses two [MobileFaceNet+ECA encoders](models/stage1_mobileFacenet.py), [Stage2FusionStudent_BottleneckGate](models/student_fusion.py) (`bottleneck=128`, `gate_hidden=32`), and an ArcFace head. Both models produce 512-dimensional L2-normalized embeddings.

| Stage | Optimization | Checkpoint Selection |
| --- | --- | --- |
| Teacher Stage 1 | Unimodal training, up to 50 epochs, batch size 32, SGD (`lr=1e-2`, momentum `0.9`, weight decay `1e-4`), cosine annealing, ArcFace `s=32, m=0.25`. | Best validation classification accuracy (early-stopping patience 15). |
| Teacher Stage 2 | Fusion fine-tuning from Stage 1 encoders, batch size 32, Adam (`enc_lr=1e-4`, `head_lr=1e-3`, weight decay `1e-4`), cosine annealing, ArcFace `s=30, m=0.20`. | Best validation classification accuracy (early-stopping patience 15). |
| Student Stage 3 | Frozen teacher, AdamW (`lr=1e-3`, weight decay `1e-4`), `lambda_cls=1.0`, `lambda_emb=2.0`, `lambda_rel=2.0`, teacher-confidence weighting, 20-epoch linear ramp-up, ArcFace `s=30, m=0.20`. | Lowest validation EER (evaluated every 5 epochs). |

All inputs are resized to `224 x 224`, converted to three-channel grayscale, and normalized with mean `0.5` and std `0.5` per channel.

### Download ResNet-18 initialization weights

```sh
python -c "from pathlib import Path; from torch.hub import download_url_to_file; p = Path('pretrain/resnet18_imagenet1k_v1.pth'); p.parent.mkdir(exist_ok=True); download_url_to_file('https://download.pytorch.org/models/resnet18-f37072fd.pth', str(p), hash_prefix='f37072fd')"
```

### Manifest prefixes

| Dataset | Single-modality prefix | Paired prefix |
| --- | --- | --- |
| CASIA | `CASIA` | `CASIA` |
| CUMT-HMD | `CUMT` | `CUMT` |
| PolyU | `PolyU` | `polyu` |
| Tongji | `tongji` | `tongji` |

### Train teacher and student (Tongji example, seed 42)

```sh
python train_teacher.py --backbone resnet18 --pretrained_path pretrain/resnet18_imagenet1k_v1.pth --list_file_palm data_txt/tongji_palmprint_list.txt --list_file_vein data_txt/tongji_palmvein_list.txt --phase2_train data_txt/tongji_phase2_train.txt --phase2_val data_txt/tongji_phase2_val.txt --save_dir outputs/teacher_resnet18 --run_name tongji_seed42 --seed 42
```

This writes `cnn_palm_phase1_best_demo.pth`, `cnn_vein_phase1_best_demo.pth`, and `stage2_best.pth` to `outputs/teacher_resnet18/tongji_seed42/`. Pass `--skip_stage1` to reuse existing Stage 1 checkpoints in the run directory.

```sh
python train_student.py --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/student_mobilefacenet --run_name tongji_seed42 --seed 42 --epochs 50 --batch_size 32 --eval_every 5 --lr 0.001 --wd 0.0001 --lambda_cls 1.0 --lambda_emb 2.0 --lambda_rel 2.0 --ramp_epochs 20
```

This writes `student_best_distill.pth`, `student_last_distill.pth`, `val_metrics.csv`, and TensorBoard logs. To repeat across multiple seeds (e.g., `42`, `44`, `46`), change `--seed` and `--run_name` accordingly.

## 5. Open-Set Verification Evaluation

Evaluate the trained student and teacher on the held-out test split using [test.py](test.py):

```sh
# Student evaluation
python test.py --backbone mobilefacenet --fusion bottleneck_gate --ckpt outputs/student_mobilefacenet/tongji_seed42/student_best_distill.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/student_eval_tongji.csv

# Teacher evaluation
python test.py --backbone resnet18 --fusion stage2 --ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/teacher_eval_tongji.csv
```

[test.py](test.py) evaluates palmprint-only, palm-vein-only, and fused embeddings over all unordered test pairs and reports AUC, EER, ACC@EER, and TAR at FAR values of `1e-5`, `1e-4`, `1e-3`, `1e-2`, and `1e-1`.

## 6. Ablation Studies & Knowledge Distillation Comparisons

### Teacher fusion module ablation

Variants: `concat_linear`, `cross_attention` (+CMA), `channel_adaptive` (+CAF), `full` (CMA+CAF), or `all`.

```sh
python ablation/teacher_fusion_ablation.py --variant all --list_file_palm data_txt/tongji_palmprint_list.txt --list_file_vein data_txt/tongji_palmvein_list.txt --phase2_train data_txt/tongji_phase2_train.txt --phase2_val data_txt/tongji_phase2_val.txt --save_dir outputs/ablation_teacher/tongji --seed 42
python ablation/teacher_fusion_ablation.py --mode test --variant full --ckpt outputs/ablation_teacher/tongji/teacher_fusion_full_seed42/stage2_best.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/ablation_teacher/tongji/full_seed42_test.csv
```

### Student architecture & fusion head ablation

Variants: `mobile_concat`, `mobile_eca_concat`, `mobile_gate`, `mobile_eca_gate` (BGF), `mobile_eca_caf` (teacher CAF head), `all`, or `fusion_heads` (`mobile_eca_gate` and `mobile_eca_caf`).

```sh
python ablation/student_architecture_ablation.py --variant all --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/ablation_student_arch/tongji --seed 42 --epochs 50 --batch_size 32
python ablation/student_architecture_ablation.py --variant fusion_heads --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/ablation_fusion_heads/tongji --seed 42 --epochs 50 --batch_size 32
python ablation/student_architecture_ablation.py --mode test --variant mobile_eca_caf --ckpt outputs/ablation_fusion_heads/tongji/student_arch_mobile_eca_caf_seed42/student_best_distill.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/ablation_fusion_heads/tongji/caf_seed42_test.csv
```

### Knowledge distillation baselines & objective / confidence-scale ablations

[ablation/distillation_ablation.py](ablation/distillation_ablation.py) supports three experiment groups:

- `--variant comparison`: compares `dkd`, `fgd`, `semckd`, `rkd`, `sp`, and `full` under the same student architecture and protocol.
- `--variant all`: ablates distillation objectives (`cls`, `emb`, `rel`, `emb_rel`, `full_no_ramp`, `full`).
- `--variant confidence_scale`: compares relational pair weighting (`rel_uniform_matched`, `rel_confidence_matched`, `full`).

```sh
# KD baseline comparisons
python ablation/distillation_ablation.py --variant comparison --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/distill_comparison/tongji --seed 42 --epochs 50 --batch_size 32

# Distillation objective ablations
python ablation/distillation_ablation.py --variant all --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/distill_ablation/tongji --seed 42 --epochs 50 --batch_size 32

# Scale-matched confidence weighting controls
python ablation/distillation_ablation.py --variant confidence_scale --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/confidence_scale/tongji --seed 42 --epochs 50 --batch_size 32

# Evaluate any trained variant checkpoint
python ablation/distillation_ablation.py --mode test --variant rkd --ckpt outputs/distill_comparison/tongji/distill_rkd_seed42/student_best_distill.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/distill_comparison/tongji/rkd_seed42_test.csv
```

## 7. Visualization & Complexity Profiling

### t-SNE feature visualization

Generate the 2x2 t-SNE comparison figure (palmprint-only, palm-vein-only, fused teacher, distilled student) using [make_tsne_2x2_from_checkpoints.py](make_tsne_2x2_from_checkpoints.py):

```sh
python make_tsne_2x2_from_checkpoints.py --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --student_ckpt outputs/student_mobilefacenet/tongji_seed42/student_best_distill.pth --pair_txt data_txt/tongji_phase2_test.txt --out_dir outputs/tsne_fig --out_name tsne_tongji
```

### Grad-CAM response visualization

Generate teacher vs. student Grad-CAM overlays for palmprint and palm-vein inputs using [make_gradcam_from_checkpoints.py](make_gradcam_from_checkpoints.py):

```sh
python make_gradcam_from_checkpoints.py --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --student_ckpt outputs/student_mobilefacenet/tongji_seed42/student_best_distill.pth --pair_txt data_txt/tongji_phase2_test.txt --out_dir outputs/gradcam_fig --out_name gradcam_tongji
```

### Model complexity and inference latency

Measure parameters, FLOPs (via `thop`), FP32 model size, and GPU/CPU inference latency (mean, median, and P95) using [lightweight_metrics.py](lightweight_metrics.py):

```sh
# GPU timing
python lightweight_metrics.py --model teacher --device cuda --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cuda --batch_size 1 --input_size 224 --warmup 50 --iters 200

# CPU timing (1 thread or 4 threads)
python lightweight_metrics.py --model teacher --device cpu --threads 1 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cpu --threads 1 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model teacher --device cpu --threads 4 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cpu --threads 4 --batch_size 1 --input_size 224 --warmup 50 --iters 200
```
