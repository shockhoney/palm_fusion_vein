# Palmprint and Palm-Vein Fusion Verification

This repository implements a two-stage ResNet-18 fusion teacher and a MobileFaceNet student for palmprint and palm-vein verification. It includes ROI extraction, deterministic dataset splits, model definitions, training, knowledge distillation, and verification on held-out palm classes.

## 1. Set up a clean environment

Clone the repository and run the commands below from its root. Use a 64-bit Conda installation on Windows or Linux. On Windows, run the commands in Anaconda Prompt or a Conda-initialized PowerShell.

```sh
git clone https://github.com/shockhoney/palm_fusion_vein.git
cd palm_fusion_vein
conda create -n pvf python=3.11 pip -y
conda activate pvf
```

Install one of the following matching PyTorch and Torchvision builds.

```sh
# CUDA 11.8, for an NVIDIA GPU with a compatible driver
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

```sh
# CPU
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the project dependencies and check the environment.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
python train_teacher.py --help
python train_student.py --help
python test.py --help
```

The training scripts select CUDA when available. For details on wheel and driver compatibility, see the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v271).

## 2. Prepare the input images

Obtain the datasets from their providers and follow their access terms. The training pipeline expects cropped regions of interest (ROIs) arranged as shown below. Use the same relative filenames for matching palmprint and palm-vein samples. Keep image names and directories free of spaces because the manifests use whitespace-separated fields.

| Dataset | Expected layout under `data/` | Reference source |
| --- | --- | --- |
| CASIA Multispectral | `CASIA/vi/<person>_<side>/` and `CASIA/ir/<person>_<side>/`, for example `001_l/001_l_01_roi.jpg` under both roots | [CASIA dataset page](https://biometrics.idealtest.org/dbDetailForUser.do?id=5#/datasetDetail/6) |
| CUMT-HMD | `CUMT/palmprint/<palm>/` and `CUMT/palmvein/<palm>/`, for example `001/001_0.jpg` | [Dataset paper and access link](https://html.rhhz.net/tis/html/202310002.htm) |
| PolyU Multispectral | `PolyU/Red/<palm>/` for palmprint and `PolyU/NIR/<palm>/` for palm vein. Preserve the ROI file names, for example `0001/1_01_s.jpg` | [PolyU release documentation](https://archive.ph/3ka1f) |
| Tongji | `tongji/palm_session1/<palm>/`, `tongji/palm_session2/<palm>/`, `tongji/vein_session1/<palm>/`, and `tongji/vein_session2/<palm>/`, for example `0001/01.bmp` | [Palmprint release](https://cslinzhang.github.io/ContactlessPalm/) and [palm-vein dataset paper](https://www.mdpi.com/2073-8994/10/4/78) |

For flat Tongji ROI files that follow the official five-digit image numbering, group each block of ten images into a four-digit palm directory. In each session root, `00001.bmp` becomes `0001/01.bmp`, `00010.bmp` becomes `0001/10.bmp`, and `00011.bmp` becomes `0002/01.bmp`. Apply the same numbering to both modalities and keep the two sessions separate.

### ROI extraction from full-hand images

Use the supplied ROI images when available. The following scripts provide the released ROI extraction procedures for full-hand inputs. They run in a separate environment because the pinned MediaPipe build requires NumPy 1.x.

```sh
conda create -n pvf-roi python=3.11 pip -y
conda activate pvf-roi
python -m pip install -r requirements-roi.txt
python -m pip check
```

- [MediaPipe ROI extraction](roi_extraction/mp_roi_extraction.py) uses hand landmarks to locate the palm and writes JPEG crops under `<output>/roi/`. Download the [Hand Landmarker FP16 model, version 1](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) as `models/hand_landmarker.task` or pass its local path.
- [Infrared ROI extraction](roi_extraction/trad_roi_extraction.py) segments the palm, locates its center using a distance transform, and writes `*_roi_circle.jpg`. Its command-line mode preserves input subdirectories.

```sh
python roi_extraction/mp_roi_extraction.py --input raw/visible --output prepared/visible --model-path models/hand_landmarker.task --preserve-tree --roi-only
python roi_extraction/trad_roi_extraction.py --input raw/infrared --output prepared/infrared
conda activate pvf
```

Replace the example input paths with your source directories. Place the crops in the dataset layout above, using the same filename for the two ROIs of a capture. For the reference experiments, use the corresponding prepared ROI images. Regenerated crops can differ in pixel content, and the split check below verifies the manifest records.

## 3. Generate and verify the dataset splits

Run [prepare_data_txt.py](prepare_data_txt.py) to create the single-modality and paired manifests. `--verify-reference` checks the SHA-256 fingerprint of each dataset's five generated manifests before writing them. The check includes relative paths, class labels and split assignments.

```sh
# Generate all four reference splits
python prepare_data_txt.py --verify-reference

# Generate only the PolyU split
python prepare_data_txt.py --dataset PolyU --verify-reference
```

By default, manifests are written to `data_txt/`. `--output-dir` can direct them to another folder. Each single-modality line contains `image_path class_label split`. Each paired line contains `palmprint_path palmvein_path class_label`. Images are paired by palm directory, session and filename. The generator uses the intersection of the two modality inventories.

The split seed is `42`. The generator selects 80% of the sorted and shuffled groups for training and validation and holds the other groups out for testing. Within each training-side palm class with at least four pairs, it selects `max(2, round(0.1 * pair_count))` validation pairs, capped at `pair_count - 1`. Classes with fewer than four pairs contribute all their samples to training.

| Dataset | Grouping unit for the test split | Train / validation / test palm classes | Train / validation / test paired samples |
| --- | --- | --- | --- |
| CASIA | Participant prefix, keeping left and right palms together (80 train/validation participants, 20 test) | 160 / 160 / 40 | 640 / 320 / 240 |
| CUMT-HMD | Participant via one recorded right palm per person (232 train/validation participants, 58 test) | 232 / 232 / 58 | 1,856 / 464 / 580 |
| PolyU | Palm ID | 400 / 400 / 100 | 4,000 / 800 / 1,200 |
| Tongji | Palm ID across both sessions | 480 / 480 / 120 | 8,640 / 960 / 2,400 |

Training and validation share palm classes. Test palm classes are disjoint from both. The test split is also participant-disjoint for CASIA and CUMT-HMD. For PolyU and Tongji, participant-level disjointness remains unverified because the original public documentation leaves the correspondence between a participant's two palm IDs unspecified.

Use [protocol_stats.py](utils/protocol_stats.py) to report class counts and genuine/impostor verification pairs. The `subjects` column counts distinct manifest labels, which are palm classes here.

```sh
python utils/protocol_stats.py --pair-list PolyU:train=data_txt/polyu_phase2_train.txt --pair-list PolyU:val=data_txt/polyu_phase2_val.txt --pair-list PolyU:test=data_txt/polyu_phase2_test.txt
```

## 4. Model and training settings

The teacher uses two ImageNet-initialized [ResNet-18 encoders](models/resnet18_encoder.py), [Stage2Fusion](models/stage2.py) and an [ArcFace head](utils/head.py). The student uses two [MobileFaceNet encoders with ECA](models/stage1_mobileFacenet.py), [bottleneck-gated fusion](models/student_fusion.py) with bottleneck width 128 and gate hidden width 32, and an ArcFace head. Both fusion modules output a 512-dimensional embedding.

| Stage | Optimization and batch size | Validation and checkpoint selection |
| --- | --- | --- |
| Teacher stage 1 | Train each modality separately for up to 50 epochs. Batch size 32. SGD, learning rate `1e-2`, momentum `0.9`, weight decay `1e-4`, cosine annealing. ArcFace scale `32`, margin `0.25`. | Select the highest validation classification accuracy. Early-stopping patience 15. |
| Teacher stage 2 | Initialize from the stage 1 encoders and train fusion for up to 50 epochs. Batch size 32. Adam, encoder learning rate `1e-4`, fusion and classifier learning rate `1e-3`, weight decay `1e-4`, cosine annealing. ArcFace scale `30`, margin `0.20`. | Select the highest validation classification accuracy. Early-stopping patience 15. |
| Student distillation | Freeze the teacher. AdamW, learning rate `1e-3`, weight decay `1e-4`. Classification, embedding and relational loss weights `1.0`, `2.0` and `2.0`, respectively. The distillation terms use teacher-confidence weighting and a 20-epoch ramp-up. ArcFace scale `30`, margin `0.20`. | Evaluate every five epochs in the example below. Select the lowest validation EER. |

Inputs are resized to `224 × 224`, converted to three-channel grayscale, and normalized with mean and standard deviation `0.5` per channel. Training uses rotation, translation and brightness/contrast jitter. Teacher validation uses milder random rotation and translation. Student validation and test evaluation use the deterministic resize, grayscale conversion and normalization.

### Download the teacher initialization

The default path is `pretrain/resnet18_imagenet1k_v1.pth`. Download the [Torchvision ImageNet-1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) using the command below. This is the generic encoder initialization. Full model checkpoints are produced by training.

```sh
python -c "from pathlib import Path; from torch.hub import download_url_to_file; p = Path('pretrain/resnet18_imagenet1k_v1.pth'); p.parent.mkdir(exist_ok=True); download_url_to_file('https://download.pytorch.org/models/resnet18-f37072fd.pth', str(p), hash_prefix='f37072fd')"
```

### Train the teacher and student

The following PolyU commands use model seed `42`. The single-model student command uses 100 epochs and batch size 8. To train on another dataset, replace the manifest prefixes in the commands and use a separate run name and the corresponding teacher checkpoint.

| Dataset | Single-modality prefix | Paired prefix | `--dataset` in the sweeps script |
| --- | --- | --- | --- |
| CASIA | `CASIA` | `CASIA` | `CASIA` |
| CUMT-HMD | `CUMT` | `CUMT` | `CUMT` |
| PolyU | `PolyU` | `polyu` | `PolyU` |
| Tongji | `tongji` | `tongji` | `tongji` |

```sh
python train_teacher.py --backbone resnet18 --pretrained_path pretrain/resnet18_imagenet1k_v1.pth --list_file_palm data_txt/PolyU_palmprint_list.txt --list_file_vein data_txt/PolyU_palmvein_list.txt --phase2_train data_txt/polyu_phase2_train.txt --phase2_val data_txt/polyu_phase2_val.txt --save_dir outputs/teacher_resnet18 --run_name PolyU_seed42 --seed 42
```

The teacher writes `cnn_palm_phase1_best_demo.pth`, `cnn_vein_phase1_best_demo.pth`, and `stage2_best.pth` to `outputs/teacher_resnet18/PolyU_seed42/`. Use a fresh run directory for a new experiment. `--skip_stage1` is available for reusing stage 1 checkpoints already stored in the run directory. To train with random initialization, pass `--pretrained_path=`.

```sh
python train_student.py --train_list data_txt/polyu_phase2_train.txt --val_list data_txt/polyu_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/PolyU_seed42/stage2_best.pth --save_dir outputs/student_mobilefacenet --run_name PolyU_bs8_seed42 --seed 42 --epochs 100 --batch_size 8 --eval_every 5 --lr 0.001 --wd 0.0001 --lambda_cls 1.0 --lambda_emb 2.0 --lambda_rel 2.0 --ramp_epochs 20
```

The student run writes `student_best_distill.pth`, `student_last_distill.pth`, `val_metrics.csv`, `teacher_confidence_stats.csv`, `teacher_confidence_last_epoch.npy`, and TensorBoard logs. Use the best-validation checkpoint for held-out evaluation.

### Sweep model seeds and batch sizes

```sh
python scripts/run_sweeps.py --dataset PolyU --teacher_ckpt outputs/teacher_resnet18/PolyU_seed42/stage2_best.pth --save_dir outputs/sweeps --seeds 42 43 44 --batch_sizes 8 16 32 --epochs 200
python scripts/summarize_runs.py --root outputs/sweeps
```

`--dry_run` prints the sweep commands. This sweep varies the student seed and batch size with a fixed split and teacher checkpoint. The summary reports the mean and sample standard deviation of the best-validation rows by configuration.

## 5. Evaluate the held-out test set

Evaluate the student and export its results and highest-margin verification errors.

```sh
python test.py --backbone mobilefacenet --fusion bottleneck_gate --ckpt outputs/student_mobilefacenet/PolyU_bs8_seed42/student_best_distill.pth --palm_list data_txt/PolyU_palmprint_list.txt --vein_list data_txt/PolyU_palmvein_list.txt --pair_txt data_txt/polyu_phase2_test.txt --out_csv outputs/student_eval_polyu.csv --failure_csv outputs/student_failures_polyu.csv
```

Use the same test manifests to evaluate the teacher.

```sh
python test.py --backbone resnet18 --fusion stage2 --ckpt outputs/teacher_resnet18/PolyU_seed42/stage2_best.pth --palm_list data_txt/PolyU_palmprint_list.txt --vein_list data_txt/PolyU_palmvein_list.txt --pair_txt data_txt/polyu_phase2_test.txt --out_csv outputs/teacher_eval_polyu.csv
```

[test.py](test.py) evaluates palmprint-only, palm-vein-only and fused embeddings. It computes cosine similarity for every unordered pair of distinct test samples. Same-palm pairs are genuine and different-palm pairs are impostors. It reports AUC, EER, accuracy at the EER threshold, and TAR at FAR values of `1e-5`, `1e-4`, `1e-3`, `1e-2` and `1e-1`. The CSV stores metrics as fractions and includes TAR at the three lowest FAR values. The CSV appends one row per evaluation mode. Use a new output file for an independent run. `--device cpu --num_workers 0` is available for local evaluation.

## 6. Profiling and additional experiments

```sh
python lightweight_metrics.py --model teacher --device cpu --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cpu --warmup 50 --iters 200
python scripts/plot_teacher_confidence.py --npy outputs/student_mobilefacenet/PolyU_bs8_seed42/teacher_confidence_last_epoch.npy --out outputs/teacher_confidence_hist.png
```

Use `--device cuda` for GPU profiling. Report the hardware, execution device, batch size, warm-up count and measured iteration count alongside latency results.

| Purpose | Entry point |
| --- | --- |
| Teacher fusion ablations | [ablation/teacher_fusion_ablation.py](ablation/teacher_fusion_ablation.py) |
| Student architecture ablations | [ablation/student_architecture_ablation.py](ablation/student_architecture_ablation.py) |
| Distillation ablations | [ablation/distillation_ablation.py](ablation/distillation_ablation.py) |
| Failure analysis and confidence plots | [reviewer_analysis.py](reviewer_analysis.py) |

Each ablation script exposes its variants, dataset inputs and training or test arguments through `--help`.

## 7. Supplementary experiments

### Student fusion head comparison

Use the same MobileFaceNet+ECA encoders, frozen teacher, data and full distillation objective for both runs. The two options are `mobile_eca_gate` (BGF) and `mobile_eca_caf` (the teacher's CAF module, with the same 512-dimensional output). CAF is evaluated without the teacher's separate cross-modal attention module. `--variant fusion_heads` runs both.

~~~sh
python ablation/student_architecture_ablation.py --variant fusion_heads --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/fusion_heads/tongji --seed 42 --epochs 200 --batch_size 32
python ablation/student_architecture_ablation.py --mode test --variant mobile_eca_caf --ckpt outputs/fusion_heads/tongji/student_arch_mobile_eca_caf_seed42/student_best_distill.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/fusion_heads/tongji/caf_seed42_test.csv
~~~

Use `mobile_eca_gate` and its checkpoint for the BGF test run. For CUMT-HMD, substitute the `CUMT` manifest prefix and the corresponding teacher and output paths.

### Distillation baseline comparison

`--variant comparison` runs `dkd`, `fgd`, `semckd`, `rkd`, `sp` and `full`. All variants use the same teacher checkpoint, BGF student, classification loss, split, augmentation, optimizer and validation EER checkpoint selection in a comparison run. The distillation terms use the same ramp-up schedule. `--variant all` runs the original objective ablations.

RKD matches normalized pair distances and triplet angles on fused embeddings with a distance-to-angle weight ratio of 1:2. SP matches row-normalized Gram matrices on those embeddings. DKD uses the fused ArcFace logits. FGD assumes the full ROI is foreground and aligns final feature maps separately by modality. SemCKD aligns four intermediate feature maps per modality using learned cross-layer attention. FGD and SemCKD adapt the earlier repository implementations to the ResNet-18 and MobileFaceNet+ECA encoders.

The default baseline loss multipliers are 1 for DKD, FGD, RKD and SP and 10 for SemCKD. Set `--lambda_baseline` on individual baseline runs to override these values. The checkpoint records the run arguments and selected multiplier.

~~~sh
python ablation/distillation_ablation.py --variant comparison --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/distill_comparison/tongji --seed 42 --epochs 200 --batch_size 32
python ablation/distillation_ablation.py --mode test --variant rkd --ckpt outputs/distill_comparison/tongji/distill_rkd_seed42/student_best_distill.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/distill_comparison/tongji/rkd_seed42_test.csv
~~~

Evaluate each variant with its own best-validation checkpoint and the same test manifests. For additional seeds or datasets, use the corresponding teacher checkpoint and keep it fixed across methods within each dataset and seed.

### Scale-matched confidence weighting

`--variant confidence_scale` runs the original `full` objective and two controls. In `rel_uniform_matched` every relational pair weight is 1. In `rel_confidence_matched` each confidence product is divided by the batch mean of the products. Both controls have mean pair weight 1. They use the same classification loss, confidence-weighted feature loss, teacher checkpoint, ramp-up and validation EER checkpoint selection. The two controls isolate pair reweighting at a common mean weight. Comparing the normalized confidence control with `full` examines the effect of the original batch-wide attenuation.

~~~sh
python ablation/distillation_ablation.py --variant confidence_scale --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/confidence_scale/tongji --seed 42 --epochs 200 --batch_size 32
python ablation/distillation_ablation.py --mode test --variant rel_confidence_matched --ckpt outputs/confidence_scale/tongji/distill_rel_confidence_matched_seed42/student_best_distill.pth --palm_list data_txt/tongji_palmprint_list.txt --vein_list data_txt/tongji_palmvein_list.txt --pair_txt data_txt/tongji_phase2_test.txt --out_csv outputs/confidence_scale/tongji/rel_confidence_matched_seed42_test.csv
~~~

Use the same test manifests for the other two checkpoints. Each run records the mean pair weight, raw relational loss and its weighted contribution to the objective in `relation_scale.csv`.

### High-confidence teacher errors

Run this audit with a frozen teacher checkpoint and the training and validation manifests for its classifier. Both splits use the deterministic evaluation transform. `--high_conf_threshold` defaults to 0.9.

~~~sh
python ablation/distillation_ablation.py --mode teacher_audit --train_list data_txt/tongji_phase2_train.txt --val_list data_txt/tongji_phase2_val.txt --teacher_ckpt outputs/teacher_resnet18/tongji_seed42/stage2_best.pth --save_dir outputs/teacher_audit/tongji --seed 42 --batch_size 32 --high_conf_threshold 0.9
~~~

`teacher_predictions.csv` records the true and predicted class, the margin-free maximum softmax probability, the probability assigned to the true class, and the label-aware confidence actually used in training. An error is flagged as high-confidence when the margin-free prediction is wrong and its confidence reaches the threshold. `teacher_confidence_audit.csv` summarizes error counts by split and the shares of distinct unordered pairs and confidence-product weight involving at least one flagged sample. These shares span each split. The training objective uses mini-batches with augmented views.

### CPU inference timing

~~~sh
python lightweight_metrics.py --model teacher --device cpu --threads 1 --batch_size 1 --input_size 224 --warmup 50 --iters 200
python lightweight_metrics.py --model student --device cpu --threads 1 --batch_size 1 --input_size 224 --warmup 50 --iters 200
~~~

`--threads` sets the intra-op thread count and uses one inter-op thread. Timing covers the two encoders and fusion head on preallocated input tensors. Record the CPU, thread count, batch size, mean, median and 95th-percentile latency. The script accepts `--ckpt` to load trained weights before measurement.
