# Q-FuseFAS

Quality-aware RGB-depth face anti-spoofing pipeline for offline training, ONNX export, and Raspberry Pi deployment.

Q-FuseFAS trains compact MobileNetV3-Small anti-spoofing models on RGB and depth data, exports the final Q-Fuse model to ONNX, and runs inference locally on edge hardware. The core model uses RGB and depth only. IR is intentionally excluded so the training setup matches the deployment target.

## Project Layout

```text
Q-FuseFAS/
+-- capture/                    # RealSense RGB-depth capture utility
+-- checkpoints/                # Training checkpoints, ignored by git
+-- data/                       # Datasets and manifests, ignored by git
+-- exports/                    # ONNX export outputs, ignored by git
+-- logs/                       # Training/evaluation logs, ignored by git
+-- Q-FuseFAS-deployment/       # Raspberry Pi deployment package
+-- Q-FuseFAS-local-deploy/     # Windows local validation package
+-- src/                        # Training, evaluation, models, export utilities
+-- requirements.txt            # CPU/dev dependencies
+-- requirements-cuda.txt       # CUDA training dependencies
```

## What Is Implemented

- CASIA-SURF RGB-depth manifest generation.
- RGB-only, RGB-depth baseline, and RGB-depth Q-Fuse models.
- MobileNetV3-Small encoders for RGB and depth.
- Deterministic scalar `qdepth` estimation from depth-quality cues.
- Quality-weighted late fusion: `concat(f_rgb, Q_depth * f_depth)`.
- Progressive unfreezing, AdamW, label smoothing, dropout, cosine LR, and threshold calibration.
- CASIA-SURF evaluation with accuracy, AUC, HTER, FAR, FRR, precision, recall, F1, and confusion matrix.
- Supplementary DPADD utilities and evaluation scripts.
- ONNX export with both `logits` and `qdepth` outputs.
- Raspberry Pi offline frame inference and optional GPIO LED output.
- Local RealSense capture and validation utilities.

## Environment

CPU setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA setup for NVIDIA GPU training:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-cuda.txt
.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Training automatically uses CUDA when available unless `--device cpu` is passed. To force CUDA:

```powershell
.\.venv\Scripts\python -m src.training.train_casia_qfuse --device cuda
```

## Dataset Setup

Expected CASIA-SURF layout:

```text
data/
+-- raw/
    +-- CASIA_SURF/
        +-- Data/
        +-- protocol/
        +-- Age_Gender/
        +-- readme
```

Generate CASIA-SURF manifests:

```powershell
.\.venv\Scripts\python -m src.utils.manifest_tools --force
```

This creates:

```text
data/manifests/casia_train.csv
data/manifests/casia_val.csv
data/manifests/casia_test.csv
data/processed/casia_surf/split_report.json
```

The full `data/` folder is ignored by git.

## Training

Train the three CASIA models:

```powershell
.\.venv\Scripts\python -m src.training.train_casia_rgb_only --device cuda
.\.venv\Scripts\python -m src.training.train_casia_rgbdepth_baseline --device cuda
.\.venv\Scripts\python -m src.training.train_casia_qfuse --device cuda
```

Default final training policy:

- Train: 100% of CASIA `Training`.
- Validation: 20% of CASIA `Testing`.
- Test: reserved 80% of CASIA `Testing`.
- Official CASIA `Val` is not used unless `--validation-source official` is passed.
- The validation/test split is deterministic and subject-level by default.

Important default training settings:

- input size: `160 x 160`
- optimizer: `AdamW`
- learning rate: `1e-4`
- weight decay: `1e-3`
- dropout: `0.50`
- label smoothing: `0.10`
- epochs: `40`
- best checkpoint metric: `val_auc`
- calibration method: minimum HTER

## Evaluation

Evaluate saved checkpoints:

```powershell
.\.venv\Scripts\python -m src.evaluation.eval_casia_rgb_only --checkpoint checkpoints\rgb_only_casia_surf\best.pt --split test
.\.venv\Scripts\python -m src.evaluation.eval_casia_rgbdepth_baseline --checkpoint checkpoints\rgb_depth_baseline_casia_surf\best.pt --split test
.\.venv\Scripts\python -m src.evaluation.eval_casia_qfuse --checkpoint checkpoints\rgb_depth_qfuse_casia_surf\best.pt --split test
```

Evaluation reports raw argmax metrics and calibrated-threshold metrics. If a validation split is evaluated and no saved threshold exists, the evaluator can calibrate and save a threshold beside the checkpoint.

## ONNX Export

Export the final Q-Fuse model:

```powershell
.\.venv\Scripts\python -m src.export.export_casia_models --model-type rgb_depth_qfuse --checkpoint checkpoints\rgb_depth_qfuse_casia_surf\best.pt
```

Prepare the Raspberry Pi deployment bundle:

```powershell
.\.venv\Scripts\python -m src.export.prepare_qfuse_deployment --verify
```

The deployment ONNX model has:

- inputs: `rgb`, `depth`
- outputs: `logits`, `qdepth`

## Capture Utility

Use `capture/` to record paired RGB-depth samples from a RealSense camera.

```powershell
.\.venv\Scripts\python capture\main.py
```

Saved files per capture:

```text
capture/frames/sample0001_rgb.png
capture/frames/sample0001_depth.png
capture/frames/sample0001_depth_raw.png
capture/frames/sample0001_depth_raw.npy
capture/frames/sample0001_depth_preview.png
capture/frames/sample0001_meta.json
```

`sampleXXXX_depth.png` is a CASIA-style grayscale depth image. Raw metric depth is preserved separately in `*_depth_raw.npy`.

## Raspberry Pi Deployment

The Raspberry Pi deployment package is in `Q-FuseFAS-deployment/`.

Install dependencies on the Pi:

```bash
cd /home/raspberry/Desktop/Q-FuseFAS-deployment
python3 -m venv /home/raspberry/.venvs/qfuse-deploy
source /home/raspberry/.venvs/qfuse-deploy/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Run offline frame inference:

```bash
python main.py --frames-dir frames
```

Run one sample folder:

```bash
python main.py --sample sample1
python main.py --sample1
```

Supported sample layouts:

```text
frames/sample1_rgb.png
frames/sample1_depth.png

frames/sample1/sample_rgb.png
frames/sample1/sample_dpth.png
```

Depth can be `.png`, `.jpg`, or `.npy`. Raw `.npy` depth is preferred when available.

## Raspberry Pi LEDs

The deployment config uses BCM GPIO numbering:

```json
"green_led_pin": 17,
"red_led_pin": 27,
"unlock_duration_s": 3.0,
"alert_duration_s": 3.0
```

Wiring:

```text
GPIO17 / physical pin 11 -> 220 ohm resistor -> green LED anode
green LED cathode -> GND

GPIO27 / physical pin 13 -> 220 ohm resistor -> red LED anode
red LED cathode -> GND

physical pin 6 -> breadboard GND rail
```

Decision output:

- `live`: green LED on for 3 seconds.
- `spoof`: red LED on for 3 seconds.
- `uncertain`: handled by the configured actuator behavior.

## Windows Local Deployment

The local validation package is in `Q-FuseFAS-local-deploy/`.

Run with preview:

```powershell
cd Q-FuseFAS-local-deploy
python main.py --max-frames 100
```

Useful modes:

```powershell
python main.py --no-preview
python main.py --record
python main.py --record-slow
python main.py --cpu-only
python main.py --spoof-threshold 0.45
```

## Git Ignore Policy

The repo ignores generated data and runtime artifacts:

```text
data/
checkpoints/
exports/
logs/
capture/frames/*
my files/
Q-FuseFAS-deployment/frames/
Q-FuseFAS-deployment/logs/
Q-FuseFAS-deployment/deployment_plan.md
Q-FuseFAS-local-deploy/recordings/
Q-FuseFAS-local-deploy/logs/
Q-FuseFAS-local-deploy/hard_cases/
Q-FuseFAS-local-deploy/Q-FuseFAS-local-deploy_plan.md
```

This keeps datasets, checkpoints, captured frames, logs, and local deployment samples out of version control.

## CASIA-SURF Protocol Note

CASIA-SURF p1 is cross-attack and cross-subject. Training spoof folders differ from validation/testing spoof folders:

```text
Train spoof folders: 04_en_b, 05_enm_s, 06_enm_b
Dev/Test spoof folders: 01_e_s, 02_e_b, 03_en_s
```

Large train-validation gaps can therefore be real cross-attack generalization behavior, not only implementation error. This project reports deployment-aligned internal results and should not be presented as an official CASIA-SURF challenge comparison unless the official protocol is explicitly used.

## Main Results Snapshot

Best calibrated CASIA deployment-aligned test result for Q-Fuse:

```text
accuracy: 94.59%
AUC:      98.35%
HTER:     5.07%
```

RGB-depth Q-Fuse outperformed the RGB-only and plain RGB-depth baselines in the final comparison.
