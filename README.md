# Underwater Sonar Object Detection (UATD)

Deep learning object detection pipeline for identifying and localizing underwater objects in forward-looking sonar imagery using the **UATD (Underwater Acoustic Target Detection)** dataset ([PMC9715547](https://pmc.ncbi.nlm.nih.gov/articles/PMC9715547/)).

Given a sonar image, the system predicts:
- Objects present in the image
- Their respective UATD object categories (10 classes)
- Bounding-box coordinates (`[xmin, ymin, xmax, ymax]`)
- Confidence scores for each detection

---

## 1. UATD Dataset Structure & Findings

Direct inspection of the official extracted UATD splits reveals:

| Official Split | Images | Annotations | Image Format | Naming Convention |
|---|---:|---:|---|---|
| `UATD_Training` | 7,600 | 7,600 | 24-bit `.bmp` | `00001.bmp` / `00001.xml` |
| `UATD_Test_1` | 800 | 800 | 24-bit `.bmp` | `00001.bmp` / `00001.xml` |
| `UATD_Test_2` | 800 | 800 | 24-bit `.bmp` | `00001.bmp` / `00001.xml` |
| **Total** | **9,200** | **9,200** | Variable height (`1024 x H`) | Stems overlap across splits |

### Canonical 10 UATD Object Classes
Verified directly from official XML `<object><name>` tags (canonical alphabetical ID ordering):

| ID | Class Name | ID | Class Name |
|---:|---|---:|---|
| `0` | `ball` | `5` | `metal bucket` |
| `1` | `circle cage` | `6` | `plane` |
| `2` | `cube` | `7` | `rov` |
| `3` | `cylinder` | `8` | `square cage` |
| `4` | `human body` | `9` | `tyre` |

### Key Dataset Characteristics Accounted For in Code
1. **Custom UATD XML Schema**: Uses `<sonar>` (`range`, `azimuth`, `elevation`, `soundspeed`, `frequency`: `720k` / `1200k`), `<file><folder>/<filename>` (extensionless stems), and `<size><channel>` instead of standard Pascal VOC `<depth>`.
2. **Cross-Split Filename Collisions**: All three splits number frames starting at `00001.bmp`. Converted YOLO splits are strictly separated into `images/{train,val,test1,test2}` and `labels/{train,val,test1,test2}`.
3. **Class Imbalance**: Categories like `metal bucket` and `cylinder` occur far less frequently than `ball`, `cube`, or `square cage`. Both stratified splitting and evaluation (macro vs micro/weighted metrics + rare-vs-frequent class AP/F1 gaps) explicitly address imbalance.
4. **Sonar Augmentation Physics**: Default augmentation in `configs/train_config.yaml` disables vertical flips (`flipud: 0.0`, since sonar range axis is directional), minimizes hue distortion (`hsv_h: 0.005`), and enables horizontal flips, brightness/gain jitter, mosaic, and copy-paste.

---

## 2. Repository Structure

```text
Underwater-Sonar-Object-Detection/
├── configs/
│   ├── paths.yaml                  # Central path config (Colab & Local profiles)
│   ├── uatd_dataset.yaml           # YOLO dataset YAML template (10 UATD classes)
│   ├── train_config.yaml           # Modular training, optimizer, augmentation & sync settings
│   └── eval_config.yaml            # Validation, Test 1/2 evaluation & inference settings
├── notebooks/
│   └── UATD_Colab_Pipeline.ipynb   # Step-by-step manual Google Colab notebook
├── scripts/
│   ├── setup_colab_dataset.py      # Extract Drive zip archives to /content/UATD/extracted_dataset
│   ├── inspect_dataset.py          # Full dataset audit & visualization generator
│   ├── convert_annotations.py      # XML -> YOLO converter with stratified train/val split
│   ├── train.py                    # Configurable YOLO transfer-learning CLI
│   ├── validate.py                 # Validation-only evaluation & confidence threshold sweep
│   ├── evaluate.py                 # Separate official Test 1 & Test 2 evaluation CLI
│   └── predict.py                  # Inference CLI for single images or directories
├── src/
│   ├── config/                     # Constants, central path loader, typed config dataclasses
│   ├── data/                       # XML parser, bbox math, stratified splitter, dataset verifier
│   ├── models/                     # Architecture-agnostic Ultralytics YOLO wrapper
│   ├── training/                   # Trainer, CheckpointManager (Drive sync), ExperimentLogger
│   ├── evaluation/                 # Imbalance-aware metrics, confusion matrix, visualizers
│   ├── inference/                  # SonarPredictor (JSON/CSV + annotated overlays)
│   └── utils/                      # Atomic I/O, Drive directory sync, logging, seeding
├── tests/                          # Synthetic unit tests (never touch real UATD data)
├── requirements.txt
└── pyproject.toml
```

---

## 3. Central Path & Google Colab Configuration

All paths are configured in a single file: [`configs/paths.yaml`](configs/paths.yaml).

| Purpose | Google Colab (`--env colab`) | Local (`--env local`) |
|---|---|---|
| Raw extracted dataset | `/content/UATD/extracted_dataset` | `./UATD dataset` |
| Converted YOLO dataset | `/content/UATD/yolo_dataset` | `./processed_data/yolo_dataset` |
| Active training scratch | `/content/UATD/runs` | `./runs` |
| **Persistent results** | `/content/drive/MyDrive/UATD/results` | `./results` |
| Dataset audit reports | `/content/drive/MyDrive/UATD/results/dataset_audit` | `./results/dataset_audit` |
| Checkpoints (`best.pt`/`last.pt`) | `/content/drive/MyDrive/UATD/results/checkpoints` | `./results/checkpoints` |

- **Ephemeral vs Persistent Storage**: Raw BMP images and YOLO datasets stay on Colab's fast local SSD (`/content/UATD/`), while audit reports, conversion summaries, checkpoints, logs, evaluation reports, and inference outputs are continuously synced to Google Drive (`/content/drive/MyDrive/UATD/results`).
- **Colab Runtime Interruption Recovery**: `CheckpointManager` syncs `best.pt`, `last.pt`, and periodic `epoch*.pt` checkpoints every `sync_to_drive_every_n_epochs` epochs. Pass `--resume` to `scripts/train.py` to resume automatically from Google Drive's `last.pt`.

---

## 4. Manual Google Colab Execution Workflow

Open [`notebooks/UATD_Colab_Pipeline.ipynb`](notebooks/UATD_Colab_Pipeline.ipynb) in Google Colab or run the commands below in order:

### Step 1: Mount Drive, Clone Repo & Install Dependencies
```bash
git clone https://github.com/Mayankrana11/Underwater-Sonar-Object-Detection.git
cd Underwater-Sonar-Object-Detection
pip install -r requirements.txt
```

### Step 2: Extract UATD Zip Archives
```bash
# From mounted Drive folder containing UATD_Training.zip, UATD_Test_1.zip, UATD_Test_2.zip:
python scripts/setup_colab_dataset.py --env colab --archives-dir /content/drive/MyDrive/UATD/archives

# Or download directly from the shared Google Drive folder link:
python scripts/setup_colab_dataset.py --env colab --download-from-shared-link
```

### Step 3: Run Dataset Audit
```bash
python scripts/inspect_dataset.py --env colab --num-samples 12
```
Writes `audit_report.json`, `audit_report.md`, `issues_detail.csv`, `duplicates.csv`, `per_image_summary.csv`, and 4 diagnostic visualizations to `results/dataset_audit/`.

### Step 4: Convert XML Annotations to YOLO Format
```bash
python scripts/convert_annotations.py \
  --env colab \
  --val-ratio 0.15 \
  --seed 42 \
  --bbox-policy clamp_and_log \
  --link-mode symlink
```
- Carves `val` **exclusively** from `UATD_Training` via rare-class + sonar-frequency stratification.
- Keeps `UATD_Test_1` (`test1`) and `UATD_Test_2` (`test2`) strictly isolated.
- Explicitly logs every anomaly (missing XML/image, empty background XML, out-of-bounds/clamped boxes, unrecognized classes) without silent discarding.

### Step 5: Train YOLO Detector
```bash
# Dry-run verification first
python scripts/train.py --env colab --config configs/train_config.yaml --dry-run

# Start transfer learning (all hyperparameters configurable via YAML or CLI)
python scripts/train.py \
  --env colab \
  --config configs/train_config.yaml \
  --name uatd_yolo11m_baseline \
  --model yolo11m.pt \
  --imgsz 640 \
  --batch-size 16 \
  --epochs 100 \
  --lr0 0.001 \
  --optimizer AdamW \
  --patience 20 \
  --seed 42
```

### Step 6: Validate & Tune Confidence Threshold (`val` Only)
```bash
python scripts/validate.py \
  --env colab \
  --weights /content/drive/MyDrive/UATD/results/checkpoints/uatd_yolo11m_baseline/best.pt \
  --run-tag uatd_yolo11m_baseline
```

### Step 7: Final Evaluation on Official Test 1 & Test 2 (Strictly Separate)
```bash
python scripts/evaluate.py \
  --env colab \
  --weights /content/drive/MyDrive/UATD/results/checkpoints/uatd_yolo11m_baseline/best.pt \
  --splits test1 test2 \
  --conf 0.25 \
  --run-tag uatd_yolo11m_baseline
```

### Step 8: Run Inference on Sonar Images
```bash
python scripts/predict.py \
  --env colab \
  --weights /content/drive/MyDrive/UATD/results/checkpoints/uatd_yolo11m_baseline/best.pt \
  --source /content/UATD/extracted_dataset/UATD_Test_1/images/00001.bmp \
  --conf 0.25
```

---

## 5. Running Synthetic Unit Tests Locally

Unit tests run purely on tiny synthetic temporary images/XMLs (never touching the real UATD dataset, never downloading model weights, and never executing ML training):

```bash
python -m unittest discover -s tests -v
```
