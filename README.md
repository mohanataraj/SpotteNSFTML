# Spotte MobileNetV4 — Training, Export & Evaluation

This repository contains the self-contained Spotte binary SFW/NSFW MobileNetV4 training and deployment pipeline.

It supports:

1. Creating a local Python environment.
2. Installing and verifying training/export dependencies.
3. Downloading ImageNet-pretrained MobileNetV4 weights.
4. Initializing from an existing Spotte binary checkpoint.
5. Preparing a binary SFW/NSFW dataset.
6. Building datasets from additional labelled sources.
7. Fine-tuning MobileNetV4.
8. Exporting FP32 and INT8 ExecuTorch XNNPACK models.
9. Evaluating predictions and generating threshold/error reports.

The repository uses a flat layout. All training, preparation, export and evaluation scripts are located inside this repository.

---

## 1. Repository structure

```text
SpotteNSFTML/
│
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
│
├── config.sh
├── spotte_pipeline.py
├── flatten_spotte_pipeline.py
│
├── download_mobilenetv4_imagenet.py
├── prepare_spotte_binary_dataset.py
├── train_mobilenetv4_binary_v2.py
├── export_mobilenetv4_fp32_int8_xnnpack_v2.py
│
├── run_spotte_evaluation.sh
│
├── evaluation/
│   ├── predict_one.py
│   ├── evaluate_predict_one.py
│   └── analyze_spotte_evaluation.py
│
├── artifacts/
│
├── .venv/
│
└── ...
```

`predict_one.py` is the shared inference helper required by `evaluate_predict_one.py`. Make sure it is present in the evaluation directory.

The recommended layout separates the source repository from datasets, pretrained checkpoints, trained models and reports.

## 2. Configure project paths

Set the repository path and activate the local environment.

```bash
export PROJECT="$HOME/Documents/IOS_FRAMEWORKS/executorch/SpotteNSFTML"

cd "$PROJECT"

export PYTHON="$PROJECT/.venv/bin/python"

export T5_ROOT="/Volumes/Samsung_T5/SpotteDatasets"

export RUN_ROOT="$HOME/SpotteRuns/spotte-mobilenetv4"

export DATASET_DIR="$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v4"

export MODEL_OUTPUT_DIR="$RUN_ROOT/artifacts/model"

export EXPORT_OUTPUT_DIR="$RUN_ROOT/artifacts/executorch-xnnpack"

export REPORTS_DIR="$RUN_ROOT/reports"

mkdir -p \
  "$RUN_ROOT" \
  "$MODEL_OUTPUT_DIR" \
  "$EXPORT_OUTPUT_DIR" \
  "$REPORTS_DIR"

source "$PROJECT/.venv/bin/activate"

echo "PROJECT: $PROJECT"
echo "PYTHON: $PYTHON"
echo "DATASET: $DATASET_DIR"
echo "MODEL OUTPUT: $MODEL_OUTPUT_DIR"
echo "EXPORT OUTPUT: $EXPORT_OUTPUT_DIR"

"$PYTHON" --version
```

For a new experiment, use a unique `RUN_ROOT` so that previous checkpoints and reports remain untouched.

## 3. Install the Python environment

### Requirements

The environment used for the successful smoke test was:

| Package      | Version   |
| ------------ | --------- |
| Python       | 3.11      |
| PyTorch      | 2.15.0    |
| TorchVision  | 0.29.2    |
| ExecuTorch   | 1.6.0     |
| TorchAO      | 0.18.0    |
| timm         | Installed |
| safetensors  | Installed |
| NumPy        | Installed |
| Pillow       | Installed |
| scikit-learn | Installed |

The project also uses pandas, matplotlib and Hugging Face Hub utilities where required.

### Create `requirements.txt`

```text
torch==2.15.0
torchvision==0.29.2
torchao==0.18.0
executorch==1.6.0

timm
safetensors

numpy
Pillow
scikit-learn
pandas
matplotlib
huggingface_hub
```

### Fresh installation

Run from the repository root:

```bash
cd "$PROJECT"

python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel

python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r requirements.txt
```

Check dependency consistency:

```bash
python -m pip check
```

Save the exact installed environment:

```bash
python -m pip freeze > requirements-lock.txt
```

To recreate an environment from the lock file later:

```bash
python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r requirements-lock.txt
```

### Verify installation

```bash
python - <<'PY'
import importlib.metadata as metadata

import torch
import torchvision
import torchao
import timm
import safetensors
import numpy
import PIL
import sklearn

print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("TorchAO:", torchao.__version__)
print("ExecuTorch:", metadata.version("executorch"))
print("timm:", timm.__version__)
print("NumPy:", numpy.__version__)
print("Pillow:", PIL.__version__)
print("scikit-learn:", sklearn.__version__)
print("MPS available:", torch.backends.mps.is_available())

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

print("XNNPACK import: OK")

from torchao.quantization.pt2e import move_exported_model_to_eval

print("TorchAO PT2E import: OK")

print("\nSPOTTE ENVIRONMENT VERIFIED")
PY
```

Note: obtain the ExecuTorch version using `importlib.metadata.version("executorch")`. Do not rely on `executorch.__version__`.

## 4. Download the pretrained MobileNetV4 model

The repository includes:

```text
download_mobilenetv4_imagenet.py
```

This is the downloader for the ImageNet initialization path.

Before downloading, inspect the actual script arguments:

```bash
"$PYTHON" "$PROJECT/download_mobilenetv4_imagenet.py" --help
```

Use the arguments reported by this script to select the download destination. Do not assume the downloader's output filenames or command-line options.

Keep downloaded files outside the Git repository:

```bash
mkdir -p "$RUN_ROOT/pretrained/imagenet"
```

After downloading, define the actual output paths:

```bash
export IMAGENET_WEIGHTS="$RUN_ROOT/pretrained/imagenet/<weights-file>.safetensors"

export IMAGENET_METADATA="$RUN_ROOT/pretrained/imagenet/<metadata-file>.json"
```

Verify:

```bash
test -f "$IMAGENET_WEIGHTS" || exit 1
test -f "$IMAGENET_METADATA" || exit 1
```

The ImageNet initialization mode requires an ImageNet-1K checkpoint and matching metadata declaring 1,000 source classes.

### Alternative: initialize from an existing Spotte checkpoint

For an existing trained Spotte model, downloading ImageNet weights is unnecessary.

Example:

```bash
export INIT_CHECKPOINT="/path/to/mobilenetv4_spotte_binary.safetensors"

export INIT_METADATA="/path/to/metadata.json"

test -f "$INIT_CHECKPOINT" || exit 1
test -f "$INIT_METADATA" || exit 1
```

The initialization mode is:

```text
--init-from spotte-v1
```

The trainer verifies the architecture, two-class mapping and input contract before loading the checkpoint.

**Important:** The successful December 25, 2026 smoke test used this existing Spotte initialization path. It did not download ImageNet weights.

## 5. Prepare the binary dataset

The model uses two classes:

```text
nsfw
sfw
```

The expected prepared dataset layout is:

```text
spotte-binary/
│
├── train/
│   ├── nsfw/
│   └── sfw/
│
├── calibration/
│   ├── nsfw/
│   └── sfw/
│
├── val/
│   ├── nsfw/
│   └── sfw/
│
└── test/
    ├── nsfw/
    └── sfw/
```

The calibration split is reserved for post-training static INT8 quantization.

The validation split is used for model selection and threshold analysis.

The final test split must remain separate until the model and threshold are selected.

### Prepare a dataset using the preparation script

Inspect the available arguments:

```bash
"$PYTHON" "$PROJECT/prepare_spotte_binary_dataset.py" --help
```

The preparation script uses its configured source dataset layout. Review its source directories and label mapping before running it.

For the DeepGHS-style dataset used in the smoke test, the source folders were:

```text
public-deepghs/
└── extracted/
    └── nsfw_dataset_v1/
        ├── neutral/
        ├── porn/
        └── hentai/
```

Only use appropriately labelled source images for real training.

### Example preparation command

The following reproduces the working preparation invocation from the smoke-test setup. It assumes the expected source directories have already been populated.

```bash
export PREP_ROOT="$RUN_ROOT/preparation"

export SOURCE_ROOT="$PREP_ROOT/ai/datasets/vision/nsfw/public-deepghs/extracted/nsfw_dataset_v1"

export PREP_DATASET="$PREP_ROOT/ai/datasets/vision/nsfw/spotte-binary-v1"

mkdir -p \
  "$SOURCE_ROOT/neutral" \
  "$SOURCE_ROOT/porn" \
  "$SOURCE_ROOT/hentai" \
  "$PREP_ROOT/workdir"

(
  cd "$PREP_ROOT/workdir"

  "$PYTHON" "$PROJECT/prepare_spotte_binary_dataset.py" \
    --seed 20261225 \
    --calibration 0.20 \
    --val 0.10 \
    --test 0.10
)
```

The command uses the preparation script's configured directory layout. Check its source and `--help` before adapting it to a different dataset location.

Verify the resulting dataset:

```bash
for SPLIT in train calibration val test; do
  echo "========== $SPLIT =========="

  for CLASS in nsfw sfw; do
    COUNT=$(find "$PREP_DATASET/$SPLIT/$CLASS" -type f | wc -l)
    echo "$CLASS: $COUNT"
  done
done
```

### Dataset integrity

Before training:

- Confirm labels are correct.
- Remove corrupt images.
- Check SHA-256 duplicates.
- Avoid leakage across train, calibration, validation and test.
- Keep covered swimwear and bikinis in the SFW category where they satisfy Spotte's content policy.
- Keep prohibited nudity and explicit exposure in NSFW.
- Do not use arbitrary labels to claim model performance.

## 6. Build a dataset from additional sources

The pipeline can reuse a prepared base dataset and add new SFW/NSFW sources.

Inspect its command-line options:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build --help
```

Example:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build \
  --base-dataset "$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v3" \
  --nsfw "civitai_nsfw=/path/to/civitai_nsfw/images" \
  --nsfw "nsfw1024=/path/to/nsfw1024/images" \
  --sfw "fashion_controlnet=/path/to/fashion_controlnet/images" \
  --sfw "imnet1k_bikini_two_piece=/path/to/bikini_images" \
  --output "$DATASET_DIR" \
  --seed 20261225 \
  --dry-run
```

Review the dry-run output before building.

Then repeat without `--dry-run`:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build \
  --base-dataset "$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v3" \
  --nsfw "civitai_nsfw=/path/to/civitai_nsfw/images" \
  --nsfw "nsfw1024=/path/to/nsfw1024/images" \
  --sfw "fashion_controlnet=/path/to/fashion_controlnet/images" \
  --sfw "imnet1k_bikini_two_piece=/path/to/bikini_images" \
  --output "$DATASET_DIR" \
  --seed 20261225
```

The pipeline supports deterministic source splitting, duplicate detection and prepared dataset reuse.

Do not overwrite an existing dataset without first preserving its original version.

## 7. Train and export MobileNetV4

The training and export process is controlled by:

```text
spotte_pipeline.py
```

It calls:

```text
train_mobilenetv4_binary_v2.py
export_mobilenetv4_fp32_int8_xnnpack_v2.py
```

Check the current supported arguments:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build --help
```

### Option A: Initialize from an existing Spotte checkpoint

```bash
export INIT_MODE="spotte-v1"
```

Run:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build \
  --output "$DATASET_DIR" \
  --reuse-existing \
  --train \
  --export \
  --run-id spotte-mobilenetv4-experiment-01 \
  --init-from spotte-v1 \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --init-metadata "$INIT_METADATA" \
  --model-output-dir "$MODEL_OUTPUT_DIR" \
  --export-output-dir "$EXPORT_OUTPUT_DIR" \
  --batch-size 8 \
  --head-epochs 0 \
  --finetune-epochs 15 \
  --device auto \
  --workers 0 \
  --seed 20261225 \
  --calibration-per-class 256 \
  --runtime-check-images 64
```

### Option B: Initialize from ImageNet

After downloading the ImageNet weights and metadata:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build \
  --output "$DATASET_DIR" \
  --reuse-existing \
  --train \
  --export \
  --run-id spotte-mobilenetv4-imagenet-experiment-01 \
  --init-from imagenet \
  --imagenet-weights "$IMAGENET_WEIGHTS" \
  --imagenet-metadata "$IMAGENET_METADATA" \
  --model-output-dir "$MODEL_OUTPUT_DIR" \
  --export-output-dir "$EXPORT_OUTPUT_DIR" \
  --batch-size 8 \
  --head-epochs 5 \
  --finetune-epochs 15 \
  --device auto \
  --workers 0 \
  --seed 20261225 \
  --calibration-per-class 256 \
  --runtime-check-images 64
```

The training script uses:

```text
Architecture: mobilenetv4_conv_small.e2400_r224_in1k
Classifier: Linear(1280, 2)

Class order:
0 = nsfw
1 = sfw
```

The actual training duration, learning rates, batch size and calibration sample counts should be selected based on dataset size and hardware.

### Output structure

```text
artifacts/
├── model/
│   ├── mobilenetv4_spotte_binary.safetensors
│   ├── metadata.json
│   └── training_history.json
│
└── executorch-xnnpack/
    ├── spotte_mobilenetv4_binary_fp32_xnnpack.pte
    ├── spotte_mobilenetv4_binary_int8_xnnpack.pte
    └── quantization_export_report.json
```

Use separate model and export directories for every candidate run.

## 8. Export and runtime parity

The exporter produces two models:

| Export       | Description                    |
| ------------ | ------------------------------ |
| FP32 XNNPACK | Floating-point reference model |
| INT8 XNNPACK | Static PT2E quantized model    |

The input contract is:

```text
Shape:       1 x 3 x 224 x 224
Dtype:       float32
Layout:      NCHW
Color:       RGB
Range:       0.0 to 1.0
Resize:      224 x 224 bilinear
Normalize:   Embedded inside the model wrapper
```

ImageNet normalization:

```text
Mean = [0.485, 0.456, 0.406]
Std  = [0.229, 0.224, 0.225]
```

The exporter performs calibration using the dedicated calibration split and checks actual ExecuTorch PTE runtime outputs.

Review:

```bash
cat "$EXPORT_OUTPUT_DIR/quantization_export_report.json"
```

Do not treat PyTorch-to-PTE parity as proof of real-world classification accuracy.

## 9. Evaluation setup

The evaluation scripts are:

```text
evaluation/
├── predict_one.py
├── evaluate_predict_one.py
└── analyze_spotte_evaluation.py
```

`predict_one.py` contains the shared model-loading and image-inference implementation.

The evaluator imports:

```python
from predict_one import (
    choose_device,
    get_default_checkpoint_dir,
    load_model,
    find_images,
    predict,
)
```

Verify that all three files exist:

```bash
ls -lh "$PROJECT/evaluation/"
```

Check Python syntax:

```bash
"$PYTHON" -m py_compile \
  "$PROJECT/evaluation/predict_one.py" \
  "$PROJECT/evaluation/evaluate_predict_one.py" \
  "$PROJECT/evaluation/analyze_spotte_evaluation.py"
```

The helper must reproduce the trainer's architecture, RGB preprocessing, 224 x 224 resizing, normalization and class ordering.

## 10. Validation evaluation

Evaluate validation images after training.

```bash
export VAL_DIR="$DATASET_DIR/val"

export VAL_REPORTS="$REPORTS_DIR/validation"

mkdir -p "$VAL_REPORTS"

set -e

PYTHONPATH="$PROJECT/evaluation${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON" "$PROJECT/evaluation/evaluate_predict_one.py" \
  --data-root "$VAL_DIR" \
  --checkpoint-dir "$MODEL_OUTPUT_DIR" \
  --threshold 0.50 \
  --device auto \
  --output-dir "$VAL_REPORTS" \
  --max-errors 30
```

Verify predictions were generated:

```bash
test -s "$VAL_REPORTS/predictions.csv"
test -s "$VAL_REPORTS/summary.json"
```

Run analysis:

```bash
"$PYTHON" "$PROJECT/evaluation/analyze_spotte_evaluation.py" \
  --predictions "$VAL_REPORTS/predictions.csv" \
  --output-dir "$VAL_REPORTS/analysis" \
  --threshold 0.50 \
  --thresholds 0.30,0.35,0.40,0.45,0.50,0.55,0.60 \
  --source-depth 1 \
  --base-source-name base_v4_root
```

Inspect:

```bash
cat "$VAL_REPORTS/analysis/analysis_report.txt"

column -s, -t "$VAL_REPORTS/analysis/threshold_sweep.csv" | less -S

column -s, -t "$VAL_REPORTS/analysis/source_error_breakdown.csv" | less -S

column -s, -t "$VAL_REPORTS/analysis/misclassified_at_threshold.csv" | less -S
```

Review false positives and false negatives before choosing the operating threshold.

## 11. Final test evaluation

Only run final testing after:

1. Candidate selection is complete.
2. Validation errors have been reviewed.
3. The operating threshold has been selected.
4. The checkpoint and preprocessing configuration are frozen.

Run:

```bash
export TEST_DIR="$DATASET_DIR/test"

export TEST_REPORTS="$REPORTS_DIR/final-test"

mkdir -p "$TEST_REPORTS"

set -e

PYTHONPATH="$PROJECT/evaluation${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON" "$PROJECT/evaluation/evaluate_predict_one.py" \
  --data-root "$TEST_DIR" \
  --checkpoint-dir "$MODEL_OUTPUT_DIR" \
  --threshold 0.50 \
  --device auto \
  --output-dir "$TEST_REPORTS" \
  --max-errors 30
```

Analyze:

```bash
"$PYTHON" "$PROJECT/evaluation/analyze_spotte_evaluation.py" \
  --predictions "$TEST_REPORTS/predictions.csv" \
  --output-dir "$TEST_REPORTS/analysis" \
  --threshold 0.50 \
  --thresholds 0.50 \
  --source-depth 1 \
  --base-source-name base_v4_root
```

The final test split must not become another threshold-tuning set.

## 12. Evaluation output

```text
reports/
├── validation/
│   ├── predictions.csv
│   ├── misclassified.csv
│   ├── summary.json
│   └── analysis/
│       ├── threshold_sweep.csv
│       ├── source_breakdown.csv
│       ├── source_error_breakdown.csv
│       ├── misclassified_at_threshold.csv
│       ├── analysis_summary.json
│       └── analysis_report.txt
│
└── final-test/
    ├── predictions.csv
    ├── misclassified.csv
    ├── summary.json
    └── analysis/
```

The evaluation summary contains:

- Accuracy.
- NSFW recall.
- SFW recall.
- NSFW precision.
- NSFW false negatives.
- SFW false positives.
- Confusion counts.
- Per-image prediction scores.

## 13. Reproducible smoke test

A small smoke test verifies the complete workflow without running a production training job.

The December 25, 2026 smoke test used 200 FiftyOne images with intentionally arbitrary labels.

```text
train:       nsfw=60 sfw=60
calibration: nsfw=20 sfw=20
val:         nsfw=10 sfw=10
test:        nsfw=10 sfw=10
```

Training command:

```bash
"$PYTHON" "$PROJECT/spotte_pipeline.py" build \
  --output "$SMOKE_DATASET" \
  --reuse-existing \
  --train \
  --export \
  --run-id fiftyone-smoke-20261225 \
  --init-from spotte-v1 \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --init-metadata "$INIT_METADATA" \
  --model-output-dir "$SMOKE_ROOT/model" \
  --export-output-dir "$SMOKE_ROOT/executorch-xnnpack" \
  --batch-size 8 \
  --head-epochs 0 \
  --finetune-epochs 1 \
  --device auto \
  --workers 0 \
  --calibration-per-class 20 \
  --runtime-check-images 8 \
  --seed 20261225
```

### Observed smoke-test outputs

Training:

| Metric              |   Result |
| ------------------- | -------: |
| Best epoch          |        1 |
| Training loss       |   2.2482 |
| Training accuracy   |   49.17% |
| Validation loss     | 1.245161 |
| Validation accuracy |   55.00% |

Export:

| Artifact               |     Size |
| ---------------------- | -------: |
| FP32 XNNPACK PTE       | 9.51 MiB |
| INT8 XNNPACK PTE       | 2.56 MiB |
| INT8 / FP32 size ratio |    26.9% |

Runtime parity:

| Metric                 |       FP32 |    INT8 |
| ---------------------- | ---------: | ------: |
| Images checked         |          8 |       8 |
| Mean absolute error    | 0.00000597 | 0.25363 |
| Maximum absolute error | 0.00001836 | 0.57972 |
| Mean cosine similarity | 0.99999996 | 0.97122 |
| Top-1 agreement        |       100% |    100% |

These results confirm that the training and export workflow executed and that both PTE models ran.

**The smoke-test labels were arbitrary. The reported training and validation metrics are not meaningful NSFW classification results.** The final test evaluation is a separate step and must not be described as passed until its report exists.

## 14. Historical V4 evaluation results

The following results are retained from a previous V4 evaluation run. They are historical results, not measurements from the December 25 smoke test.

### Final test

| Metric               | Result |
| -------------------- | -----: |
| Total images         |  5,310 |
| Accuracy             | 98.23% |
| NSFW recall          | 98.58% |
| SFW recall           | 97.72% |
| NSFW precision       | 98.45% |
| NSFW false negatives |     45 |
| SFW false positives  |     49 |

### Dataset source breakdown

| Dataset                  | Images | Accuracy |
| ------------------------ | -----: | -------: |
| base_v2_root             |  1,971 |   96.55% |
| fashion_controlnet       |  1,157 |  100.00% |
| bikini_pleasure          |    962 |  100.00% |
| civitai_nsfw             |    653 |   99.08% |
| nsfw1024                 |    431 |   98.61% |
| imnet1k_bikini_two_piece |    136 |   89.71% |

The most significant reported SFW issue was in `imnet1k_bikini_two_piece`, where 14 images were classified as NSFW.

### Historical threshold analysis

| Threshold | Accuracy | NSFW recall | SFW recall |
| --------: | -------: | ----------: | ---------: |
|      0.30 |   98.13% |      98.98% |     96.88% |
|      0.35 |   98.17% |      98.86% |     97.16% |
|      0.40 |   98.25% |      98.83% |     97.39% |
|      0.45 |   98.26% |      98.73% |     97.58% |
|      0.50 |   98.21% |      98.57% |     97.67% |
|      0.55 |   98.25% |      98.51% |     97.86% |
|      0.60 |   98.23% |      98.41% |     97.95% |

Threshold 0.50 remains the historical baseline, subject to fresh validation and policy-specific review.

### Historical export and parity

| Metric                 |   Result |
| ---------------------- | -------: |
| FP32 PTE               | 9.51 MiB |
| INT8 PTE               | 2.56 MiB |
| FP32 top-1 agreement   |     100% |
| INT8 top-1 agreement   |     100% |
| INT8 cosine similarity | 0.976856 |

These parity results do not constitute a full INT8 test-set evaluation.

## 15. Deployment requirements

Before using a candidate in Spotte:

- Verify SFW swimwear and bikini acceptance.
- Verify prohibited nudity detection.
- Inspect false negatives and false positives.
- Evaluate the chosen threshold using genuine held-out data.
- Run FP32 and INT8 models on real iOS and Android devices.
- Check identical resize and RGB preprocessing.
- Check input tensor layout and data range.
- Check output-logit ordering.
- Check probability interpretation and threshold behavior.
- Test backend moderation behavior and failure handling.

The model is not production-ready solely because PyTorch validation accuracy is high or PTE runtime parity succeeds.

The current product policy is binary:

```text
SFW:
Covered clothing, ordinary swimwear and covered bikinis.

NSFW:
Prohibited nudity and exposed anatomy under Spotte's moderation policy.
```

## 16. Git and artifact management

Keep generated environments, private datasets, checkpoints and exported models out of the source repository unless they are intentionally being published.

Useful `.gitignore` entries:

```gitignore
.venv/
__pycache__/
*.py[cod]

artifacts/
reports/
logs/

*.pte
*.safetensors

.env
.env.*
```

Check before committing:

```bash
git status --short

git ls-files | grep -Ei \
'(\.safetensors$|\.pte$|\.env$|secret|credential|token|\.pem$|\.key$)'
```

Commit source code and documentation:

```bash
git add README.md requirements.txt requirements-lock.txt \
  *.py evaluation/*.py config.sh

git commit -m "Document self-contained MobileNetV4 training and evaluation"

git push origin main
```

Only publish model artifacts to Hugging Face or another model registry after reviewing their metadata, licensing and intended visibility.

---

## 17. Quick-start command summary

For a new environment:

```bash
cd "$HOME/Documents/IOS_FRAMEWORKS/executorch/SpotteNSFTML"

python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel

python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r requirements.txt

python -m pip check
```

For an existing prepared dataset and Spotte checkpoint:

```bash
export PROJECT="$HOME/Documents/IOS_FRAMEWORKS/executorch/SpotteNSFTML"

export PYTHON="$PROJECT/.venv/bin/python"

export DATASET_DIR="/path/to/prepared/spotte-binary"

export INIT_CHECKPOINT="/path/to/mobilenetv4_spotte_binary.safetensors"

export INIT_METADATA="/path/to/metadata.json"

export RUN_ROOT="$HOME/SpotteRuns/spotte-new-experiment"

mkdir -p "$RUN_ROOT/model" "$RUN_ROOT/executorch-xnnpack"

"$PYTHON" "$PROJECT/spotte_pipeline.py" build \
  --output "$DATASET_DIR" \
  --reuse-existing \
  --train \
  --export \
  --run-id spotte-experiment-01 \
  --init-from spotte-v1 \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --init-metadata "$INIT_METADATA" \
  --model-output-dir "$RUN_ROOT/model" \
  --export-output-dir "$RUN_ROOT/executorch-xnnpack" \
  --batch-size 8 \
  --head-epochs 0 \
  --finetune-epochs 15 \
  --device auto \
  --workers 0 \
  --calibration-per-class 256 \
  --runtime-check-images 64 \
  --seed 20261225

```

For evaluation, run the validation commands in Section 10 first, inspect the reports, and only then run the final-test commands in Section 11.
