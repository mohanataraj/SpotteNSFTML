# Spotte MobileNetV4 — Training, Export & Evaluation

This guide covers the complete workflow for training and evaluating a Spotte binary SFW/NSFW image classifier.

The workflow supports:

1. Initial environment setup.
2. Preparing a binary dataset.
3. Building a new dataset from additional SFW/NSFW sources.
4. Reusing an existing prepared dataset.
5. Training MobileNetV4 from an existing Spotte checkpoint.
6. Exporting FP32 and INT8 ExecuTorch models.
7. Evaluating validation and final test datasets.
8. Generating threshold and source-level error reports.

---

## 1. Directory structure

The training run uses a self-contained run directory.

```text
spotte-v4/
├── README.md
├── config.sh
├── spotte_pipeline.py
├── train_mobilenetv4_binary_v2.py
├── export_mobilenetv4_fp32_int8_xnnpack_v2.py
├── run_spotte_evaluation.sh
│
├── evaluation/
│   ├── evaluate_predict_one.py
│   └── analyze_spotte_evaluation.py
│
├── artifacts/
│   ├── model/
│   └── export/
│
├── reports/
│   ├── validation/
│   └── final-test/
│
└── logs/
```

The prepared datasets and pretrained checkpoints can remain on external storage. Model artifacts and evaluation reports are stored in the run directory.

## 2. Configure paths

Create or edit `config.sh`.

```bash
#!/usr/bin/env bash

# Run directory
RUN_DIR="$HOME/SpotteRuns/spotte-v4"

# Project and training environment
PROJECT_ROOT="$HOME/Documents/IOS_FRAMEWORKS/executorch/spotte_nsfw_executorch_pipeline"
KIT_ROOT="$PROJECT_ROOT/spotte_mobilenetv4_training_kit"

TRAINING_PYTHON="$KIT_ROOT/.venv-training/bin/python"

# Dataset storage
T5_ROOT="/Volumes/Samsung_T5/SpotteDatasets"

DATASET_DIR="$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v4"

V4_TRAIN="$DATASET_DIR/train"
V4_VAL="$DATASET_DIR/val"
V4_TEST="$DATASET_DIR/test"

# Initial checkpoint
INIT_CHECKPOINT="$PROJECT_ROOT/ai/training/artifacts/spotte-mobilenetv4-binary-v3-from-v1-exp01/mobilenetv4_spotte_binary.safetensors"

INIT_METADATA="$PROJECT_ROOT/ai/training/artifacts/spotte-mobilenetv4-binary-v3-from-v1-exp01/metadata.json"

# Run-specific outputs
MODEL_OUTPUT_DIR="$RUN_DIR/artifacts/model"
EXPORT_OUTPUT_DIR="$RUN_DIR/artifacts/export"

REPORTS_DIR="$RUN_DIR/reports"

V4_MODEL="$MODEL_OUTPUT_DIR"
```

Load the configuration:

```bash
source "$HOME/SpotteRuns/spotte-v4/config.sh"

mkdir -p "$RUN_DIR/artifacts/model"
mkdir -p "$RUN_DIR/artifacts/export"
mkdir -p "$RUN_DIR/reports/validation"
mkdir -p "$RUN_DIR/reports/final-test"
mkdir -p "$RUN_DIR/logs"
```

Check the configuration:

```bash
echo "RUN_DIR:          $RUN_DIR"
echo "DATASET_DIR:      $DATASET_DIR"
echo "TRAINING_PYTHON:  $TRAINING_PYTHON"
echo "INIT_CHECKPOINT:  $INIT_CHECKPOINT"
echo "MODEL_OUTPUT_DIR: $MODEL_OUTPUT_DIR"
echo "EXPORT_OUTPUT_DIR:$EXPORT_OUTPUT_DIR"

"$TRAINING_PYTHON" --version
```

## 3. Initial environment setup

Create the Python environment using the project's existing setup script.

```bash
bash "$KIT_ROOT/v2/setup_and_download_v2.sh"
```

Verify the required packages:

```bash
"$TRAINING_PYTHON" - <<'PY'
import torch
import torchvision
import executorch
import torchao
import PIL

print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("ExecuTorch:", executorch.__version__)
print("TorchAO:", torchao.__version__)
print("Pillow:", PIL.__version__)
PY
```

Verify the pipeline files:

```bash
ls -lh "$RUN_DIR"
ls -lh "$RUN_DIR/evaluation"
```

## 4. Initial dataset preparation

For the first run, prepare the base binary dataset.

The expected dataset structure is:

```text
spotte-binary-v4/
├── train/
│   ├── nsfw/
│   └── sfw/
├── calibration/
│   ├── nsfw/
│   └── sfw/
├── val/
│   ├── nsfw/
│   └── sfw/
└── test/
    ├── nsfw/
    └── sfw/
```

If preparing from source datasets, use the dataset preparation script:

```bash
"$TRAINING_PYTHON" "$RUN_DIR/prepare_spotte_binary_dataset.py" --help
```

Use the arguments documented by that script for your source dataset paths, class mapping, output directory and split configuration.

Do not overwrite an existing prepared dataset or change the final test split after it has been designated as the held-out evaluation set.

## 5. Build a dataset from additional sources

The reusable pipeline can combine an existing prepared base dataset with new SFW and NSFW source directories.

Example:

```bash
"$TRAINING_PYTHON" "$RUN_DIR/spotte_pipeline.py" build \
  --base-dataset "$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v3" \
  --nsfw "civitai_nsfw=$T5_ROOT/huggingface-datasets/spotte-v4/candidates/civitai_nsfw/images" \
  --nsfw "nsfw1024=$T5_ROOT/huggingface-datasets/spotte-v4/candidates/nsfw1024/images" \
  --sfw "fashion_controlnet=$T5_ROOT/huggingface-datasets/spotte-v4/candidates/fashion_controlnet/images" \
  --sfw "imnet1k_bikini_two_piece=$T5_ROOT/huggingface-datasets/spotte-bikini-v1/candidates/imnet1k_bikini_two_piece/images" \
  --output "$DATASET_DIR" \
  --dry-run
```

The dry run validates and scans the supplied sources, reports invalid images, exact duplicates and proposed split counts. It does not copy the images or create the completed output dataset.

After reviewing the preflight output, repeat the command without `--dry-run` to build the dataset.

The pipeline preserves the base dataset and adds new images using deterministic splits and SHA-256 duplicate detection.

## 6. Train and export the model

For a subsequent training run, reuse the prepared dataset:

```bash
"$TRAINING_PYTHON" "$RUN_DIR/spotte_pipeline.py" build \
  --output "$DATASET_DIR" \
  --reuse-existing \
  --train \
  --export \
  --run-id v4-from-v3-20261223 \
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
  --seed 20261221 \
  --calibration-per-class 256 \
  --runtime-check-images 64
```

**Note:** The flat-layout pipeline must support the explicit checkpoint and output-directory arguments used above. Confirm with:

```bash
"$TRAINING_PYTHON" "$RUN_DIR/spotte_pipeline.py" build --help
```

The training stage produces:

```text
artifacts/model/
├── mobilenetv4_spotte_binary.safetensors
└── metadata.json
```

The export stage produces:

```text
artifacts/export/
├── spotte_mobilenetv4_binary_fp32_xnnpack.pte
├── spotte_mobilenetv4_binary_int8_xnnpack.pte
└── quantization_export_report.json
```

The exporter also performs runtime parity checks against the PyTorch model.

## 7. Validation evaluation

Run validation evaluation after training and export.

```bash
bash "$RUN_DIR/run_spotte_evaluation.sh" \
  --run-id v4-from-v3-validation-20261223 \
  --data-root "$V4_VAL" \
  --checkpoint-dir "$V4_MODEL" \
  --threshold 0.50 \
  --thresholds 0.30,0.35,0.40,0.45,0.50,0.55,0.60 \
  --device auto \
  --max-errors 30 \
  --source-depth 1
```

The evaluator runs PyTorch inference on the validation images and generates predictions.

The analyzer calculates:

- Accuracy.
- NSFW recall.
- SFW recall.
- Precision.
- NSFW missed images.
- SFW false positives.
- Threshold trade-offs.
- Source-level error breakdowns.

Reports are saved under:

```text
reports/validation/
```

## 8. Inspect validation results

Inspect:

```bash
cat "$REPORTS_DIR/validation/analysis/analysis_report.txt"
```

Inspect the threshold sweep:

```bash
column -s, -t "$REPORTS_DIR/validation/analysis/threshold_sweep.csv" | less -S
```

Inspect source-level errors:

```bash
column -s, -t "$REPORTS_DIR/validation/analysis/source_error_breakdown.csv" | less -S
```

Inspect misclassified images:

```bash
column -s, -t "$REPORTS_DIR/validation/analysis/misclassified_at_threshold.csv" | less -S
```

Choose the operating threshold based on the intended moderation policy and inspected errors. Do not select a threshold from accuracy alone.

## 9. Final test evaluation

Only run the final test after:

1. Candidate model selection is complete.
2. The operating threshold is selected.
3. Validation errors have been inspected.
4. The model checkpoint and preprocessing configuration are frozen.

Run:

```bash
bash "$RUN_DIR/run_spotte_evaluation.sh" \
  --run-id v4-from-v3-final-test \
  --data-root "$V4_TEST" \
  --checkpoint-dir "$V4_MODEL" \
  --threshold 0.50 \
  --thresholds 0.50 \
  --device auto \
  --max-errors 30 \
  --source-depth 1 \
  --confirm-test
```

The test split is held out for final reporting. Do not repeatedly adjust the model or threshold against the same test results and continue calling that set an untouched final test.

Final reports are saved under:

```text
reports/final-test/
```

## 10. Direct Python evaluation commands

The shell runner above invokes these two Python scripts.

To run the prediction evaluator directly:

```bash
"$TRAINING_PYTHON" "$RUN_DIR/evaluation/evaluate_predict_one.py" \
  --data-root "$V4_VAL" \
  --checkpoint-dir "$V4_MODEL" \
  --threshold 0.50 \
  --device auto \
  --output-dir "$REPORTS_DIR/validation" \
  --max-errors 30
```

Then run the analysis script:

```bash
"$TRAINING_PYTHON" "$RUN_DIR/evaluation/analyze_spotte_evaluation.py" \
  --predictions "$REPORTS_DIR/validation/predictions.csv" \
  --output-dir "$REPORTS_DIR/validation/analysis" \
  --threshold 0.50 \
  --thresholds 0.30,0.35,0.40,0.45,0.50,0.55,0.60 \
  --source-depth 1 \
  --base-source-name base_v2_root
```

Use the shell runner for normal operation. Direct Python execution is useful for debugging individual stages.

## 11. Output summary

```text
spotte-v4/
├── artifacts/
│   ├── model/
│   │   ├── mobilenetv4_spotte_binary.safetensors
│   │   └── metadata.json
│   └── export/
│       ├── spotte_mobilenetv4_binary_fp32_xnnpack.pte
│       ├── spotte_mobilenetv4_binary_int8_xnnpack.pte
│       └── quantization_export_report.json
│
├── reports/
│   ├── validation/
│   │   ├── predictions.csv
│   │   ├── misclassified.csv
│   │   ├── summary.json
│   │   └── analysis/
│   └── final-test/
│       ├── predictions.csv
│       ├── misclassified.csv
│       ├── summary.json
│       └── analysis/
│
└── logs/
```

## 12. Important evaluation and deployment rules

- Keep the final test split separate from training and threshold selection.
- Preserve the exact training and preprocessing configuration with each model.
- Evaluate both SFW swimwear acceptance and NSFW detection.
- Inspect false positives and false negatives, not just aggregate accuracy.
- Evaluate the exported INT8 ExecuTorch model on-device before deployment.
- Use the same image resize, normalization, tensor layout, output interpretation and threshold in Android and iOS.
- Keep the selected model checkpoint, metadata, export report and evaluation reports together for reproducibility.

**A model is not production-ready based on PyTorch validation accuracy alone.** The exported mobile runtime, moderation thresholds, backend decision logic and real-world image behavior must also be verified.

## Evaluation Results — V4

### Final Test Evaluation

The Spotte MobileNetV4 binary classifier was evaluated on 5,310 images using an NSFW classification threshold of 0.50.

| Metric               |     Result |
| -------------------- | ---------: |
| Accuracy             | **98.23%** |
| NSFW Recall          | **98.58%** |
| SFW Recall           | **97.72%** |
| NSFW Precision       | **98.45%** |
| Total Images         |  **5,310** |
| NSFW False Negatives |     **45** |
| SFW False Positives  |     **49** |

### Dataset Source Breakdown

| Dataset                  | Images | Accuracy |
| ------------------------ | -----: | -------: |
| base_v2_root             |  1,971 |   96.55% |
| fashion_controlnet       |  1,157 |  100.00% |
| bikini_pleasure          |    962 |  100.00% |
| civitai_nsfw             |    653 |   99.08% |
| nsfw1024                 |    431 |   98.61% |
| imnet1k_bikini_two_piece |    136 |   89.71% |

The most significant SFW classification issue was found in `imnet1k_bikini_two_piece`, where 14 SFW images were incorrectly classified as NSFW. This dataset requires further review to improve covered swimwear and bikini classification.

### Threshold Analysis

The validation set was evaluated at thresholds from 0.30 to 0.60.

| Threshold | Accuracy | NSFW Recall | SFW Recall |
| --------: | -------: | ----------: | ---------: |
|      0.30 |   98.13% |      98.98% |     96.88% |
|      0.35 |   98.17% |      98.86% |     97.16% |
|      0.40 |   98.25% |      98.83% |     97.39% |
|      0.45 |   98.26% |      98.73% |     97.58% |
|      0.50 |   98.21% |      98.57% |     97.67% |
|      0.55 |   98.25% |      98.51% |     97.86% |
|      0.60 |   98.23% |      98.41% |     97.95% |

A threshold of 0.50 is retained as the current baseline. Threshold selection must balance NSFW detection against the rejection of legitimate SFW content.

### Training and Export

- Initialisation: V3 Spotte classifier checkpoint.
- Best epoch: 8.
- Best validation loss: 0.048786.
- FP32 ExecuTorch export: approximately 9.51 MiB.
- INT8 XNNPACK export: approximately 2.56 MiB.

### Runtime Parity

Runtime parity was checked against the FP32 reference using 64 images.

| Runtime | Top-1 Agreement | Cosine Similarity |
| ------- | --------------: | ----------------: |
| FP32    |            100% |        0.99999999 |
| INT8    |            100% |          0.976856 |

These are runtime parity results, not a full test-set evaluation of the exported INT8 model.

### Evaluation Reports

The evaluation pipeline generates:

- `predictions.csv`
- `misclassified.csv`
- `summary.json`
- `threshold_sweep.csv`
- `source_breakdown.csv`
- `source_error_breakdown.csv`
- `misclassified_at_threshold.csv`
- `analysis_summary.json`
- `analysis_report.txt`

### Visual Evaluation

Visual examples and diagnostic plots should be added under:

```text
docs/
└── evaluation/
    ├── confusion-matrix.png
    ├── threshold-analysis.png
    ├── sfw-examples.png
    └── classification-errors.png
```

Only use appropriately licensed, non-sensitive images in the public repository.

### Evaluation Notes

The final test report was rerun on the same held-out test set. This does not represent a second independent test set.

The current results are promising, but full INT8 evaluation on the target mobile runtime, additional swimwear false-positive analysis, and production monitoring remain necessary before treating this model as fully production-validated.
