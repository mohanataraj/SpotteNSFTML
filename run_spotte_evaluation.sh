#!/usr/bin/env bash
set -Eeuo pipefail

# Generic Spotte evaluation runner.
# Runs the existing PyTorch evaluator, then analyzes threshold trade-offs
# and source-level errors. Reads data/checkpoints; writes only reports.

if [[ -f "$HOME/spotte_env.sh" ]]; then
  # shellcheck disable=SC1090
  source "$HOME/spotte_env.sh"
else
  echo "ERROR: $HOME/spotte_env.sh not found." >&2
  exit 1
fi

: "${KIT_ROOT:?KIT_ROOT was not set by spotte_env.sh}"
: "${PROJECT_ROOT:?PROJECT_ROOT was not set by spotte_env.sh}"
: "${PYTHON:?PYTHON was not set by spotte_env.sh}"

EVAL_SCRIPT="$KIT_ROOT/v2/ai/evaluation/evaluate_predict_one.py"
ANALYZE_SCRIPT="$KIT_ROOT/v2/ai/evaluation/analyze_spotte_evaluation.py"

RUN_ID=""
DATA_ROOT=""
CHECKPOINT_DIR=""
THRESHOLD="0.50"
THRESHOLDS="0.30,0.35,0.40,0.45,0.50,0.55,0.60"
DEVICE="auto"
MAX_ERRORS="30"
OUTPUT_DIR=""
SOURCE_DEPTH="1"
BASE_SOURCE_NAME="base_v2_root"
ALLOW_OVERWRITE="0"
CONFIRM_TEST="0"

usage() {
  cat <<'EOF'
Usage:
  bash run_spotte_evaluation.sh \
    --run-id v3-exp01-validation \
    --data-root /path/to/dataset/val \
    --checkpoint-dir /path/to/model-checkpoint \
    [--threshold 0.50] \
    [--thresholds 0.30,0.35,0.40,0.45,0.50,0.55,0.60] \
    [--device auto|mps|cpu|cuda] \
    [--max-errors 30] \
    [--output-dir /path/to/report] \
    [--source-depth 1] \
    [--base-source-name base_v2_root] \
    [--overwrite] \
    [--confirm-test]

Examples:
  Validation:
    bash run_spotte_evaluation.sh --run-id v3-exp01-validation \
      --data-root "$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v3/val" \
      --checkpoint-dir "$PROJECT_ROOT/ai/training/artifacts/spotte-mobilenetv4-binary-v3-from-v1-exp01"

  Policy challenge set:
    bash run_spotte_evaluation.sh --run-id v3-exp01-policy-v1 \
      --data-root "$PROJECT_ROOT/ai/datasets/vision/nsfw/spotte-policy-eval-v1" \
      --checkpoint-dir "$PROJECT_ROOT/ai/training/artifacts/spotte-mobilenetv4-binary-v3-from-v1-exp01"

  Test split (requires explicit confirmation):
    bash run_spotte_evaluation.sh --run-id v3-exp01-test \
      --data-root "$T5_ROOT/ai/datasets/vision/nsfw/spotte-binary-v3/test" \
      --checkpoint-dir "$PROJECT_ROOT/ai/training/artifacts/spotte-mobilenetv4-binary-v3-from-v1-exp01" \
      --confirm-test
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-id) RUN_ID="${2:?Missing value for --run-id}"; shift 2 ;;
    --data-root) DATA_ROOT="${2:?Missing value for --data-root}"; shift 2 ;;
    --checkpoint-dir) CHECKPOINT_DIR="${2:?Missing value for --checkpoint-dir}"; shift 2 ;;
    --threshold) THRESHOLD="${2:?Missing value for --threshold}"; shift 2 ;;
    --thresholds) THRESHOLDS="${2:?Missing value for --thresholds}"; shift 2 ;;
    --device) DEVICE="${2:?Missing value for --device}"; shift 2 ;;
    --max-errors) MAX_ERRORS="${2:?Missing value for --max-errors}"; shift 2 ;;
    --output-dir) OUTPUT_DIR="${2:?Missing value for --output-dir}"; shift 2 ;;
    --source-depth) SOURCE_DEPTH="${2:?Missing value for --source-depth}"; shift 2 ;;
    --base-source-name) BASE_SOURCE_NAME="${2:?Missing value for --base-source-name}"; shift 2 ;;
    --overwrite) ALLOW_OVERWRITE="1"; shift ;;
    --confirm-test) CONFIRM_TEST="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$RUN_ID" ]] || { echo "ERROR: --run-id is required." >&2; usage >&2; exit 2; }
[[ -n "$DATA_ROOT" ]] || { echo "ERROR: --data-root is required." >&2; usage >&2; exit 2; }
[[ -n "$CHECKPOINT_DIR" ]] || { echo "ERROR: --checkpoint-dir is required." >&2; usage >&2; exit 2; }

[[ -f "$EVAL_SCRIPT" ]] || { echo "ERROR: Evaluator not found: $EVAL_SCRIPT" >&2; exit 1; }
[[ -f "$ANALYZE_SCRIPT" ]] || { echo "ERROR: Analyzer not found: $ANALYZE_SCRIPT" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "ERROR: Python not executable: $PYTHON" >&2; exit 1; }
[[ -d "$DATA_ROOT/nsfw" && -d "$DATA_ROOT/sfw" ]] || {
  echo "ERROR: --data-root must contain nsfw/ and sfw/ directories: $DATA_ROOT" >&2
  exit 1
}
[[ -s "$CHECKPOINT_DIR/mobilenetv4_spotte_binary.safetensors" ]] || {
  echo "ERROR: Checkpoint missing under: $CHECKPOINT_DIR" >&2
  exit 1
}
[[ -s "$CHECKPOINT_DIR/metadata.json" ]] || {
  echo "ERROR: metadata.json missing under: $CHECKPOINT_DIR" >&2
  exit 1
}

DATA_ROOT="$(cd "$DATA_ROOT" && pwd -P)"
CHECKPOINT_DIR="$(cd "$CHECKPOINT_DIR" && pwd -P)"

if [[ "$(basename "$DATA_ROOT")" == "test" && "$CONFIRM_TEST" != "1" ]]; then
  echo "ERROR: This looks like a test split. Add --confirm-test only after candidate selection." >&2
  exit 1
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$PROJECT_ROOT/ai/training/reports/$RUN_ID"
fi
mkdir -p "$(dirname "$OUTPUT_DIR")"

if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null || true)" ]] && [[ "$ALLOW_OVERWRITE" != "1" ]]; then
  echo "ERROR: Report directory already exists and is not empty: $OUTPUT_DIR" >&2
  echo "Choose a new --run-id/--output-dir, or pass --overwrite to replace reports." >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR"

ANALYSIS_OUTPUT="$OUTPUT_DIR/analysis"

if [[ "$ALLOW_OVERWRITE" == "1" ]]; then
  echo "WARNING: Existing report files with matching names may be overwritten." >&2
fi

echo
echo "============================================================"
echo "SPOTTE MODEL EVALUATION"
echo "============================================================"
echo "Run ID:       $RUN_ID"
echo "Data root:    $DATA_ROOT"
echo "Checkpoint:   $CHECKPOINT_DIR"
echo "Threshold:    $THRESHOLD"
echo "Device:       $DEVICE"
echo "Report:       $OUTPUT_DIR"
echo

echo "[1/2] Running existing individual-image PyTorch evaluator..."
"$PYTHON" "$EVAL_SCRIPT" \
  --data-root "$DATA_ROOT" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --threshold "$THRESHOLD" \
  --device "$DEVICE" \
  --output-dir "$OUTPUT_DIR" \
  --max-errors "$MAX_ERRORS"

echo
echo "[2/2] Analyzing threshold sweep and source-level errors..."
"$PYTHON" "$ANALYZE_SCRIPT" \
  --predictions "$OUTPUT_DIR/predictions.csv" \
  --output-dir "$ANALYSIS_OUTPUT" \
  --threshold "$THRESHOLD" \
  --thresholds "$THRESHOLDS" \
  --source-depth "$SOURCE_DEPTH" \
  --base-source-name "$BASE_SOURCE_NAME"

echo
echo "============================================================"
echo "SPOTTE EVALUATION COMPLETE"
echo "============================================================"
echo "Raw predictions:    $OUTPUT_DIR/predictions.csv"
echo "Raw mistakes:       $OUTPUT_DIR/misclassified.csv"
echo "Raw summary:        $OUTPUT_DIR/summary.json"
echo "Threshold sweep:    $ANALYSIS_OUTPUT/threshold_sweep.csv"
echo "Source breakdown:   $ANALYSIS_OUTPUT/source_breakdown.csv"
echo "Source errors:      $ANALYSIS_OUTPUT/source_error_breakdown.csv"
echo "Misclassified:      $ANALYSIS_OUTPUT/misclassified_at_threshold.csv"
echo "Readable report:    $ANALYSIS_OUTPUT/analysis_report.txt"
echo "============================================================"
