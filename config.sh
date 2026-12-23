RUN_DIR="$HOME/SpotteRuns/v4-from-v3-20261223"

DATASET_DIR="/Volumes/Samsung_T5/SpotteDatasets/ai/datasets/vision/nsfw/spotte-binary-v4"

TRAINING_PYTHON="$KIT_ROOT/.venv-training/bin/python"

V3_DIR="$PROJECT_ROOT/ai/training/artifacts/spotte-mobilenetv4-binary-v3-from-v1-exp01"

INIT_CHECKPOINT="$V3_DIR/mobilenetv4_spotte_binary.safetensors"
INIT_METADATA="$V3_DIR/metadata.json"

MODEL_OUTPUT_DIR="$RUN_DIR/artifacts/model"
EXPORT_OUTPUT_DIR="$RUN_DIR/artifacts/export"
REPORTS_DIR="$RUN_DIR/reports"
