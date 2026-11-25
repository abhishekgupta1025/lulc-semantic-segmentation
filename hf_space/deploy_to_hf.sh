#!/bin/bash
# 1-Click Hugging Face Space Deployment Script
# Usage: ./deploy_to_hf.sh YOUR_HF_USERNAME YOUR_SPACE_NAME

set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: ./deploy_to_hf.sh <HF_USERNAME> <SPACE_NAME>"
    echo "Example: ./deploy_to_hf.sh abhishekg lulc-satellite-segmentation"
    exit 1
fi

HF_USER=$1
SPACE_NAME=$2
HF_REPO_URL="https://huggingface.co/spaces/$HF_USER/$SPACE_NAME"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WEIGHTS_FILE="${LULC_WEIGHTS_PATH:-$REPO_ROOT/best_loveda_resnet50.pth}"

if [ ! -f "$WEIGHTS_FILE" ]; then
    echo "Error: Weights file not found at '$WEIGHTS_FILE'."
    echo "Set LULC_WEIGHTS_PATH or place best_loveda_resnet50.pth in $REPO_ROOT."
    exit 1
fi

echo "=================================================="
echo "Deploying LULC Segmentation to Hugging Face..."
echo "Target Repo: $HF_REPO_URL"
echo "=================================================="

git lfs install
git lfs track "*.pth"

TEMP_DIR="/tmp/hf_deploy_$SPACE_NAME"
rm -rf "$TEMP_DIR"
mkdir -p "$TEMP_DIR"

echo "Cloning Hugging Face Space repository..."
git clone "$HF_REPO_URL" "$TEMP_DIR" || {
    echo "Error cloning repository. Ensure the Space exists on huggingface.co."
    exit 1
}

echo "Copying application code, shared src/, examples, and weights..."
cp "$SCRIPT_DIR/app.py" "$TEMP_DIR/"
cp "$SCRIPT_DIR/requirements.txt" "$TEMP_DIR/"
cp "$SCRIPT_DIR/README.md" "$TEMP_DIR/"
cp -r "$SCRIPT_DIR/examples" "$TEMP_DIR/"
cp -r "$REPO_ROOT/src" "$TEMP_DIR/"
cp "$WEIGHTS_FILE" "$TEMP_DIR/best_loveda_resnet50.pth"

cd "$TEMP_DIR"
git add .
git commit -m "Deploy LULC ResNet-50 SMP U-Net with 7-Tier Post-Processing"
git push origin main

echo "=================================================="
echo "DEPLOYMENT COMPLETE: $HF_REPO_URL"
echo "=================================================="
