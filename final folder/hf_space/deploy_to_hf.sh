#!/bin/bash
# 🚀 1-Click Hugging Face Space Deployment Script
# Usage: ./deploy_to_hf.sh YOUR_HF_USERNAME YOUR_SPACE_NAME

set -e

if [ "$#" -ne 2 ]; then
    echo "Usage: ./deploy_to_hf.sh <HF_USERNAME> <SPACE_NAME>"
    echo "Example: ./deploy_to_hf.sh abhishekg lulc-satellite-segmentation"
    exit 1
fi

HF_USER=$1
SPACE_NAME=$2
HF_REPO_URL="https://huggingface.co/spaces/$HF_USER/$SPACE_NAME"

echo "=================================================="
echo "🛰️ Deploying LULC Segmentation to Hugging Face..."
echo "Target Repo: $HF_REPO_URL"
echo "=================================================="

# Check git-lfs
if ! command -v git-lfs &> /dev/null; then
    echo "Installing git-lfs tracking..."
fi

git lfs install
git lfs track "*.pth"

# Initialize temporary deployment directory
TEMP_DIR="/tmp/hf_deploy_$SPACE_NAME"
rm -rf "$TEMP_DIR"
mkdir -p "$TEMP_DIR"

echo "Cloning Hugging Face Space repository..."
git clone "$HF_REPO_URL" "$TEMP_DIR" || {
    echo "❌ Error cloning repository. Ensure you created the Space on huggingface.co/new-space first!"
    exit 1
}

# Copy app files
echo "Copying application code, requirements, and weights..."
cp app.py "$TEMP_DIR/"
cp requirements.txt "$TEMP_DIR/"
cp README.md "$TEMP_DIR/"
cp best_loveda_resnet50.pth "$TEMP_DIR/"

cd "$TEMP_DIR"
git add .
git commit -m "Deploy production LULC ResNet-50 SMP U-Net with 7-Tier Heuristics"
echo "Pushing to Hugging Face..."
git push origin main

echo "=================================================="
echo "🎉 DEPLOYMENT COMPLETE!"
echo "Your live app is building at: $HF_REPO_URL"
echo "=================================================="
