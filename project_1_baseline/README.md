# 🛰️ Land Use Land Cover (LULC) Semantic Segmentation — BASELINE SYSTEM (V1)

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, IIT Kharagpur (April 2026)  
**Dataset:** Sentinel-2 Multi-Spectral Imagery (149.6k patches) & LoveDA High-Resolution Sub-Meter Benchmark  

---

## 📌 1. Project Overview & Architecture
This project implements the **Baseline Multi-Class LULC Semantic Segmentation Pipeline** using a deep convolutional encoder-decoder network combined with a deterministic probability-space post-processing heuristic engine.

```
Input Satellite RGB Tile (1024x1024)
  │
  ▼
Deep Feature Extractor (ResNet-50 ImageNet-Pretrained Backbone)
  │
  ▼
Feature Decoder (Segmentation Models PyTorch U-Net Decoder)
  │  Parameters: 32,577,287 (32.58M)
  ▼
Logit Banning (Tier 0: -1e9 on Non-Actionable Background Classes 0 and 1)
  │
  ▼
7-Tier Cascaded Probability Heuristics (Shadow Reclaimer, Canopy Fix, Road Inception)
  │
  ▼
OpenCV Morphological Road Closing (7x7 Structuring Element)
  │
  ▼
6-Class LULC Mask (Building, Road, Water, Barren, Forest, Agriculture)
```

---

## 📊 2. Baseline Model Performance & Benchmarks

| Metric / Specification | Baseline Value |
| :--- | :--- |
| **Model Backbone** | ResNet-50 (`smp.Unet`) |
| **Total Parameters** | `32,577,287` ($32.58\text{M}$) |
| **Loss Function** | Hybrid Focal Loss + Dice Loss ($\alpha=0.5, \beta=0.5$) |
| **Sentinel-2 Test Accuracy** | **`82.95%`** (vs Random Forest baseline @ 55.01%) |
| **Inference Latency (CPU)** | `~2.1 seconds` ($< 45\text{ms}$ on NVIDIA T4/A100 GPU) |
| **Actionable Classes** | Building (🟥), Road (🟨), Water (🟦), Barren (⬜), Forest (🟩), Agriculture (🪀) |

---

## 📁 3. Directory Layout

```
project_1_baseline/
├── 📁 code/
│   ├── training.py                  # Sentinel-2 Custom U-Net Training Loop
│   ├── deployement.py               # Prototype 6-Tier Deployment Script
│   ├── final_inference_pipeline.py  # Production 7-Tier + OpenCV Road Closing Script
│   └── deployement_fix.txt          # PyTorch Module Prefix Cleanup Documentation
├── 📁 hf_space/
│   ├── app.py                       # Baseline Gradio Web Application + Upload Specs + Example Gallery
│   ├── examples/                    # Pre-loaded Sub-Meter Satellite Test Samples
│   ├── requirements.txt             # Pinned Dependencies (Torch, Gradio, SMP, OpenCV)
│   ├── deploy_to_hf.sh              # One-Click Hugging Face Spaces Deployment Script
│   ├── README.md                    # Hugging Face Space Configuration Header
│   └── best_loveda_resnet50.pth     # Production ResNet-50 SMP Checkpoint (124.4 MB)
├── 📁 models/
│   ├── best_loveda_resnet50.pth     # 32.58M Parameter Checkpoint
│   └── unet_lulc_weights_full.pth   # 7.71M Parameter Sentinel-2 Checkpoint
├── 📁 notebooks/
│   ├── Sen2_LULC_Training_Colab.ipynb
│   └── LoveDA_ResNet50_Deployment_Colab.ipynb
├── 📁 reports_and_presentations/
│   ├── LULC_MASTER_COMPREHENSIVE_REPORT.pdf  # 4-Page Master Visual Executive PDF
│   ├── Abhishek_Gupta_23CE10003_Academic_Report.pdf
│   ├── LULC_PROJECT_EXECUTIVE_REPORT.pdf
│   ├── LULC_Presentation_SlideDeck.pdf
│   └── LULC_Presentation_SlideDeck.pptx
└── 📁 sample_outputs/
```

---

## 🚀 4. How to Run Locally

```bash
# 1. Activate Environment
source ../.venv/bin/activate

# 2. Launch Baseline Gradio Server
cd hf_space
python app.py
```
Open **`http://localhost:7860`** in your browser.
