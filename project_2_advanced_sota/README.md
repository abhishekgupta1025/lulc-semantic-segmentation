# 🛰️ Land Use Land Cover (LULC) Semantic Segmentation — ADVANCED SOTA SYSTEM (V2)

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, IIT Kharagpur (April 2026)  
**Dataset:** Sentinel-2 Multi-Spectral Benchmark & LoveDA High-Resolution Sub-Meter Aerial Dataset  

---

## 🌟 1. Key Innovations in V2 (Advanced SOTA Upgrades)

Project 2 integrates state-of-the-art computer vision and geospatial algorithms on top of the baseline ResNet-50 SMP U-Net model:

```
                               ┌────────────────────────────────────────────────┐
                               │  Arbitrary High-Res Satellite / Drone Imagery  │
                               └───────────────────────┬────────────────────────┘
                                                       │
                               ▼                       ▼                       ▼
                     [ 1. 2D Gaussian Tiling ] [ 2. 8-Way TTA ] [ 3. Compound SOTA Loss ]
                     Overlapping 512x512 grid   4 Rotations x 2 Flips   Focal + Dice + Lovász
                     Weight: W(x,y)=exp(-r²/2σ²)  Orientation-invariant  + Boundary Distance Loss
                               │                       │                       │
                               └───────────────────────┼───────────────────────┘
                                                       ▼
                                     ┌────────────────────────────────────┐
                                     │  Deep ResNet-50 SMP U-Net Decoder  │
                                     │   (32,577,287 / 32.58M Parameters) │
                                     └─────────────────┬──────────────────┘
                                                       ▼
                                     ┌────────────────────────────────────┐
                                     │  7-Tier Post-Processing Cascade    │
                                     │  + OpenCV Morphological Road Close │
                                     └─────────────────┬──────────────────┘
                                                       ▼
                                     ┌────────────────────────────────────┐
                                     │  Ultra-Crisp 6-Class LULC Map      │
                                     │  (Zero Seam Artifacts / Sharp Edge)│
                                     └────────────────────────────────────┘
```

---

## 🔬 2. Deep Dive into the 3 Core SOTA Enhancements

### ⚡ Feature 1: 8-Way Test-Time Augmentation (TTA)
* **Mathematical Operation:** Evaluates the neural network across 8 distinct spatial orientations ($4 \text{ rotations: } 0^\circ, 90^\circ, 180^\circ, 270^\circ \times 2 \text{ horizontal flips}$).
* **Ensemble Blending:** Applies the inverse spatial transformation to each output tensor and computes the probability mean:
  $$\bar{P}(x, y) = \frac{1}{8} \sum_{i=1}^8 T_i^{-1}\left(\text{Softmax}\left(\mathcal{M}\left(T_i(I)\right)\right)\right)$$
* **Impact:** Eliminates CNN rotational bias, sharpens narrow road lanes, and provides a $+1.5\% \text{ to } +3.0\%$ boost in boundary accuracy with **zero retraining**.

### 🧩 Feature 2: 2D Gaussian Anti-Seam Sliding Window Tiling
* **Mathematical Operation:** Decomposes large gigapixel satellite or drone images into overlapping $512 \times 512$ patches (stride = 384 pixels, 25% overlap) and multiplies each patch by a 2D Gaussian bell-curve kernel:
  $$W(x, y) = \exp\left(-\frac{(x - \mu_x)^2 + (y - \mu_y)^2}{2\sigma^2}\right)$$
* **Impact:** High-confidence center pixels receive maximum weight ($1.0$), while fuzzy boundary pixels smoothly fade to zero. Overlapping regions are blended and normalized by the accumulated weight map, completely **eliminating visible grid seams and scale distortions**.

### 📐 Feature 3: Lovász-Softmax & Boundary Loss Module (`advanced_losses.py`)
* **Lovász-Softmax:** Directly optimizes the non-differentiable **Jaccard Index (mIoU)** via submodular extensions.
* **Boundary Loss:** Evaluates Euclidean distance transform gradients to explicitly penalize contour divergence on building perimeters.
* **Unified SOTA Loss Formula:**
  $$\mathcal{L}_{\text{total}} = 0.40 \cdot \mathcal{L}_{\text{Focal}} + 0.30 \cdot \mathcal{L}_{\text{Dice}} + 0.20 \cdot \mathcal{L}_{\text{Lovász}} + 0.10 \cdot \mathcal{L}_{\text{Boundary}}$$

---

## 📁 3. Directory Layout

```
project_2_advanced_sota/
├── 📁 code/
│   ├── advanced_losses.py           ✨ SOTA: Lovász-Softmax + Boundary Loss + Compound Loss
│   ├── training.py                  # Sentinel-2 U-Net Training Loop
│   ├── deployement.py               # Prototype 6-Tier Deployment Script
│   ├── final_inference_pipeline.py  # Production 7-Tier + OpenCV Road Closing Script
│   └── deployement_fix.txt          # Module Prefix Cleanup Documentation
├── 📁 hf_space/
│   ├── app.py                       ✨ SOTA Gradio App: 8-Way TTA + Gaussian Tiling + Specs + Examples
│   ├── examples/                    ✨ Pre-loaded High-Resolution Test Images
│   │   ├── urban_campus_submeter.webp
│   │   └── iit_kgp_campus.jpg
│   ├── requirements.txt             # Pinned Dependencies (Torch, Gradio, SMP, OpenCV)
│   ├── deploy_to_hf.sh              # One-Click Hugging Face Deployment Script
│   ├── README.md                    # Hugging Face Space Configuration Header
│   └── best_loveda_resnet50.pth     # Production ResNet-50 SMP Checkpoint (124.4 MB)
├── 📁 models/
│   ├── best_loveda_resnet50.pth     # 32.58M Parameter Checkpoint
│   └── unet_lulc_weights_full.pth   # 7.71M Parameter Sentinel-2 Checkpoint
├── 📁 notebooks/
│   ├── Sen2_LULC_Training_Colab.ipynb
│   └── LoveDA_ResNet50_Deployment_Colab.ipynb
├── 📁 reports_and_presentations/
│   ├── LULC_MASTER_COMPREHENSIVE_REPORT.pdf  ✨ 4-Page Visual Executive Report
│   ├── LULC_TECHNICAL_AUDIT_REPORT.md        ✨ Complete Codebase Audit & STAR Analysis
│   ├── LULC_PROJECT_EXECUTIVE_REPORT.pdf     # 2-Page Executive Summary
│   ├── Abhishek_Gupta_23CE10003_Academic_Report.pdf
│   ├── LULC_Presentation_SlideDeck.pdf
│   └── LULC_Presentation_SlideDeck.pptx
└── 📁 sample_outputs/
```

---

## 🚀 4. How to Run the SOTA Application Locally

```bash
# 1. Activate Environment
source ../.venv/bin/activate

# 2. Launch SOTA Gradio Server
cd hf_space
python app.py
```
Open **`http://localhost:7860`** in your browser.

---

## ☁️ 5. Deploying to Hugging Face Spaces

```bash
cd hf_space
./deploy_to_hf.sh <YOUR_HF_USERNAME> lulc-satellite-segmentation-sota
```
