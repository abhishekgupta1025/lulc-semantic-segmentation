# Land Use Land Cover (LULC) Semantic Segmentation

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, **Indian Institute of Technology (IIT) Kharagpur**  
**Academic Period:** Term Project (April 2026)  
**GitHub Repository:** [`abhishekgupta1025/lulc-semantic-segmentation`](https://github.com/abhishekgupta1025/lulc-semantic-segmentation)

---

## 📁 Repository Structure

```text
lulc-semantic-segmentation/
├── src/                        # Modular PyTorch training, losses & 7-tier inference
│   ├── __init__.py
│   ├── model.py                # 7.71M Custom UNet & 32.58M ResNet-50 SMP UNet + safe loader
│   ├── losses.py               # FocalLoss (gamma=2), Masked Dice, Lovasz-Softmax & BoundaryLoss
│   ├── dataset.py              # Sen2Dataset with flips, multi-scale crop & color jitter
│   ├── train.py                # CLI training script (--data-dir, --arch)
│   └── inference.py            # CLI inference & 7-tier + OpenCV 7x7 morphological closing
├── hf_space/                   # Hugging Face Spaces Gradio dashboard
│   ├── app.py                  # Live tile fetcher & interactive Gradio UI
│   ├── requirements.txt        # Pinned Space runtime dependencies (gradio<6.0.0)
│   ├── deploy_to_hf.sh         # One-click Space deployment script
│   └── examples/               # Sample sub-meter satellite tiles
├── notebooks/                  # Google Colab training & ablation notebooks
│   ├── Sen2_LULC_Training_Colab.ipynb
│   └── LoveDA_ResNet50_Deployment_Colab.ipynb
├── reports/                    # Academic thesis, executive summaries & sample outputs
│   ├── Abhishek_Gupta_23CE10003_Academic_Report.pdf
│   ├── LULC_MASTER_COMPREHENSIVE_REPORT.pdf
│   ├── LULC_PROJECT_EXECUTIVE_REPORT.pdf
│   ├── LULC_Presentation_SlideDeck.pdf
│   ├── LULC_Presentation_SlideDeck.pptx
│   ├── LULC_TECHNICAL_AUDIT_REPORT.md
│   └── sample_outputs/
├── tests/                      # Automated unit tests (UNet shapes, losses, 7-tier rules)
└── README.md
```

---

## 🧠 Two-Stage Model Progression & Engineering Highlights

| Stage | Architecture | Parameters | Dataset / Resolution | Key Role |
| :--- | :--- | :---: | :--- | :--- |
| **Stage 1 (Baseline)** | Custom 3-Stage U-Net (`src/model.py`) | **7.71M** | Sentinel-2 (`10m`, 149.6k patches) & LoveDA | Baseline encoder–decoder (`64 → 128 → 256 → 512`) trained with hybrid Focal + Masked Dice + Lovász + Boundary loss (`src/losses.py`). |
| **Stage 2 (Deployment)** | ResNet-50 SMP U-Net (`segmentation_models_pytorch`) | **32.58M** | LoveDA (`0.3m` sub-meter RGB) | Reaches **82.95% Pixel Accuracy** using standard 3-channel RGB (no SWIR/NIR required), paired with 7-tier post-processing (`src/inference.py`). |

### Latency & Deployment Profile
* **GPU Runtime (CUDA / T4):** Sub-second forward pass + post-processing for $1024\times1024$ RGB imagery in the Gradio interface ([hf_space/app.py](hf_space/app.py)).
* **CPU Cloud Fallback:** Runs natively on CPU instances when GPU queueing is unavailable (~1–2 min on shared CPU Spaces).

### 7-Tier Domain Post-Processing (`src/inference.py`)
1. **Tier 0 (Logit Banning):** Suppresses No-Data (`0`) and Background (`1`) logits with `-1e9`.
2. **Rules 1–6 (Cascaded Tensor Overrides):** Scene-aware disambiguation for metal/agricultural roofs, barren vs. building edges, water shadow reclaiming (Tree/Building shadows), hidden canopy rooftops, and low-confidence road pixels.
3. **Rule 7 (OpenCV Road Morphology):** Applies `cv2.MORPH_CLOSE` with a $7\times7$ rectangular kernel to bridge fragmented road segments.

---

## 🚀 Quickstart

### 1. Run Automated Unit Tests
```bash
pytest -v
```

### 2. Train Custom U-Net or ResNet-50 U-Net
```bash
python -m src.train \
  --data-dir /path/to/SEN-2_LULC \
  --arch custom_unet \
  --epochs 10 \
  --batch-size 32 \
  --output unet_lulc_weights_full.pth
```

### 3. Run Inference & 7-Tier Post-Processing
```bash
python -m src.inference \
  --arch resnet50_unet \
  --weights best_loveda_resnet50.pth \
  --image hf_space/examples/iit_kgp_campus.jpg \
  --output prediction_mask.png
```

### 4. Launch Local Gradio Demo
```bash
LULC_WEIGHTS_PATH=best_loveda_resnet50.pth python hf_space/app.py
```

---

## 📚 Reports & Deliverables
* Master Academic Paper: [Abhishek_Gupta_23CE10003_Academic_Report.pdf](reports/Abhishek_Gupta_23CE10003_Academic_Report.pdf)
* 4-Page Executive Report: [LULC_MASTER_COMPREHENSIVE_REPORT.pdf](reports/LULC_MASTER_COMPREHENSIVE_REPORT.pdf)
* Technical Audit Dossier: [LULC_TECHNICAL_AUDIT_REPORT.md](reports/LULC_TECHNICAL_AUDIT_REPORT.md)
