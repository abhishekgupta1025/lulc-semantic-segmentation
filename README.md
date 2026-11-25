# Land Use Land Cover (LULC) Classification from Remote Sensing Data

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, **Indian Institute of Technology (IIT) Kharagpur**  
**Academic Period:** Term Project (April 2026)  
**Primary Project Directory:** [`final folder/`](file:///home/abhishekg/Projects/placement/LULC/final%20folder)
**GitHub Repository:** [`abhishekgupta1025/lulc-semantic-segmentation`](https://github.com/abhishekgupta1025/lulc-semantic-segmentation) *(Private)*

---

## 📁 Repository Organization

```
/home/abhishekg/Projects/placement/LULC/
├── final folder/                            # 🌟 PRIMARY PRODUCTION ARCHIVE
│   ├── code/                                # PyTorch training & 7-tier inference scripts
│   │   ├── training.py                      # Custom U-Net training on Sentinel-2
│   │   ├── deployement.py                   # 6-tier inference script
│   │   ├── final_inference_pipeline.py      # Complete 7-tier + OpenCV 7x7 road morphology
│   │   ├── advanced_losses.py               # Focal + Dice + Lovász + Boundary losses
│   │   └── deployement_fix.txt              # DataParallel state_dict prefix stripping notes
│   ├── models/                              # Trained Model Weights
│   │   ├── best_loveda_resnet50.pth         # SMP ResNet-50 U-Net (32.58M params, 124.4 MB)
│   │   └── unet_lulc_weights_full.pth       # Custom U-Net (7.71M params, 29.4 MB)
│   ├── notebooks/                           # Google Colab Training Notebooks
│   │   ├── Sen2_LULC_Training_Colab.ipynb   # 149.6k patch training & loss curves
│   │   └── LoveDA_ResNet50_Deployment_Colab.ipynb # 18-cell evolutionary progression
│   ├── reports_and_presentations/           # Reports, Presentations & Thesis
│   │   ├── LULC_MASTER_COMPREHENSIVE_REPORT.pdf # 4-page executive PDF report
│   │   ├── LULC_PROJECT_EXECUTIVE_REPORT.pdf    # 2-page summary PDF report
│   │   ├── Abhishek_Gupta_23CE10003_Academic_Report.pdf # IIT KGP term paper
│   │   ├── LULC_Presentation_SlideDeck.pdf/pptx # Project presentation slides
│   │   └── LULC_TECHNICAL_AUDIT_REPORT.md       # Technical audit dossier
│   ├── hf_space/                            # Hugging Face Space Gradio Web App
│   │   ├── app.py                           # Full Gradio interactive web app
│   │   ├── requirements.txt                 # Deployment dependencies
│   │   ├── deploy_to_hf.sh                  # Automation script for HF Space
│   │   └── examples/                        # Sample satellite test tiles
│   └── sample_outputs/                      # High-res diagnostic outputs & masks
│
├── .venv/                                   # Local Python Virtual Environment
├── LULC_MASTER_COMPREHENSIVE_REPORT.pdf     # Root copy of 4-page executive report
└── LULC_PROJECT_EXECUTIVE_REPORT.pdf        # Root copy of 2-page executive report
```

---

## 🚀 Quickstart: Running Inference

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Run the 7-tier inference pipeline with OpenCV road morphology
python "final folder/code/final_inference_pipeline.py"
```

---

## 📊 Performance & Highlights
* **82.95% Pixel Accuracy** achieved with sub-meter ($0.3\text{m}$) LoveDA imagery using standard 3-channel RGB.
* **7-Tier Post-Processing:** Logit suppression ($-10^9$), shadow reclaimer against false water classifications, canopy rooftop fixes, and OpenCV $7\times7$ morphological road closing (`cv2.MORPH_CLOSE`).
* **Hugging Face Spaces Deployment:** Live coordinate queries via Google Maps API with interactive Plotly probability distributions.
