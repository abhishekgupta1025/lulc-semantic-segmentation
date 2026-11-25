# Land Use Land Cover (LULC) Classification from Remote Sensing Data
### Curated Final Project Archive

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, Indian Institute of Technology (IIT) Kharagpur  
**Academic Period:** Term Project (April 2026)  

---

## 📁 Directory Structure

```
final folder/
├── code/
│   ├── training.py                         # Custom U-Net PyTorch training script on Sentinel-2 dataset
│   ├── deployement.py                      # 6-Tier post-processing inference pipeline
│   ├── final_inference_pipeline.py         # Complete 7-Tier Heuristics + OpenCV 7x7 Road Morphological Closing
│   └── deployement_fix.txt                 # Notes on DataParallel state_dict prefix stripping & logit banning
├── models/
│   ├── best_loveda_resnet50.pth            # Primary Deployment Model: SMP ResNet-50 U-Net (32.58M params, 124.4 MB)
│   └── unet_lulc_weights_full.pth          # Sentinel-2 Regional Model: Custom U-Net (7.71M params, 29.4 MB)
├── notebooks/
│   ├── Sen2_LULC_Training_Colab.ipynb      # Notebook 1: 149.6k patch training, 10-epoch loss curves & Random Forest
│   └── LoveDA_ResNet50_Deployment_Colab.ipynb # Notebook 2: 18-cell evolutionary progression of 7-tier heuristics
├── reports_and_presentations/
│   ├── LULC_MASTER_COMPREHENSIVE_REPORT.pdf # 4-Page Visual Executive PDF (KPIs, Loss Curves, Parameter Charts)
│   ├── LULC_PROJECT_EXECUTIVE_REPORT.pdf    # 2-Page Executive Visual Summary PDF
│   ├── LULC_TECHNICAL_AUDIT_REPORT.md      # Full Recursive Technical Markdown Report & Code Audit
│   ├── Abhishek_Gupta_23CE10003_Academic_Report.pdf # IIT Kharagpur Term Project Master Academic Paper
│   ├── LULC_Presentation_SlideDeck.pdf     # Executive Project Presentation Slide Deck (PDF)
│   ├── LULC_Presentation_SlideDeck.pptx    # Editable Presentation Slides
│   ├── Report format.docx                  # Thesis formatting template
│   └── Term Project Topics.xlsx            # Departmental topic allocation register
├── sample_outputs/
│   ├── image.webp                          # Raw Google Maps Satellite Tile (Airbus / CNES / Maxar)
│   ├── image (1).webp                      # Segmented LULC Semantic Mask Overlay
│   └── Screenshot 2026-04-09 190435.png    # Regional Sentinel-2 10m satellite patch
└── README.md                               # This documentation file
```

---

## 🚀 Quickstart: Running Live Google Maps Inference

### 1. Requirements
```bash
pip install torch torchvision segmentation-models-pytorch pillow requests numpy matplotlib plotly opencv-python rasterio
```

### 2. Run Inference with 7-Tier Heuristics & OpenCV Spatial Morphology
```python
python code/final_inference_pipeline.py
```

### 3. Key Pipeline Configurations:
```python
# Select Target Coordinates
LATITUDE = 22.647540    # Kolkata Core (or 22.328144 for IIT Kharagpur)
LONGITUDE = 88.359516
ZOOM = 17

# Color Palette (Classes 2-7)
# 2: Building (Red), 3: Road (Yellow), 4: Water (Blue), 
# 5: Barren (Gray), 6: Forest (Dark Green), 7: Agriculture (Light Green)
```

---

## 🧠 Key Innovations & Engineering Highlights

1. **Resolution > Dataset Size Discovery:** Proved that a smaller dataset of sub-meter ($0.3\text{m}$) imagery (LoveDA) yields vastly superior urban and rural feature localization compared to 150,000 coarse ($10\text{m}$) Sentinel-2 images.
2. **Resource-Efficient 3-Channel RGB:** Achieved **82.95% Pixel Accuracy** using standard RGB channels, bypassing the computational overhead of infrared SWIR/NIR processing.
3. **7-Tier Post-Processing & OpenCV Spatial Geometry:**
   - Logit Banning ($-10^9$) on non-target Background/No-Data classes.
   - Lenient Shadow Reclaimer (5% threshold) to fix false water classifications on building/tree shadows.
   - Hidden Canopy Rooftop Fix to recover foliage-covered buildings.
   - Uncertain Road Recovery (8% threshold) + OpenCV $7\times7$ Morphological Closing (`cv2.MORPH_CLOSE`) to bridge disjoint road networks.
4. **Interactive Diagnostics:** Generates a 3-panel Matplotlib spatial diagnostic plot and an interactive 512×512 Plotly hover map displaying multiclass probability distributions in real time.
