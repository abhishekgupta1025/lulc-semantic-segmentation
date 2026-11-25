---
title: Land Use Land Cover (LULC) Semantic Segmentation
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Multi-Class Sub-Meter LULC Segmentation
---

# 🛰️ Land Use Land Cover (LULC) Semantic Segmentation System

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, IIT Kharagpur  

---

### 🧠 Two-Stage Model Progression & Inference Pipeline
* **Stage 1 Baseline:** Custom 3-Stage PyTorch U-Net (`7.71M` params) trained on Sentinel-2 10m patches using hybrid Focal + Dice loss.
* **Stage 2 Production:** ResNet-50 Feature Pyramid SMP U-Net (`32.58M` params) fine-tuned on sub-meter ($0.3\text{m}$) LoveDA RGB imagery (**82.95% Pixel Accuracy**).
* **Post-Processing:** 7-Tier Cascaded Decision Heuristics + OpenCV Morphological Closing ($7\times7$).
* **Latency:** Sub-second on CUDA GPUs; falls back gracefully on CPU-only Spaces.
* **Classes (6 Actionable Categories):**
  1. 🟥 Building (`#EF4444`)
  2. 🟨 Road (`#EAB308`)
  3. 🟦 Water Bodies (`#3B82F6`)
  4. ⬜ Barren Land (`#9CA3AF`)
  5. 🌲 Forest / Canopy (`#15803D`)
  6. 🟩 Agriculture / Pasture / Grassland (`#86EFAC`)
