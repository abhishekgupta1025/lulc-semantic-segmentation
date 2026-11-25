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

### 🧠 Model Architecture & Pipeline
* **Backbone:** ResNet-50 Feature Pyramid Encoder ($32.58\text{M}$ Parameters)
* **Decoder:** SMP U-Net with Skip-Connections
* **Post-Processing:** 7-Tier Cascaded Decision Heuristics + OpenCV Morphological Closing ($7\times7$)
* **Classes (6 Actionable Categories):**
  1. 🟥 Building (`#EF4444`)
  2. 🟨 Road (`#EAB308`)
  3. 🟦 Water Bodies (`#3B82F6`)
  4. ⬜ Barren Land (`#9CA3AF`)
  5. 🌲 Forest / Canopy (`#15803D`)
  6. 🟩 Agriculture / Pasture / Grassland (`#86EFAC`)

---

### 🚀 Key Features
* 🌍 **Live Satellite Tile Ingestion:** Coordinate-based sub-meter tile fetching via Google Maps API & ESRI World Imagery.
* 📤 **Direct Drone Upload:** Upload orthorectified aerial imagery with recommended GSD ($0.2\text{m}-0.5\text{m}$).
* ↔️ **Before / After Swipe Comparison:** Drag slider to dynamically reveal segmentation masks.
* 🔍 **Interactive Probability Inspector:** Hover cursor over any pixel to inspect real-time probabilities across all 6 classes.
