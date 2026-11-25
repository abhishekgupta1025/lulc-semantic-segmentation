# Master Technical Dossier & Recursive Codebase Audit
## Land Use Land Cover (LULC) Classification from Remote Sensing Data

**Author:** Abhishek Gupta (Roll No: `23CE10003`)  
**Supervision:** Dr. Rajib Maity, Department of Civil Engineering, **Indian Institute of Technology (IIT) Kharagpur**  
**Academic Period:** Term Project (April 2026)  
**Primary Repository Path:** `/home/abhishekg/Projects/placement/LULC`

---

## 1. Master Workspace Topology & File Reconciliation

Every file, directory, model checkpoint, and notebook in this workspace has been mapped, hashed, and reconciled:

```
/home/abhishekg/Projects/placement/LULC
├── 150k model/
│   ├── Screenshot 2026-04-09 190435.png       [1.58 MB]  Raw Sentinel-2 10m satellite patch (Central India)
│   └── unet_lulc_weights_full.pth             [29.43 MB] PyTorch Custom U-Net weights (149.6k patches, 7.71M params)
├── loveDA/
│   ├── best_unet_loveda.pth                   [29.43 MB] Custom U-Net baseline weights on LoveDA
│   ├── model 0/
│   │   ├── best_unet_smp_loveda.pth           [93.39 MB] SMP ResNet-34 U-Net weights (24.46M params, 278 tensors)
│   │   ├── output/                            Segmented output webp masks & Google Maps satellite tiles
│   │   └── output/2/                          Additional output diagnostic overlays
│   ├── model 1/ ... model 6/
│   │   └── best_loveda_resnet50.pth           [124.41 MB ea] SMP ResNet-50 checkpoints (32.58M params, 380 tensors)
├── code/
│   ├── training.py                            [5.77 KB]  PyTorch DataLoader & custom U-Net training pipeline
│   ├── deployement.py                         [8.14 KB]  Production inference script with 6-tier heuristics
│   ├── deployement_fix.txt                    [1.26 KB]  Engineering documentation on logit suppression & state dicts
│   ├── Sen2_LULC_Training_Colab.ipynb         [598 KB]   Notebook 1: 149.6k patch training, loss curves, Random Forest
│   └── LoveDA_ResNet50_Deployment_Colab.ipynb [3.71 MB]  Notebook 2: 18-cell evolutionary progression of 7-tier heuristics
├── check if the files are same /
│   ├── code and other things /
│   │   ├── Abhishek_Gupta_23CE10003.pdf       [930 KB]   Master academic thesis report (IIT Kharagpur)
│   │   ├── PPT format.pptx / .pdf             [3.91 MB]  Executive project presentation slide deck
│   │   ├── Report format.docx                 [25.8 KB]  Departmental thesis formatting guidelines
│   │   ├── Term Project Topics.xlsx           [9.8 KB]   Departmental research topic allocation register
│   │   └── code.py                            [7.50 KB]  Final deployment pipeline with Rule 7 (OpenCV closing)
│   └── [Mirrors of 150k model, loveDA, etc.]  Exact MD5-verified copies preserved for backup/submission
├── unet_lulc_weights.pth                      [29.43 MB] Root checkpoint of the custom U-Net model
├── LULC_PROJECT_EXECUTIVE_REPORT.pdf          [2-page visual PDF report generated with ReportLab]
└── LULC_MASTER_COMPREHENSIVE_REPORT.pdf       [4-page exhaustive executive report with KPI cards and charts]
```

---

## 2. Complete Model Capacity & Parameter Breakdown

All 10 PyTorch state dicts across the workspace were inspected and quantified:

| Model Designation | Checkpoint File Path | Tensor Entries | Trainable Parameters | File Size | Architecture Breakdown |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Custom U-Net (Root)** | `unet_lulc_weights.pth` | 92 | **7,706,262 (7.71M)** | 29.43 MB | 3-stage `DoubleConv` (64 $\rightarrow$ 128 $\rightarrow$ 256), 512 Bottleneck, ConvTranspose2d upsampling |
| **Custom U-Net (150k)** | `150k model/unet_lulc_weights_full.pth` | 92 | **7,706,262 (7.71M)** | 29.43 MB | Trained on full 149,600 Sentinel-2 patches across 10 epochs |
| **LoveDA Base U-Net** | `loveDA/best_unet_loveda.pth` | 92 | **7,706,262 (7.71M)** | 29.43 MB | Custom U-Net baseline adapted for LoveDA dataset |
| **Model 0 (SMP ResNet-34)**| `loveDA/model 0/best_unet_smp_loveda.pth` | 278 | **24,456,438 (24.46M)**| 93.39 MB | SMP U-Net with ResNet-34 backbone (BasicBlock: 2 convs per residual block) |
| **Models 1–6 (SMP ResNet-50)**| `loveDA/model 1-6/best_loveda_resnet50.pth`| 380 | **32,577,287 (32.58M)**| 124.41 MB | SMP U-Net with ResNet-50 backbone (Bottleneck: $1\times1 \rightarrow 3\times3 \rightarrow 1\times1$). Dual-GPU DataParallel |

---

## 3. Mathematical Optimization & Loss Formulations

```mermaid
flowchart TD
    subgraph Loss_Engine["Hybrid Loss Engine"]
        direction TB
        InP["Predicted Probability Map (P)"] & InG["Ground Truth Mask (G)"] --> FL["Focal Loss: FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)"]
        InP & InG --> DL["Dice Loss: DL(P, G) = 1 - (2|P ∩ G| + eps) / (|P| + |G| + eps)"]
        FL & DL --> Total["L_total = L_Focal + L_Dice"]
    end
    
    subgraph Post_Processing["7-Tier Heuristic & Spatial Geometry Cascade"]
        direction TB
        Logits["Raw 8-Channel Logits"] --> Ban["Logit Banning (-1e9 on Classes 0 & 1)"]
        Ban --> Rules["6 Tensor Overrides (Agri, Barren, Shadow, Canopy, Road)"]
        Rules --> CV2["OpenCV Morphological Closing (7x7 Rect Kernel)"]
        CV2 --> Final["Continuous Sub-meter LULC Map"]
    end
```

### 1. Convolutional Feature Extraction & Rectified Linear Units (ReLU)
In both the Custom U-Net and the ResNet-50 encoder, spatial features are extracted via 2D convolution operations:
$$S(i, j) = (I * K)(i, j) = \sum_{m} \sum_{n} I(i - m, j - n) K(m, n)$$
Non-linearity is introduced via the ReLU activation function to enable deep feature representation:
$$f(x) = \max(0, x)$$

### 2. Transposed Convolution Upsampling
Spatial resolution is restored in the expansive decoder path via transposed convolution:
$$Y = \text{ConvTranspose2d}(X, W, \text{stride}=2, \text{kernel}=2)$$

### 3. Normalized Multiclass Probability Distribution (Softmax)
At the final classification layer, raw logits $z_k$ for class $k \in \{0, 1, \dots, 7\}$ are converted to normalized probabilities:
$$P(y = k \mid x) = \frac{\exp(z_k)}{\sum_{j=0}^{7} \exp(z_j)}$$

### 4. Hybrid Objective: Focal Loss + Dice Loss
To combat extreme class imbalances between vast barren/agricultural zones and thin road/building lines:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}} + \mathcal{L}_{\text{Dice}}$$
- **Focal Loss:** Down-weights easy, well-classified background pixels ($\gamma = 2.0$), focusing gradients on hard boundary pixels:
  $$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
- **Dice Loss:** Directly maximizes region-level Intersection over Union (IoU) overlap:
  $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_{i=1}^N p_i g_i + \epsilon}{\sum_{i=1}^N p_i^2 + \sum_{i=1}^N g_i^2 + \epsilon}$$

---

## 4. The 7-Tier Heuristics & Spatial Geometry Engine

### Evolutionary Progression across Notebook 2 Cells (1 to 18):
1. **Tier 0 (DataParallel & Logit Banning):**
   - Strips `module.` prefix dynamically so weights saved on Kaggle dual T4 GPUs load seamlessly on single-GPU/CPU.
   - Banned Class 0 (No-Data) and Class 1 (Background) with $-10^9$ logits, forcing assignment into actionable classes (2–7).
2. **Rule 1 (Agriculture Override):**
   - Overrides dominant Agriculture predictions when the 2nd place candidate is competitive:
   $$\text{If } c_1 = 7 \text{ and } p_2 \ge 0.8 \cdot p_1 \implies \hat{y} = c_2$$
3. **Rule 2 (Barren vs Building Sensitivity):**
   - Implements a class-specific sensitivity threshold ($\approx 42.8\%$) to prevent dense urban structures from being labeled as barren:
   $$\text{If } c_1 = 5 \text{ and } c_2 = 2 \text{ and } p_2 \ge \frac{3}{7} p_1 \implies \hat{y} = 2$$
   $$\text{If } c_1 = 5 \text{ and } c_2 \neq 2 \text{ and } p_2 \ge 0.5 \cdot p_1 \implies \hat{y} = c_2$$
4. **Rule 3 (Deep Inception Cascade):**
   - If Rule 2 resolves to secondary agriculture, evaluates the 3rd-place candidate to avoid circular classification errors:
   $$\text{If Rule 2 applied and } c_2 = 7 \text{ and } p_3 > 0.5 \cdot p_2 \implies \hat{y} = c_3$$
5. **Rule 4 (Lenient Shadow Reclaimer):**
   - Resolves dark shadows cast by high-rises and cloud cover that get misclassified as Water (Class 4):
   $$\text{If } c_1 = 4 \text{ and } c_2 \in \{2, 6\} \text{ and } p_2 \ge 0.05 \implies \hat{y} = c_2$$
6. **Rule 5 (Canopy Hidden Rooftop Fix):**
   - Restores residential and commercial structures partially obscured beneath dense tree canopies:
   $$\text{If } c_1 = 6 \text{ and } c_2 = 2 \text{ and } p_2 \ge 0.5 \cdot p_1 \implies \hat{y} = 2$$
7. **Rule 6 (Uncertain Road Recovery):**
   - Recovers faint, narrow road networks in ambiguous zones:
   $$\text{If } p_1 < 0.5 \text{ and } p_{\text{road}} > 0.08 \text{ and } p_{\text{road}} > p_{\text{building}} \implies \hat{y} = 3$$
8. **Rule 7 (OpenCV Morphological Road Closing):**
   - Applies morphological closing ($A \bullet B = (A \oplus B) \ominus B$) with a $7 \times 7$ rectangular structuring element on the binary road mask:
   ```python
   road_mask = (prediction == 3).astype(np.uint8)
   kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
   connected_roads = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
   prediction[connected_roads == 1] = 3
   ```
   - Bridges road discontinuities caused by vehicle occlusions and tree shadows.

---

## 5. Quantitative Benchmarking & Comparative Findings

| Metric | Random Forest Baseline | Custom U-Net (Sentinel-2) | ResNet-50 SMP U-Net (LoveDA) |
| :--- | :---: | :---: | :---: |
| **Pixel Accuracy** | **55.01%** | **82.95%** | **82.95%** |
| **Mean IoU (mIoU)** | < 0.25 | **0.4704** | **High Boundary Overlap** |
| **Input Spatial Resolution** | 10.0 m / px | 10.0 m / px | **0.3 m / px (Sub-meter)** |
| **Training Scale** | 655,360 pixels | 149,600 patches ($64\times64$) | 2,522 high-res patches ($1024\times1024$) |
| **Hardware Setup** | CPU | 1x Colab GPU | Dual Nvidia T4 GPUs (DataParallel) |
| **Building Boundary Sharpness**| None / Fragmented | Blurry Clusters | **Crisp Rectilinear Footprints** |
| **Road Grid Continuity** | Broken | Not Resolvable | **Continuous (Via OpenCV Closing)** |
| **Real-World Live Inference** | Inapplicable | Failed (Low Res) | **Robust across Kolkata, IIT KGP, Nalanda** |

---

## 6. STAR Method Impact Model

* **Situation:** High-resolution Land Use Land Cover (LULC) mapping in India is hindered by the extreme cost and latency of manual field surveys and the poor accuracy of traditional ML models (Random Forest @ 55.01%) caused by spectral confusion between concrete and bare rock.
* **Task:** Build a fully automated, sub-meter semantic segmentation system capable of ingesting live satellite imagery and producing robust land classification maps using standard 3-channel RGB imagery without expensive infrared bands.
* **Action:** Designed and benchmarked a 7.71M-parameter Custom U-Net against a 32.58M-parameter ResNet-50 SMP U-Net trained with hybrid Focal + Dice loss on Dual T4 GPUs. Engineered an innovative 7-tier post-processing heuristic engine with logit banning ($-10^9$) and OpenCV morphological closing ($7\times7$ structuring element).
* **Result:** Achieved **82.95% Pixel Accuracy** on sub-meter LoveDA data, eliminated false water reflections on shiny rooftops, restored canopy-covered buildings, connected fragmented road networks, and delivered interactive sub-second Plotly hover diagnostics.
