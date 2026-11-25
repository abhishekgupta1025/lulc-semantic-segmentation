# ==============================================================================
# COMPLETE LULC DEPLOYMENT PIPELINE (LoveDA ResNet50 + 6-Tier Cascaded Heuristics)
# ==============================================================================

# 1. Install & Imports
# !pip install segmentation_models_pytorch plotly -q

import os
from io import BytesIO
from PIL import Image
import requests
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# Setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. MODEL INITIALIZATION & WEIGHT LOADING
# ==========================================
# LoveDA pretrained architecture
model = smp.Unet(
    encoder_name="resnet50",
    encoder_weights=None,
    in_channels=3,
    classes=8
)

# Fix: Clean dual-GPU DataParallel 'module.' prefixes from weights
weights_path = 'best_loveda_resnet50.pth'
state_dict = torch.load(weights_path, map_location=device)
clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict)
model.to(device)
model.eval()
print("✅ LoveDA ResNet-50 Model Loaded Successfully!")

# ==========================================
# 3. COLOR PALETTE DEFINITION
# ==========================================
COLOR_MAP = np.array([
    [0, 0, 0],         # 0: Ignore / No-Data (Banned)
    [0, 0, 0],         # 1: Background (Banned)
    [255, 0, 0],       # 2: Building (Red)
    [255, 255, 0],     # 3: Road (Yellow)
    [0, 0, 255],       # 4: Water (Blue)
    [156, 156, 156],   # 5: Barren (Gray)
    [0, 100, 0],       # 6: Forest (Dark Green)
    [144, 238, 144]    # 7: Agriculture (Light Green)
], dtype=np.uint8)

CLASS_LABELS = {
    2: "Building 🟥",
    3: "Road 🟨",
    4: "Water 🟦",
    5: "Barren Land ⬜",
    6: "Forest 🟩",
    7: "Agriculture 🪀"
}

# ==========================================
# 4. INFERENCE ENGINE WITH POST-PROCESSING
# ==========================================
def analyze_satellite_image(image_url):
    # Fetch image from static map URL
    response = requests.get(image_url)
    if response.status_code != 200:
        print(f"❌ Google Maps API Error ({response.status_code}):\n{response.text}")
        return

    try:
        img = Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as e:
        print(f"❌ Failed to read image data:\n{response.content[:100]}")
        return

    # Resize and normalize for inference
    img = img.resize((1024, 1024))
    img_array = np.array(img)
    tensor_img = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
    tensor_img = tensor_img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)

        # 🚀 Fix 1: Suppress Non-Target Classes (Class 0: No-Data, Class 1: Background)
        logits[:, 0, :, :] = -1e9
        logits[:, 1, :, :] = -1e9

        # Softmax probabilities [0, 1]
        probs = F.softmax(logits, dim=1).squeeze(0)

        # Extract top-3 predictions per pixel
        top3_probs, top3_indices = torch.topk(probs, k=3, dim=0)
        p1, p2, p3 = top3_probs[0], top3_probs[1], top3_probs[2]
        c1, c2, c3 = top3_indices[0], top3_indices[1], top3_indices[2]

        final_prediction = c1.clone()

        # 🚨 RULE 1: Agriculture (7) Override
        # If Agriculture won but 2nd place is >= 80% as confident -> switch to 2nd
        rule1_agri_override = (c1 == 7) & (p2 >= 0.8 * p1)
        final_prediction = torch.where(rule1_agri_override, c2, final_prediction)

        # 🚨 RULE 2: Barren Land (5) Class-Specific Overrides
        is_barren_first = (c1 == 5)
        building_override = is_barren_first & (c2 == 2) & (p2 >= (3 / 7) * p1)
        general_override = is_barren_first & (c2 != 2) & (p2 >= 0.5 * p1)
        rule2_barren_override = building_override | general_override

        # 🚨 RULE 3: Deep Inception Rule (Barren -> Agriculture -> 3rd Choice)
        rule3_deep_override = rule2_barren_override & (c2 == 7) & (p3 > 0.5 * p2)

        # 🚨 RULE 4: Shadow Reclaimer (Water vs Forest Absolute Threshold)
        # Catches dark shadows misclassified as water with high model confidence
        rule4_shadow_override = (c1 == 4) & (c2 == 6) & (p2 >= 0.02)

        # 🚨 RULE 5: Rooftop Reflection Fix (Water vs Building Absolute Threshold)
        rule5_water_building_override = (c1 == 4) & (c2 == 2) & (p2 >= 0.02)

        # 🚨 RULE 6: Hidden Canopy Rooftop Fix (Forest vs Building)
        # Identifies built structures partially covered by tree canopies
        rule6_forest_building_override = (c1 == 6) & (c2 == 2) & (p2 >= 0.5 * p1)

        # Apply cascading priority rules
        final_prediction = torch.where(rule2_barren_override, c2, final_prediction)
        final_prediction = torch.where(rule3_deep_override, c3, final_prediction)
        final_prediction = torch.where(rule4_shadow_override, c2, final_prediction)
        final_prediction = torch.where(rule5_water_building_override, c2, final_prediction)
        final_prediction = torch.where(rule6_forest_building_override, c2, final_prediction)

        prediction = final_prediction.cpu().numpy()

    # Calculate land cover distribution statistics
    unique_classes, pixel_counts = np.unique(prediction, return_counts=True)
    total_pixels = prediction.size

    print("\n📊 --- Land Cover Distribution ---")
    for cls, count in zip(unique_classes, pixel_counts):
        if cls in CLASS_LABELS:
            percentage = (count / total_pixels) * 100
            print(f"{CLASS_LABELS[cls]:<18}: {percentage:>5.2f}%")
    print("----------------------------------\n")

    # Map output integers to RGB color space
    color_mask = COLOR_MAP[prediction]

    # Display static visual comparisons
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    ax1.imshow(img_array)
    ax1.set_title("Original Satellite Image")
    ax1.axis("off")

    ax2.imshow(color_mask)
    ax2.set_title("Model Output (Raw Mask)")
    ax2.axis("off")

    ax3.imshow(img_array)
    ax3.imshow(color_mask, alpha=0.5)
    ax3.set_title("Overlay Prediction (50% Alpha)")
    ax3.axis("off")
    plt.tight_layout()
    plt.show()

    # Generate interactive Plotly confidence map
    print("🚀 Generating Interactive Hover Map...")
    plotly_probs = probs.cpu().numpy() * 100
    plotly_probs = np.transpose(plotly_probs, (1, 2, 0))

    # Downsample to 512x512 for responsive interactive rendering
    inter_img = img_array[::2, ::2]
    inter_probs = plotly_probs[::2, ::2]

    fig_inter = px.imshow(inter_img)
    fig_inter.update_traces(
        customdata=inter_probs,
        hovertemplate=(
            "<b>Building 🟥:</b> %{customdata[2]:.1f}%<br>"
            "<b>Road 🟨:</b> %{customdata[3]:.1f}%<br>"
            "<b>Water 🟦:</b> %{customdata[4]:.1f}%<br>"
            "<b>Barren Land ⬜:</b> %{customdata[5]:.1f}%<br>"
            "<b>Forest 🟩:</b> %{customdata[6]:.1f}%<br>"
            "<b>Agriculture 🪀:</b> %{customdata[7]:.1f}%<br>"
            "<extra></extra>"
        )
    )
    fig_inter.update_layout(
        title="Interactive Confidence Map (Hover over pixels)",
        width=800,
        height=800,
        margin=dict(l=0, r=0, b=0, t=40)
    )
    fig_inter.show()

# ==========================================
# 5. GOOGLE MAPS API FETCHER & EXECUTION
# ==========================================
def get_google_maps_url(lat, lon, zoom=18, api_key=""):
    base_url = "https://maps.googleapis.com/maps/api/staticmap"
    params = f"?center={lat},{lon}&zoom={zoom}&size=640x640&maptype=satellite&key={api_key}"
    return base_url + params

# Execute live inference
API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
LATITUDE = 22.647540
LONGITUDE = 88.359516
ZOOM = 17

gmaps_url = get_google_maps_url(LATITUDE, LONGITUDE, ZOOM, API_KEY)
print("🛰️ Fetching live satellite image from Google Maps...")
analyze_satellite_image(gmaps_url)