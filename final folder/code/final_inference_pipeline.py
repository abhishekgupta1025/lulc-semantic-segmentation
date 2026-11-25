#there is no API key here put the API key here first to run the code or make it more secure by putting it in .env file and importing it here
import os
import plotly.express as px
import torch.nn.functional as F
import requests
from io import BytesIO
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2  # OpenCV for spatial geometry!

# 3. Load Weights & Fix the Dual-GPU "module." Prefix
state_dict = torch.load('best_loveda_resnet50.pth', map_location=device)
clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict)
model.to(device)
model.eval()
print("✅ LoveDA Model Loaded Successfully!")

# 4. Color Map for LoveDA Classes
COLOR_MAP = np.array([
    [0, 0, 0],       # 0: Ignore / No-Data (Black) - BANNED
    [0, 0, 0],       # 1: Background (Black) - BANNED
    [255, 0, 0],     # 2: Building (Red)
    [255, 255, 0],   # 3: Road (Yellow)
    [0, 0, 255],     # 4: Water (Blue)
    [156, 156, 156], # 5: Barren (Gray)
    [0, 100, 0],     # 6: Forest (Dark Green)
    [144, 238, 144]  # 7: Agriculture (Light Green)
], dtype=np.uint8)

# 5. The Inference Function (With 6-Tier Logic + OpenCV Geometry!)
def analyze_satellite_image(image_url):
    response = requests.get(image_url)
    if response.status_code != 200:
        print(f"❌ Google Maps API Error ({response.status_code}):\n{response.text}")
        return
    try:
        img = Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as e:
        print(f"❌ Failed to read image data.\n{response.content[:100]}")
        return

    img = img.resize((1024, 1024))
    img_array = np.array(img)

    tensor_img = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
    tensor_img = tensor_img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)

        # 🚀 Ban Class 0 (No-Data) and Class 1 (Background)
        logits[:, 0, :, :] = -1e9
        logits[:, 1, :, :] = -1e9

        probs = F.softmax(logits, dim=1).squeeze(0)
        top3_probs, top3_indices = torch.topk(probs, k=3, dim=0)

        p1, p2, p3 = top3_probs[0], top3_probs[1], top3_probs[2]
        c1, c2, c3 = top3_indices[0], top3_indices[1], top3_indices[2]

        final_prediction = c1.clone()

        # 🚨 RULE 1: Agri Override
        rule1_agri_override = (c1 == 7) & (p2 >= 0.8 * p1)
        final_prediction = torch.where(rule1_agri_override, c2, final_prediction)

        # 🚨 RULE 2: Barren Override
        is_barren_first = (c1 == 5)
        building_override = is_barren_first & (c2 == 2) & (p2 >= (3 / 7) * p1)
        general_override = is_barren_first & (c2 != 2) & (p2 >= 0.5 * p1)
        rule2_barren_override = building_override | general_override

        # 🚨 RULE 3: Deep Inception Rule
        rule3_deep_override = rule2_barren_override & (c2 == 7) & (p3 > 0.5 * p2)

        # 🚨 RULE 4: The Lenient Shadow Reclaimer (Trees & Buildings!)
        # If the AI guesses Water (4), but Forest (6) or Building (2) has at least 5% absolute confidence...
        # It's a shadow! Override it with the 2nd choice.
        rule4_shadow_override = (c1 == 4) & ((c2 == 6) | (c2 == 2)) & (p2 >= 0.05)

        # 🚨 RULE 5: Hidden Rooftop Fix
        rule5_forest_building_override = (c1 == 6) & (c2 == 2) & (p2 >= 0.5 * p1)

        # 🚨 RULE 6: The Uncertain Road Recovery (8% Threshold + Safety Check!)
        road_probs = probs[3]
        building_probs = probs[2]
        rule6_road_override = (p1 < 0.5) & (road_probs > 0.08) & (building_probs < road_probs)

        # Apply Tensor Logic Rules
        final_prediction = torch.where(rule2_barren_override, c2, final_prediction)
        final_prediction = torch.where(rule3_deep_override, c3, final_prediction)
        final_prediction = torch.where(rule4_shadow_override, c2, final_prediction)
        final_prediction = torch.where(rule5_forest_building_override, c2, final_prediction)
        final_prediction = torch.where(rule6_road_override, torch.full_like(final_prediction, 3), final_prediction)

        prediction = final_prediction.cpu().numpy()

    # ---------------------------------------------------------
    # 🚨 RULE 7: OpenCV Morphological Road Connection
    # ---------------------------------------------------------
    road_mask = (prediction == 3).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    connected_roads = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
    prediction[connected_roads == 1] = 3

    # 📊 CALCULATE OVERALL PERCENTAGES
    unique_classes, pixel_counts = np.unique(prediction, return_counts=True)
    total_pixels = prediction.size

    class_labels = {
        2: "Building 🟥", 3: "Road 🟨", 4: "Water 🟦",
        5: "Barren Land ⬜", 6: "Forest 🟩", 7: "Agriculture 🪀"
    }

    print("\n📊 --- Land Cover Distribution ---")
    for cls, count in zip(unique_classes, pixel_counts):
        if cls in class_labels:
            percentage = (count / total_pixels) * 100
            print(f"{class_labels[cls]:<18}: {percentage:>5.2f}%")
    print("----------------------------------\n")

    color_mask = COLOR_MAP[prediction]

    # Plotting Static Images
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    ax1.imshow(img_array)
    ax1.set_title("Original Satellite Image")
    ax1.axis("off")
    ax2.imshow(color_mask)
    ax2.set_title("Model Output (Raw Mask)")
    ax2.axis("off")
    ax3.imshow(img_array)
    ax3.imshow(color_mask, alpha=0.5)
    ax3.set_title("Overlay Prediction")
    ax3.axis("off")
    plt.tight_layout()
    plt.show()

    # 🖱️ INTERACTIVE PLOTLY HOVER MAP
    print("🚀 Generating Interactive Hover Map...")
    plotly_probs = probs.cpu().numpy() * 100
    plotly_probs = np.transpose(plotly_probs, (1, 2, 0))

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
        title="Interactive Confidence Map (Hover over the image!)",
        width=800, height=800,
        margin=dict(l=0, r=0, b=0, t=40)
    )
    fig_inter.show()

# 6. Google Maps API Integration
def get_google_maps_url(lat, lon, zoom=18, api_key=""): #put the api key here from the google maps API
    base_url = "https://maps.googleapis.com/maps/api/staticmap"
    params = f"?center={lat},{lon}&zoom={zoom}&size=640x640&maptype=satellite&key={api_key}"
    return base_url + params

# --- TEST IT OUT WITH GOOGLE MAPS! ---
API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
LATITUDE = 22.328144
LONGITUDE = 87.332827
ZOOM = 17

gmaps_url = get_google_maps_url(LATITUDE, LONGITUDE, ZOOM, API_KEY)
print(f"🛰️ Fetching live satellite image from Google Maps...")
analyze_satellite_image(gmaps_url)