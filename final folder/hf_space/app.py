"""
================================================================================
🛰️ IIT KHARAGPUR - LAND USE LAND COVER (LULC) SEMANTIC SEGMENTATION SYSTEM
--------------------------------------------------------------------------------
Author:       Abhishek Gupta (Roll No: 23CE10003)
Supervision:  Dr. Rajib Maity, Department of Civil Engineering, IIT Kharagpur
Architecture: ResNet-50 SMP U-Net with 7-Tier Post-Processing Heuristics & OpenCV Road Closing
================================================================================
"""

import os
import time
import math
import requests
from io import BytesIO
from PIL import Image
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import gradio as gr
import plotly.express as px

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(func):
        return func

# Optimize multi-threading for fast inference
torch.set_num_threads(min(4, os.cpu_count() or 1))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Initializing LULC Baseline Engine on: {device}")

model = smp.Unet(
    encoder_name="resnet50",
    encoder_weights=None,
    in_channels=3,
    classes=8
)

weights_path = os.path.join(os.path.dirname(__file__), "best_loveda_resnet50.pth")
if not os.path.exists(weights_path):
    weights_path = "/home/abhishekg/Projects/placement/LULC/best_loveda_resnet50.pth"

if os.path.exists(weights_path):
    print(f"📦 Loading weights from: {weights_path}")
    state = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict, strict=True)
    print("✅ Model weights loaded successfully!")
else:
    print(f"⚠️ Warning: Checkpoint not found at {weights_path}!")

model = model.to(device)
model.eval()

# Pre-warm model cache
try:
    with torch.no_grad():
        _ = model(torch.zeros(1, 3, 256, 256, device=device))
    print("🔥 Model pre-warmed and ready!")
except Exception as e:
    print(f"Warmup notice: {e}")

# ==============================================================================
# 2. COLOR PALETTE & CLASS LABELS
# ==============================================================================
COLOR_MAP = np.array([
    [0, 0, 0],         # 0: No-Data (Black)
    [255, 255, 255],   # 1: Background (White)
    [239, 68, 68],     # 2: Building (Red)
    [234, 179, 8],     # 3: Road (Yellow)
    [59, 130, 246],    # 4: Water (Blue)
    [156, 163, 175],   # 5: Barren Land (Gray)
    [21, 128, 61],     # 6: Forest (Dark Green)
    [134, 239, 172]    # 7: Agriculture / Pasture (Light Green)
], dtype=np.uint8)

CLASS_NAMES = {
    2: "Building 🟥",
    3: "Road 🟨",
    4: "Water Bodies 🟦",
    5: "Barren Land ⬜",
    6: "Forest 🌲 (Dark Green)",
    7: "Agriculture / Pasture / Grassland 🟩"
}

CLASS_HEX = {
    2: ("Building 🟥", "#EF4444"),
    3: ("Road 🟨", "#EAB308"),
    4: ("Water Bodies 🟦", "#3B82F6"),
    5: ("Barren Land ⬜", "#9CA3AF"),
    6: ("Forest 🌲 (Dark Green)", "#15803D"),
    7: ("Agriculture / Pasture / Grassland 🟩", "#86EFAC")
}

PRESET_COORDS = {
    "🏛️ IIT Kharagpur Main Campus": (22.328144, 87.332827, 18),
    "🏙️ Kolkata Urban Core (Dense Built-up)": (22.647540, 88.359516, 18),
    "🌊 Mumbai Coastal & High-Rise Zone": (18.922000, 72.834700, 18),
    "🌾 Nalanda Historic / Farmland Sector": (25.135700, 85.443800, 18),
    "🏢 New Delhi Urban Sprawl": (28.613939, 77.209021, 18)
}

# ==============================================================================
# 3. SATELLITE TILE FETCHER
# ==============================================================================
def fetch_satellite_tile(lat, lon, zoom=18, api_key=""):
    if api_key and len(api_key.strip()) > 10:
        url = f"https://maps.googleapis.com/maps/api/staticmap?center={lat},{lon}&zoom={zoom}&size=640x640&maptype=satellite&key={api_key.strip()}"
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                return Image.open(BytesIO(resp.content)).convert("RGB"), f"Google Maps API (Zoom {zoom})"
        except Exception as e:
            print(f"Google Maps Error: {e}")

    # ESRI Tile Fallback (Seamless 2x2 multi-tile stitcher)
    try:
        lat_rad = math.radians(lat)
        n = 2.0 ** zoom
        xtile = int((lon + 180.0) / 360.0 * n)
        ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
        
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        stitched = Image.new("RGB", (512, 512))
        coords = [(0, 0, xtile, ytile), (256, 0, xtile + 1, ytile), (0, 256, xtile, ytile + 1), (256, 256, xtile + 1, ytile + 1)]
        for px, py, x, y in coords:
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
            r = session.get(url, timeout=8)
            if r.status_code == 200:
                tile = Image.open(BytesIO(r.content)).convert("RGB")
                stitched.paste(tile, (px, py))
        return stitched, f"ESRI World Imagery (Zoom {zoom})"
    except Exception as e:
        print(f"ESRI Fetch Error: {e}")

    return Image.new("RGB", (512, 512), color=(70, 90, 80)), "Offline Placeholder"

# ==============================================================================
# 4. CUSTOM HTML5 COLOR-MATCHED PROGRESS MATRIX
# ==============================================================================
def render_custom_color_bars(unique_cls, counts, total_pixels):
    sorted_items = sorted(
        [(c, cnt) for c, cnt in zip(unique_cls, counts) if c in CLASS_HEX],
        key=lambda x: x[1],
        reverse=True
    )
    
    html = """
    <div style="display:flex; flex-direction:column; gap:10px; font-family:sans-serif; padding:14px; background:#111827; border-radius:12px; border:1px solid #374151;">
        <div style="font-size:14px; font-weight:700; color:#F3F4F6; display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #374151; padding-bottom:8px;">
            <span>📊 Land Cover Distribution</span>
            <span style="font-size:11px; color:#10B981; background:#064E3B; padding:2px 8px; border-radius:6px; font-weight:600;">Exact Mask Palette</span>
        </div>
    """
    for c, cnt in sorted_items:
        name, color = CLASS_HEX[c]
        pct = (cnt / total_pixels) * 100
        html += f"""
        <div style="display:flex; flex-direction:column; gap:4px;">
            <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:600; color:#E5E7EB;">
                <span>{name}</span>
                <span style="font-family:monospace; color:{color}; font-weight:700;">{pct:.2f}% &nbsp;<span style="color:#6B7280; font-weight:400;">({cnt:,} px)</span></span>
            </div>
            <div style="width:100%; background:#1F2937; height:8px; border-radius:4px; overflow:hidden;">
                <div style="width:{max(pct, 0.5):.2f}%; height:100%; background:{color}; border-radius:4px;"></div>
            </div>
        </div>
        """
    html += "</div>"
    return html

# ==============================================================================
# 5. BASELINE INFERENCE & 7-TIER HEURISTICS ENGINE
# ==============================================================================
@gpu_decorator
def run_baseline_inference(
    input_image,
    enable_logit_banning=True,
    enable_heuristics=True,
    enable_opencv_closing=True,
    alpha_opacity=0.25
):
    if input_image is None:
        return None, None, None, (None, None), None, "No image provided.", "<div style='padding:12px; color:#9CA3AF;'>No data</div>", ""

    start_time = time.time()
    orig_img = input_image.convert("RGB").resize((1024, 1024))
    img_np = np.array(orig_img)
    tensor_img = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
    tensor_img = tensor_img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)
        if enable_logit_banning:
            logits[:, 0, :, :] = -1e9
            logits[:, 1, :, :] = -1e9

        probs = F.softmax(logits, dim=1).squeeze(0)
        top3_probs, top3_indices = torch.topk(probs, k=3, dim=0)
        p1, p2, p3 = top3_probs[0], top3_probs[1], top3_probs[2]
        c1, c2, c3 = top3_indices[0], top3_indices[1], top3_indices[2]

        final_prediction = c1.clone()

        if enable_heuristics:
            # 🌐 1. Scene Prior Estimator (Urban vs Rural Context Detection)
            mean_probs = probs.mean(dim=(1, 2))
            raw_urban_density = (mean_probs[2] + mean_probs[3]).item()
            is_urban_context = raw_urban_density > 0.12
            margin = p1 - p2  # Epistemic confidence gap

            # 🚨 RULE 1: Agriculture / Metal Tin Roof Override (only in urban context or substantial building score)
            r1_bldg = (c1 == 7) & (c2 == 2) & (p2 >= 0.40 * p1) & (p2 > 0.20) & (margin < 0.35)
            r1_gen = (c1 == 7) & (c2 != 2) & (p2 >= 0.80 * p1) & (margin < 0.20)
            final_prediction = torch.where(r1_bldg | r1_gen, c2, final_prediction)

            # 🚨 RULE 2: Adaptive Barren vs Building (Protects natural rocks in rural scenes!)
            bldg_ratio = (3 / 7) if is_urban_context else 0.75
            bldg_floor = 0.22 if is_urban_context else 0.45
            r2_bldg = (c1 == 5) & (c2 == 2) & (p2 >= bldg_ratio * p1) & (p2 > bldg_floor) & (margin < 0.30)
            r2_gen = (c1 == 5) & (c2 != 2) & (p2 >= 0.60 * p1) & (margin < 0.25)
            r2_barren_override = r2_bldg | r2_gen

            # 🚨 RULE 3: Deep Inception Rule (Barren -> Agriculture -> 3rd Choice)
            rule3_deep_override = r2_barren_override & (c2 == 7) & (p3 > 0.5 * p2) & (margin < 0.25)

            # 🚨 RULE 4: Calibrated Shadow & Glare Reclaimer
            # Specular building glare: only override Water -> Building if building confidence >= 0.20 and urban
            r4_bldg = (c1 == 4) & (c2 == 2) & (p2 >= 0.20) & is_urban_context
            # Forest Shadow: override Water -> Forest if p_forest >= 0.10 and p_water < 0.85
            r4_forest = (c1 == 4) & (c2 == 6) & (p2 >= 0.10) & (p1 < 0.85)

            # 🚨 RULE 5: Hidden Canopy Rooftop Fix (Forest vs Building)
            rule5_forest_building_override = (c1 == 6) & (c2 == 2) & (p2 >= 0.50 * p1) & (p2 > 0.25) & (margin < 0.30)

            # 🚨 RULE 6: Uncertain Road Recovery (p1 < 0.5 & Road prob > 0.08 & building < road)
            road_probs = probs[3]
            building_probs = probs[2]
            rule6_road_override = (p1 < 0.50) & (road_probs > 0.08) & (building_probs < road_probs)

            # Apply cascading priority rules
            final_prediction = torch.where(r2_barren_override, c2, final_prediction)
            final_prediction = torch.where(rule3_deep_override, c3, final_prediction)
            final_prediction = torch.where(r4_bldg, torch.full_like(final_prediction, 2), final_prediction)
            final_prediction = torch.where(r4_forest, torch.full_like(final_prediction, 6), final_prediction)
            final_prediction = torch.where(rule5_forest_building_override, c2, final_prediction)
            final_prediction = torch.where(rule6_road_override, torch.full_like(final_prediction, 3), final_prediction)

        prediction_np = final_prediction.cpu().numpy()

    if enable_opencv_closing and enable_heuristics:
        road_mask = (prediction_np == 3).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        connected_roads = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
        prediction_np[connected_roads == 1] = 3

    inference_ms = (time.time() - start_time) * 1000

    color_mask = COLOR_MAP[np.clip(prediction_np, 0, 7)]
    mask_img = Image.fromarray(color_mask)
    overlay_array = (img_np * (1.0 - alpha_opacity) + color_mask * alpha_opacity).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_array)

    # Calculate Statistics
    unique_cls, counts = np.unique(prediction_np, return_counts=True)
    total_pixels = prediction_np.size
    custom_bars_html = render_custom_color_bars(unique_cls, counts, total_pixels)

    stats_text = "### 📊 Land Cover Classification Breakdown\n\n| Category | Coverage (%) | Pixels |\n| :--- | :---: | :---: |\n"
    for c, count in zip(unique_cls, counts):
        if c in CLASS_NAMES:
            pct = (count / total_pixels) * 100
            stats_text += f"| **{CLASS_NAMES[c]}** | `{pct:.2f}%` | {count:,} |\n"

    # Interactive Plotly Hover Heatmap
    plotly_probs = probs.cpu().numpy() * 100
    plotly_probs = np.transpose(plotly_probs, (1, 2, 0))
    inter_img = img_np[::2, ::2]
    inter_probs = plotly_probs[::2, ::2]

    fig_inter = px.imshow(inter_img)
    fig_inter.update_traces(
        customdata=inter_probs,
        hovertemplate=(
            "<b>Building 🟥:</b> %{customdata[2]:.1f}%<br>"
            "<b>Road 🟨:</b> %{customdata[3]:.1f}%<br>"
            "<b>Water 🟦:</b> %{customdata[4]:.1f}%<br>"
            "<b>Barren Land ⬜:</b> %{customdata[5]:.1f}%<br>"
            "<b>Forest 🌲:</b> %{customdata[6]:.1f}%<br>"
            "<b>Agriculture / Pasture 🟩:</b> %{customdata[7]:.1f}%<br>"
            "<extra></extra>"
        )
    )
    fig_inter.update_layout(
        title="🔍 Move mouse cursor to inspect live pixel probabilities across all 6 classes",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F3F4F6", family="sans-serif"),
        margin=dict(l=10, r=10, b=10, t=50),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False)
    )

    telemetry = (
        f"⚡ **Inference Latency:** `{inference_ms:.1f} ms` &nbsp;|&nbsp; "
        f"🖥️ **Device:** `{device.type.upper()}` &nbsp;|&nbsp; "
        f"🧠 **Model:** `Baseline ResNet-50 SMP (32.58M params)` &nbsp;|&nbsp; "
        f"📐 **Input Resolution:** `1024 × 1024`"
    )

    slider_tuple = (orig_img, overlay_img)

    return orig_img, mask_img, overlay_img, slider_tuple, fig_inter, stats_text, custom_bars_html, telemetry

def fetch_and_predict(preset_name, custom_lat, custom_lon, zoom_level, gmaps_key, logit_ban, heur_toggle, cv_toggle, alpha_val):
    lat = float(custom_lat)
    lon = float(custom_lon)
    zoom = int(zoom_level)
    sat_img, source_name = fetch_satellite_tile(lat, lon, zoom, gmaps_key)
    orig, mask, overlay, slider_tuple, fig_inter, stats, bars_html, telem = run_baseline_inference(sat_img, logit_ban, heur_toggle, cv_toggle, alpha_val)
    telem += f" &nbsp;|&nbsp; 🛰️ **Tile Source:** `{source_name}`"
    return orig, mask, overlay, slider_tuple, fig_inter, stats, bars_html, telem

def load_preset_coordinates(preset_name):
    return PRESET_COORDS.get(preset_name, (22.328144, 87.332827, 17))

# ==============================================================================
# 6. GRADIO UI DASHBOARD
# ==============================================================================
custom_css = """
#hero-header {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #334155;
    margin-bottom: 16px;
}
.badge-pill {
    display: inline-block;
    background: rgba(59, 130, 246, 0.15);
    color: #60A5FA;
    border: 1px solid rgba(59, 130, 246, 0.3);
    padding: 4px 10px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 600;
    margin-right: 6px;
}
"""

with gr.Blocks(title="LULC Baseline System", css=custom_css) as demo:
    gr.HTML(
        """
        <div id="hero-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <h1 style="margin:0; font-size:24px; font-weight:800; color:#F8FAFC;">
                        🛰️ Land Use Land Cover (LULC) Semantic Segmentation
                    </h1>
                    <div style="margin-top:6px; color:#94A3B8; font-size:14px;">
                        <b>Author:</b> Abhishek Gupta (Roll: <code style="color:#38BDF8;">23CE10003</code>) &nbsp;|&nbsp; 
                        <b>Supervision:</b> Dr. Rajib Maity, Dept of Civil Engineering, IIT Kharagpur
                    </div>
                </div>
                <div>
                    <span class="badge-pill">🏛️ IIT Kharagpur</span>
                    <span class="badge-pill">🧠 ResNet-50 SMP</span>
                    <span class="badge-pill">📐 7-Tier Heuristics</span>
                </div>
            </div>
        </div>
        """
    )

    with gr.Tabs():
        # ----------------------------------------------------------------------
        # TAB 1: LIVE SATELLITE INGESTION
        # ----------------------------------------------------------------------
        with gr.TabItem("🌍 Live Satellite Coordinate Ingestion"):
            with gr.Row():
                with gr.Column(scale=1):
                    preset_dropdown = gr.Dropdown(
                        label="🗺️ Pre-Configured Indian Landmarks",
                        choices=list(PRESET_COORDS.keys()),
                        value="🏛️ IIT Kharagpur Main Campus"
                    )
                    with gr.Row():
                        lat_input = gr.Number(label="Latitude", value=22.328144, precision=6)
                        lon_input = gr.Number(label="Longitude", value=87.332827, precision=6)
                        zoom_slider = gr.Slider(minimum=14, maximum=19, value=18, step=1, label="Zoom Level")
                    
                    api_key_input = gr.Textbox(label="Google Maps API Key (Optional - ESRI fallback is automatic)", type="password")
                    
                    with gr.Accordion("⚙️ Post-Processing & Heuristics Controls", open=False):
                        logit_ban_chk = gr.Checkbox(label="Tier 0: Logit Banning (-1e9 on Background)", value=True)
                        heuristics_chk = gr.Checkbox(label="Rules 1–6: 6-Tier Cascaded Heuristics", value=True)
                        opencv_chk = gr.Checkbox(label="Rule 7: OpenCV Road Closing (7x7)", value=True)
                        alpha_slider = gr.Slider(minimum=0.0, maximum=1.0, value=0.25, step=0.05, label="Overlay Alpha Opacity")

                    predict_btn_live = gr.Button("🚀 Fetch Satellite Tile & Run Segmentation", variant="primary")
                    gr.HTML(
                        """
                        <div style="margin-top:10px; padding:10px 14px; background:rgba(234, 179, 8, 0.1); border:1px solid rgba(234, 179, 8, 0.3); border-radius:8px; color:#FDE047; font-size:12.5px; line-height:1.4;">
                            ⏱️ <b>Processing Notice:</b> Running satellite tile ingestion & neural segmentation on cloud servers may take <b>1 – 2 minutes</b> depending on server queueing. Please wait while the model processes.
                        </div>
                        """
                    )

                with gr.Column(scale=2):
                    telemetry_live = gr.Markdown("⚡ System Ready.")
                    
                    with gr.Tabs():
                        with gr.TabItem("🖼️ 3-Panel Split View"):
                            with gr.Row():
                                img_orig_live = gr.Image(label="1. Original Satellite Tile", type="pil")
                                img_mask_live = gr.Image(label="2. Semantic Mask", type="pil")
                                img_overlay_live = gr.Image(label="3. Alpha Blended Overlay", type="pil")

                        with gr.TabItem("↔️ Before / After Swipe Comparison"):
                            slider_live = gr.ImageSlider(label="Drag Slider to Compare Original vs Segmented Mask", type="pil")

                        with gr.TabItem("🔍 Interactive Probability Inspector"):
                            plot_inspector_live = gr.Plot(label="Interactive Multi-Class Probability Inspector")

                    with gr.Row():
                        stats_markdown_live = gr.Markdown("📊 Distribution stats will appear here.")
                        custom_bars_live = gr.HTML("<div style='padding:12px; color:#9CA3AF;'>Distribution bars will appear here after segmentation.</div>")

            preset_dropdown.change(fn=load_preset_coordinates, inputs=[preset_dropdown], outputs=[lat_input, lon_input, zoom_slider])
            predict_btn_live.click(
                fn=fetch_and_predict,
                inputs=[preset_dropdown, lat_input, lon_input, zoom_slider, api_key_input, logit_ban_chk, heuristics_chk, opencv_chk, alpha_slider],
                outputs=[img_orig_live, img_mask_live, img_overlay_live, slider_live, plot_inspector_live, stats_markdown_live, custom_bars_live, telemetry_live]
            )

        # ----------------------------------------------------------------------
        # TAB 2: DIRECT DRONE UPLOAD
        # ----------------------------------------------------------------------
        with gr.TabItem("📤 Direct Drone / Satellite Image Upload"):
            gr.Markdown(
                """
                ### 📋 Recommended Image Upload Specifications & Best Practices
                To achieve optimal segmentation accuracy from the **ResNet-50 SMP U-Net** and the **7-Tier Heuristic Engine**:

                | Specification | Recommended Setting | Acceptable Range | Notes / Why It Matters |
                | :--- | :--- | :--- | :--- |
                | **🛰️ Spatial Resolution (GSD)** | **0.2m – 0.5m / pixel** | 0.1m – 1.0m / pixel | Sub-meter imagery enables crisp building footprints and distinct road boundaries. |
                | **📐 Image Dimensions** | **1024 × 1024 pixels** | 512×512 up to 4096×4096 | Automatically pre-processed and normalized to $1024\\times1024$ for inference. |
                | **📷 Camera Perspective** | **True Nadir (Top-Down 90°)** | Orthorectified $80°–90°$ | Ortho-rectified aerial views prevent vertical building facade distortions. |
                | **🎨 Color Mode & Formats** | **3-Channel 8-bit RGB** | `.png`, `.jpg`, `.jpeg`, `.webp`, `.tif` | Standard 3-channel RGB (bypasses computationally expensive SWIR/NIR bands). |
                | **☀️ Illumination & Weather** | **Daytime Overhead Sun** | Clear sky (<10% cloud cover) | Overhead sunlight minimizes long building shadows that could trigger shadow overrides. |
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    upload_img_input = gr.Image(label="Drag and Drop Aerial / Satellite Image (.png, .jpg)", type="pil")
                    with gr.Accordion("⚙️ Post-Processing Settings", open=True):
                        up_logit_ban = gr.Checkbox(label="Tier 0: Logit Banning (-1e9)", value=True)
                        up_heuristics = gr.Checkbox(label="Rules 1–6: 6-Tier Heuristics", value=True)
                        up_opencv = gr.Checkbox(label="Rule 7: OpenCV Road Closing (7x7)", value=True)
                        up_alpha = gr.Slider(minimum=0.0, maximum=1.0, value=0.25, step=0.05, label="Overlay Alpha")
                    predict_btn_upload = gr.Button("🚀 Segment Uploaded Image", variant="primary")
                    gr.HTML(
                        """
                        <div style="margin-top:10px; padding:10px 14px; background:rgba(234, 179, 8, 0.1); border:1px solid rgba(234, 179, 8, 0.3); border-radius:8px; color:#FDE047; font-size:12.5px; line-height:1.4;">
                            ⏱️ <b>Processing Notice:</b> Segmentation on cloud servers may take <b>1 – 2 minutes</b>. Please wait while the model processes.
                        </div>
                        """
                    )

                with gr.Column(scale=2):
                    telemetry_upload = gr.Markdown("⚡ Ready for image upload.")
                    with gr.Tabs():
                        with gr.TabItem("🖼️ 3-Panel Split View"):
                            with gr.Row():
                                img_orig_up = gr.Image(label="1. Original Image", type="pil")
                                img_mask_up = gr.Image(label="2. Semantic Mask", type="pil")
                                img_overlay_up = gr.Image(label="3. Alpha Overlay", type="pil")
                        with gr.TabItem("↔️ Before / After Swipe Comparison"):
                            slider_up = gr.ImageSlider(label="Drag Slider to Compare", type="pil")
                        with gr.TabItem("🔍 Interactive Probability Inspector"):
                            plot_inspector_up = gr.Plot(label="Interactive Multi-Class Probability Inspector")

                    with gr.Row():
                        stats_up = gr.Markdown("📊 Distribution stats will appear here.")
                        custom_bars_up = gr.HTML("<div style='padding:12px; color:#9CA3AF;'>Distribution bars will appear here after segmentation.</div>")

            predict_btn_upload.click(
                fn=run_baseline_inference,
                inputs=[upload_img_input, up_logit_ban, up_heuristics, up_opencv, up_alpha],
                outputs=[img_orig_up, img_mask_up, img_overlay_up, slider_up, plot_inspector_up, stats_up, custom_bars_up, telemetry_upload]
            )

            # Interactive Example Gallery
            gr.Examples(
                examples=[
                    ["examples/urban_campus_submeter.webp", True, True, True, 0.25],
                    ["examples/iit_kgp_campus.jpg", True, True, True, 0.25]
                ],
                inputs=[upload_img_input, up_logit_ban, up_heuristics, up_opencv, up_alpha],
                outputs=[img_orig_up, img_mask_up, img_overlay_up, slider_up, plot_inspector_up, stats_up, custom_bars_up, telemetry_upload],
                fn=run_baseline_inference,
                cache_examples=False,
                label="⚡ Click to Test Sample Drone & Satellite Images"
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
