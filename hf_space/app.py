"""
================================================================================
IIT KHARAGPUR - LAND USE LAND COVER (LULC) SEMANTIC SEGMENTATION SYSTEM
--------------------------------------------------------------------------------
Author:       Abhishek Gupta (Roll No: 23CE10003)
Supervision:  Dr. Rajib Maity, Department of Civil Engineering, IIT Kharagpur
Architecture: ResNet-50 SMP U-Net with 7-Tier Post-Processing & OpenCV Closing
================================================================================
"""

from io import BytesIO
import math
import os
from pathlib import Path
import sys
import time

import gradio as gr
import numpy as np
from PIL import Image
import plotly.express as px
import requests
import torch

# Allow importing shared modules both from repo root (`hf_space/app.py`) and HF Space flat deploy
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
for candidate_path in (str(APP_DIR), str(REPO_ROOT)):
    if candidate_path not in sys.path:
        sys.path.insert(0, candidate_path)

from src.inference import COLOR_MAP, apply_seven_tier_postprocessing
from src.model import build_model, load_checkpoint

try:
    import spaces

    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(func):
        return func

# Optimize multi-threading for CPU fallback inference
torch.set_num_threads(min(4, os.cpu_count() or 1))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Initializing LULC Engine on: {device}")


def _resolve_weights_path() -> str:
    env_path = os.environ.get("LULC_WEIGHTS_PATH")
    if env_path:
        return env_path
    local_space_weights = APP_DIR / "best_loveda_resnet50.pth"
    if local_space_weights.exists():
        return str(local_space_weights)
    return str(REPO_ROOT / "best_loveda_resnet50.pth")


model = build_model(arch="resnet50_unet", num_classes=8, in_channels=3)
weights_path = _resolve_weights_path()
WEIGHTS_LOADED = False
WEIGHTS_STATUS_MSG = ""

if os.path.exists(weights_path):
    try:
        print(f"Loading weights from: {weights_path}")
        load_checkpoint(model, weights_path, device)
        WEIGHTS_LOADED = True
        WEIGHTS_STATUS_MSG = f"Loaded checkpoint `{os.path.basename(weights_path)}`"
        print("Model weights loaded successfully.")
    except Exception as exc:
        WEIGHTS_STATUS_MSG = (
            f"Checkpoint load failed ({exc}). Predictions currently reflect UNINITIALIZED weights."
        )
        print(f"Warning: {WEIGHTS_STATUS_MSG}")
else:
    WEIGHTS_STATUS_MSG = (
        f"Checkpoint not found at `{weights_path}`. Set `LULC_WEIGHTS_PATH` or place "
        "`best_loveda_resnet50.pth` alongside app.py. Predictions currently use UNINITIALIZED weights."
    )
    print(f"Warning: {WEIGHTS_STATUS_MSG}")

model = model.to(device)
model.eval()

# Pre-warm model cache when weights are loaded
if WEIGHTS_LOADED:
    try:
        with torch.no_grad():
            _ = model(torch.zeros(1, 3, 256, 256, device=device))
        print("Model pre-warmed and ready.")
    except Exception as exc:
        print(f"Warmup notice: {exc}")

# ==============================================================================
# CLASS METADATA & PRESETS
# ==============================================================================
CLASS_NAMES = {
    2: "Building 🟥",
    3: "Road 🟨",
    4: "Water Bodies 🟦",
    5: "Barren Land ⬜",
    6: "Forest 🌲 (Dark Green)",
    7: "Agriculture / Pasture / Grassland 🟩",
}

CLASS_HEX = {
    2: ("Building 🟥", "#EF4444"),
    3: ("Road 🟨", "#EAB308"),
    4: ("Water Bodies 🟦", "#3B82F6"),
    5: ("Barren Land ⬜", "#9CA3AF"),
    6: ("Forest 🌲 (Dark Green)", "#15803D"),
    7: ("Agriculture / Pasture / Grassland 🟩", "#86EFAC"),
}

PRESET_COORDS = {
    "🏛️ IIT Kharagpur Main Campus": (22.328144, 87.332827, 18),
    "🏙️ Kolkata Urban Core (Dense Built-up)": (22.647540, 88.359516, 18),
    "🌊 Mumbai Coastal & High-Rise Zone": (18.922000, 72.834700, 18),
    "🌾 Nalanda Historic / Farmland Sector": (25.135700, 85.443800, 18),
    "🏢 New Delhi Urban Sprawl": (28.613939, 77.209021, 18),
}


# ==============================================================================
# SATELLITE TILE FETCHER
# ==============================================================================
def fetch_satellite_tile(lat: float, lon: float, zoom: int = 18, api_key: str = ""):
    if api_key and len(api_key.strip()) > 10:
        url = (
            "https://maps.googleapis.com/maps/api/staticmap"
            f"?center={lat},{lon}&zoom={zoom}&size=640x640&maptype=satellite&key={api_key.strip()}"
        )
        try:
            with requests.Session() as session:
                resp = session.get(url, timeout=10)
            content_type = resp.headers.get("content-type", "").lower()
            if resp.status_code == 200 and content_type.startswith("image/"):
                return (
                    Image.open(BytesIO(resp.content)).convert("RGB"),
                    f"Google Maps API (Zoom {zoom})",
                )
            print(
                f"Google Maps API unexpected response: status={resp.status_code}, "
                f"content-type={content_type}"
            )
        except Exception as exc:
            print(f"Google Maps Error: {exc}")

    # ESRI Tile Fallback (Seamless 2x2 multi-tile stitcher)
    try:
        lat_rad = math.radians(lat)
        n = 2.0 ** zoom
        xtile = int((lon + 180.0) / 360.0 * n)
        ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)

        stitched = Image.new("RGB", (512, 512))
        coords = [
            (0, 0, xtile, ytile),
            (256, 0, xtile + 1, ytile),
            (0, 256, xtile, ytile + 1),
            (256, 256, xtile + 1, ytile + 1),
        ]
        with requests.Session() as session:
            session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; LULC-Demo/1.0)"})
            for px_offset, py_offset, x, y in coords:
                tile_url = (
                    "https://server.arcgisonline.com/ArcGIS/rest/services/"
                    f"World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
                )
                r = session.get(tile_url, timeout=8)
                content_type = r.headers.get("content-type", "").lower()
                if r.status_code == 200 and content_type.startswith("image/"):
                    tile = Image.open(BytesIO(r.content)).convert("RGB")
                    stitched.paste(tile, (px_offset, py_offset))
        return stitched, f"ESRI World Imagery (Zoom {zoom})"
    except Exception as exc:
        print(f"ESRI Fetch Error: {exc}")

    return Image.new("RGB", (512, 512), color=(70, 90, 80)), "Offline Placeholder"


def render_custom_color_bars(unique_cls, counts, total_pixels):
    sorted_items = sorted(
        [(c, cnt) for c, cnt in zip(unique_cls, counts) if c in CLASS_HEX],
        key=lambda x: x[1],
        reverse=True,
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
# INFERENCE & 7-TIER HEURISTICS ENGINE
# ==============================================================================
@gpu_decorator
def run_baseline_inference(
    input_image,
    enable_logit_banning=True,
    enable_heuristics=True,
    enable_opencv_closing=True,
    alpha_opacity=0.25,
):
    if input_image is None:
        return (
            None,
            None,
            None,
            (None, None),
            None,
            "No image provided.",
            "<div style='padding:12px; color:#9CA3AF;'>No data</div>",
            "",
        )

    start_time = time.time()
    orig_img = input_image.convert("RGB").resize((1024, 1024))
    img_np = np.array(orig_img)
    tensor_img = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
    tensor_img = tensor_img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)
        prediction_np, probs = apply_seven_tier_postprocessing(
            logits,
            enable_logit_banning=enable_logit_banning,
            enable_heuristics=enable_heuristics,
            enable_opencv_closing=enable_opencv_closing,
        )

    inference_ms = (time.time() - start_time) * 1000

    color_mask = COLOR_MAP[np.clip(prediction_np, 0, 7)]
    mask_img = Image.fromarray(color_mask)
    overlay_array = (img_np * (1.0 - alpha_opacity) + color_mask * alpha_opacity).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_array)

    unique_cls, counts = np.unique(prediction_np, return_counts=True)
    total_pixels = prediction_np.size
    custom_bars_html = render_custom_color_bars(unique_cls, counts, total_pixels)

    stats_text = "### 📊 Land Cover Classification Breakdown\n\n| Category | Coverage (%) | Pixels |\n| :--- | :---: | :---: |\n"
    for c, count in zip(unique_cls, counts):
        if c in CLASS_NAMES:
            pct = (count / total_pixels) * 100
            stats_text += f"| **{CLASS_NAMES[c]}** | `{pct:.2f}%` | {count:,} |\n"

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
        ),
    )
    fig_inter.update_layout(
        title="🔍 Move mouse cursor to inspect live pixel probabilities across all 6 classes",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F3F4F6", family="sans-serif"),
        margin=dict(l=10, r=10, b=10, t=50),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
    )

    telemetry = (
        f"⚡ **Inference Latency:** `{inference_ms:.1f} ms` &nbsp;|&nbsp; "
        f"🖥️ **Device:** `{device.type.upper()}` &nbsp;|&nbsp; "
        f"🧠 **Model:** `ResNet-50 SMP U-Net (32.58M params)` &nbsp;|&nbsp; "
        f"📐 **Input Resolution:** `1024 × 1024`"
    )
    if not WEIGHTS_LOADED:
        telemetry = f"⚠️ **WARNING — {WEIGHTS_STATUS_MSG}**\n\n" + telemetry

    return (
        orig_img,
        mask_img,
        overlay_img,
        (orig_img, overlay_img),
        fig_inter,
        stats_text,
        custom_bars_html,
        telemetry,
    )


def fetch_and_predict(
    preset_name,
    custom_lat,
    custom_lon,
    zoom_level,
    gmaps_key,
    logit_ban,
    heur_toggle,
    cv_toggle,
    alpha_val,
):
    lat = float(custom_lat)
    lon = float(custom_lon)
    zoom = int(zoom_level)
    sat_img, source_name = fetch_satellite_tile(lat, lon, zoom, gmaps_key)
    orig, mask, overlay, slider_tuple, fig_inter, stats, bars_html, telem = run_baseline_inference(
        sat_img, logit_ban, heur_toggle, cv_toggle, alpha_val
    )
    telem += f" &nbsp;|&nbsp; 🛰️ **Tile Source:** `{source_name}`"
    return orig, mask, overlay, slider_tuple, fig_inter, stats, bars_html, telem


def load_preset_coordinates(preset_name):
    return PRESET_COORDS.get(preset_name, (22.328144, 87.332827, 18))


# ==============================================================================
# GRADIO UI DASHBOARD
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

with gr.Blocks(title="LULC Semantic Segmentation", css=custom_css) as demo:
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
                    <span class="badge-pill">🧠 ResNet-50 SMP U-Net</span>
                    <span class="badge-pill">📐 7-Tier Heuristics</span>
                </div>
            </div>
        </div>
        """
    )

    if not WEIGHTS_LOADED:
        gr.HTML(
            f"""
            <div style="margin-bottom:14px; padding:12px 16px; background:rgba(239, 68, 68, 0.14); border:1px solid rgba(239, 68, 68, 0.45); border-radius:10px; color:#FCA5A5; font-size:13.5px; line-height:1.5;">
                ⚠️ <b>Checkpoint Not Loaded:</b> {WEIGHTS_STATUS_MSG}
            </div>
            """
        )

    with gr.Tabs():
        with gr.TabItem("🌍 Live Satellite Coordinate Ingestion"):
            with gr.Row():
                with gr.Column(scale=1):
                    preset_dropdown = gr.Dropdown(
                        label="🗺️ Pre-Configured Indian Landmarks",
                        choices=list(PRESET_COORDS.keys()),
                        value="🏛️ IIT Kharagpur Main Campus",
                    )
                    with gr.Row():
                        lat_input = gr.Number(label="Latitude", value=22.328144, precision=6)
                        lon_input = gr.Number(label="Longitude", value=87.332827, precision=6)
                        zoom_slider = gr.Slider(minimum=14, maximum=19, value=18, step=1, label="Zoom Level")

                    api_key_input = gr.Textbox(
                        label="Google Maps API Key (Optional - ESRI fallback is automatic)",
                        type="password",
                    )

                    with gr.Accordion("⚙️ Post-Processing & Heuristics Controls", open=False):
                        logit_ban_chk = gr.Checkbox(label="Tier 0: Logit Banning (-1e9 on Background)", value=True)
                        heuristics_chk = gr.Checkbox(label="Rules 1–6: 6-Tier Cascaded Heuristics", value=True)
                        opencv_chk = gr.Checkbox(label="Rule 7: OpenCV Road Closing (7x7)", value=True)
                        alpha_slider = gr.Slider(minimum=0.0, maximum=1.0, value=0.25, step=0.05, label="Overlay Alpha Opacity")

                    predict_btn_live = gr.Button("🚀 Fetch Satellite Tile & Run Segmentation", variant="primary")
                    gr.HTML(
                        """
                        <div style="margin-top:10px; padding:10px 14px; background:rgba(234, 179, 8, 0.1); border:1px solid rgba(234, 179, 8, 0.3); border-radius:8px; color:#FDE047; font-size:12.5px; line-height:1.4;">
                            ⏱️ <b>Hardware Note:</b> Inference is sub-second on GPU runtimes and may take <b>1–2 minutes</b> on CPU-only cloud fallbacks.
                        </div>
                        """
                    )

                with gr.Column(scale=2):
                    telemetry_live = gr.Markdown(
                        "⚡ System Ready."
                        if WEIGHTS_LOADED
                        else f"⚠️ **UNINITIALIZED WEIGHTS:** {WEIGHTS_STATUS_MSG}"
                    )

                    with gr.Tabs():
                        with gr.TabItem("🖼️ 3-Panel Split View"):
                            with gr.Row():
                                img_orig_live = gr.Image(label="1. Original Satellite Tile", type="pil")
                                img_mask_live = gr.Image(label="2. Semantic Mask", type="pil")
                                img_overlay_live = gr.Image(label="3. Alpha Blended Overlay", type="pil")

                        with gr.TabItem("↔️ Before / After Swipe Comparison"):
                            slider_live = gr.ImageSlider(
                                label="Drag Slider to Compare Original vs Segmented Mask", type="pil"
                            )

                        with gr.TabItem("🔍 Interactive Probability Inspector"):
                            plot_inspector_live = gr.Plot(label="Interactive Multi-Class Probability Inspector")

                    with gr.Row():
                        stats_markdown_live = gr.Markdown("📊 Distribution stats will appear here.")
                        custom_bars_live = gr.HTML(
                            "<div style='padding:12px; color:#9CA3AF;'>Distribution bars will appear here after segmentation.</div>"
                        )

            preset_dropdown.change(
                fn=load_preset_coordinates,
                inputs=[preset_dropdown],
                outputs=[lat_input, lon_input, zoom_slider],
            )
            predict_btn_live.click(
                fn=fetch_and_predict,
                inputs=[
                    preset_dropdown,
                    lat_input,
                    lon_input,
                    zoom_slider,
                    api_key_input,
                    logit_ban_chk,
                    heuristics_chk,
                    opencv_chk,
                    alpha_slider,
                ],
                outputs=[
                    img_orig_live,
                    img_mask_live,
                    img_overlay_live,
                    slider_live,
                    plot_inspector_live,
                    stats_markdown_live,
                    custom_bars_live,
                    telemetry_live,
                ],
            )

        with gr.TabItem("📤 Direct Drone / Satellite Image Upload"):
            gr.Markdown(
                """
                ### 📋 Recommended Image Upload Specifications & Best Practices
                To achieve optimal segmentation accuracy from the **ResNet-50 SMP U-Net** and **7-Tier Heuristic Engine**:

                | Specification | Recommended Setting | Acceptable Range | Notes |
                | :--- | :--- | :--- | :--- |
                | **Spatial Resolution (GSD)** | **0.2m – 0.5m / pixel** | 0.1m – 1.0m / pixel | Sub-meter imagery enables crisp building footprints and road boundaries. |
                | **Image Dimensions** | **1024 × 1024 pixels** | 512×512 up to 4096×4096 | Automatically resized to 1024×1024 for inference. |
                | **Camera Perspective** | **True Nadir (Top-Down 90°)** | Orthorectified 80°–90° | Ortho-rectified views prevent vertical facade distortions. |
                | **Color Mode & Formats** | **3-Channel 8-bit RGB** | `.png`, `.jpg`, `.jpeg`, `.webp`, `.tif` | Standard 3-channel RGB without SWIR/NIR bands. |
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    upload_img_input = gr.Image(
                        label="Drag and Drop Aerial / Satellite Image (.png, .jpg)", type="pil"
                    )
                    with gr.Accordion("⚙️ Post-Processing Settings", open=True):
                        up_logit_ban = gr.Checkbox(label="Tier 0: Logit Banning (-1e9)", value=True)
                        up_heuristics = gr.Checkbox(label="Rules 1–6: 6-Tier Heuristics", value=True)
                        up_opencv = gr.Checkbox(label="Rule 7: OpenCV Road Closing (7x7)", value=True)
                        up_alpha = gr.Slider(minimum=0.0, maximum=1.0, value=0.25, step=0.05, label="Overlay Alpha")
                    predict_btn_upload = gr.Button("🚀 Segment Uploaded Image", variant="primary")

                with gr.Column(scale=2):
                    telemetry_upload = gr.Markdown(
                        "⚡ Ready for image upload."
                        if WEIGHTS_LOADED
                        else f"⚠️ **UNINITIALIZED WEIGHTS:** {WEIGHTS_STATUS_MSG}"
                    )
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
                        custom_bars_up = gr.HTML(
                            "<div style='padding:12px; color:#9CA3AF;'>Distribution bars will appear here after segmentation.</div>"
                        )

            predict_btn_upload.click(
                fn=run_baseline_inference,
                inputs=[upload_img_input, up_logit_ban, up_heuristics, up_opencv, up_alpha],
                outputs=[
                    img_orig_up,
                    img_mask_up,
                    img_overlay_up,
                    slider_up,
                    plot_inspector_up,
                    stats_up,
                    custom_bars_up,
                    telemetry_upload,
                ],
            )

            example_one = str(APP_DIR / "examples" / "urban_campus_submeter.webp")
            example_two = str(APP_DIR / "examples" / "iit_kgp_campus.jpg")
            gr.Examples(
                examples=[
                    [example_one, True, True, True, 0.25],
                    [example_two, True, True, True, 0.25],
                ],
                inputs=[upload_img_input, up_logit_ban, up_heuristics, up_opencv, up_alpha],
                outputs=[
                    img_orig_up,
                    img_mask_up,
                    img_overlay_up,
                    slider_up,
                    plot_inspector_up,
                    stats_up,
                    custom_bars_up,
                    telemetry_upload,
                ],
                fn=run_baseline_inference,
                cache_examples=False,
                label="⚡ Click to Test Sample Drone & Satellite Images",
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
