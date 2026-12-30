import io
import os
import urllib.request
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
import torch
import segmentation_models_pytorch as smp

st.set_page_config(
    page_title="Cardiometric Coefficient Calculator",
    page_icon="🫁",
    layout="wide",
)
st.title("Automatic Calculation of Cardiometric Coefficients on Chest X-Rays")
st.warning(
    "**Disclaimer:** This tool is for **educational and research use only — "
    "NOT for medical diagnosis**. Always consult a qualified doctor or radiologist "
    "for clinical decisions."
)

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "best_unet_resnet34.pth")
TEST_CSV_PATH = os.path.join(BASE_DIR, "test_results.csv")
MODEL_URL = (
    "https://github.com/saravanan-saro2009/chest-xray-ctr/"
    "releases/download/v1.0/best_unet_resnet34.pth"
)
SAMPLE_URLS = {
    "MCUCXR_0001_0.png": (
        "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
        "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/MCUCXR_0001_0.png"
    ),
    "MCUCXR_0140_1.png": (
        "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
        "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/MCUCXR_0140_1.png"
    ),
}
IMG_SIZE = 256

# ---------- Sidebar Controls ----------
with st.sidebar:
    st.header("Display & Model Controls")
    show_lungs = st.checkbox("Show lung outlines", value=True)
    show_heart = st.checkbox("Show heart outline", value=True)
    show_lines = st.checkbox("Show midline & A / B / C lines", value=True)
    show_fill = st.checkbox("Fill masks (semi-transparent)", value=False)
    fill_opacity = st.slider(
        "Mask fill opacity", 0.10, 0.60, 0.25, 0.05, disabled=not show_fill
    )
    show_heatmap = st.checkbox("Show confidence heatmaps", value=False)
    st.divider()
    threshold = st.slider("Segmentation threshold", 0.30, 0.70, 0.50, 0.05)
    st.caption(
        "Default is **0.50**. Lower = slightly larger masks; higher = stricter masks."
    )


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading trained model (93.4 MB)... please wait"):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=2,
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, device


@st.cache_data(show_spinner=False)
def fetch_sample_bytes(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def pad_to_square(arr, pad_value=0):
    h, w = arr.shape[:2]
    if h == w:
        return arr
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(
        arr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value
    )


def keep_largest_components(mask, k=1):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    top_k = np.argsort(areas)[::-1][:k] + 1
    return np.isin(labels, top_k)


def widest_row(mask):
    ys = np.unique(np.where(mask)[0])
    best_span, best_row, best_x1, best_x2 = -1, 0, 0, 0
    for y in ys:
        xs = np.where(mask[y])[0]
        span = int(xs.max() - xs.min() + 1)
        if span > best_span:
            best_span = span
            best_row = int(y)
            best_x1 = int(xs.min())
            best_x2 = int(xs.max())
    return best_span, best_row, best_x1, best_x2


def compute_cardiometrics(heart_mask, lung_mask):
    hx = np.where(heart_mask)[1]
    lx = np.where(lung_mask)[1]
    if len(hx) == 0 or len(lx) == 0:
        return None

    h_min, h_max = int(hx.min()), int(hx.max())
    l_min, l_max = int(lx.min()), int(lx.max())
    heart_width = h_max - h_min + 1
    thoracic_width = l_max - l_min + 1
    ctr = heart_width / thoracic_width

    mid_x = int(round((l_min + l_max) / 2.0))
    dist_a = max(0, mid_x - h_min)
    dist_b = max(0, h_max - mid_x)

    _, h_row, hx1, hx2 = widest_row(heart_mask)
    _, t_row, tx1, tx2 = widest_row(lung_mask)

    ly = np.unique(np.where(lung_mask)[0])
    thoracic_area = 0
    for y in ly:
        xs = np.where(lung_mask[y])[0]
        thoracic_area += int(xs.max() - xs.min() + 1)

    heart_area = int(heart_mask.sum())
    area_ratio = heart_area / thoracic_area if thoracic_area > 0 else 0.0

    hy_all, hx_all = np.where(heart_mask)
    a_y = int(hy_all[np.argmin(hx_all)])
    b_y = int(hy_all[np.argmax(hx_all)])

    return {
        "heart_width": heart_width,
        "thoracic_width": thoracic_width,
        "ctr": ctr,
        "dist_a": dist_a,
        "dist_b": dist_b,
        "mid_x": mid_x,
        "a_line": (h_min, mid_x, a_y),
        "b_line": (mid_x, h_max, b_y),
        "heart_area": heart_area,
        "thoracic_area": thoracic_area,
        "area_ratio": area_ratio,
        "flag": "Possible Cardiomegaly" if ctr > 0.5 else "Normal",
        "h_line": (hx1, hx2, h_row),
        "t_line": (tx1, tx2, t_row),
    }


def check_image_quality(img_256, lung_mask):
    warnings = []
    # Check exposure and contrast inside non-black padded region
    nz = img_256[img_256 > 5]
    if nz.size > 100:
        mean_val = float(nz.mean())
        std_val = float(nz.std())
        if std_val < 30.0:
            warnings.append("Low image contrast — borders may be less sharp.")
        if mean_val < 55.0:
            warnings.append("Image appears very dark — check exposure.")
        elif mean_val > 205.0:
            warnings.append("Image appears overexposed / washed out.")

    # Check if predicted lungs touch the top/bottom/left/right borders
    ly, lx = np.where(lung_mask)
    if len(lx) > 0:
        margin = 2
        if (
            lx.min() <= margin
            or lx.max() >= IMG_SIZE - 1 - margin
            or ly.min() <= margin
            or ly.max() >= IMG_SIZE - 1 - margin
        ):
            warnings.append(
                "Lung mask touches the image border — chest may be slightly cropped."
            )

        # Check strong left/right lung area asymmetry (possible rotation or effusion)
        mid_x = int(round((lx.min() + lx.max()) / 2.0))
        left_area = int(lung_mask[:, :mid_x].sum())
        right_area = int(lung_mask[:, mid_x:].sum())
        larger = max(left_area, right_area)
        smaller = min(left_area, right_area)
        if larger > 0 and (smaller / larger) < 0.60:
            warnings.append(
                "Strong left/right lung area asymmetry detected — patient may be rotated or one lung may be obscured."
            )

    return warnings


def predict_masks(file_or_bytes, model, device, thresh):
    orig_gray = np.array(Image.open(file_or_bytes).convert("L"))
    padded = pad_to_square(orig_gray, 0)
    img_256 = cv2.resize(padded, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    inp = (
        torch.from_numpy(img_256.astype(np.float32) / 255.0)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )
    with torch.no_grad():
        probs = torch.sigmoid(model(inp))[0].cpu().numpy()
    heart_mask = keep_largest_components(probs[0] > thresh, k=1)
    lung_mask = keep_largest_components(probs[1] > thresh, k=2)
    return img_256, heart_mask, lung_mask, probs


def make_heatmap_overlay(img_256, prob_map, alpha=0.50):
    base = cv2.cvtColor(img_256, cv2.COLOR_GRAY2RGB).astype(np.float32)
    prob_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * heat_rgb
    return cv2.resize(
        np.clip(blended, 0, 255).astype(np.uint8),
        (512, 512),
        interpolation=cv2.INTER_LINEAR,
    )


def draw_dashed_vline(img, x, color, dash=5, gap=4, thickness=1):
    h = img.shape[0]
    for y in range(0, h, dash + gap):
        cv2.line(img, (x, y), (x, min(y + dash, h - 1)), color, thickness)


def draw_overlay(
    img_256,
    heart_mask,
    lung_mask,
    metrics,
    show_lungs=True,
    show_heart=True,
    show_lines=True,
    show_fill=False,
    fill_opacity=0.25,
):
    rgb = cv2.cvtColor(img_256, cv2.COLOR_GRAY2RGB).astype(np.float32)

    if show_fill:
        if show_lungs:
            rgb[lung_mask] = (1 - fill_opacity) * rgb[lung_mask] + (
                fill_opacity * np.array([0, 220, 90])
            )
        if show_heart:
            rgb[heart_mask] = (1 - fill_opacity) * rgb[heart_mask] + (
                fill_opacity * np.array([255, 60, 60])
            )

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if show_lungs:
        lung_cnts, _ = cv2.findContours(
            lung_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, lung_cnts, -1, (0, 220, 90), 1)
    if show_heart:
        heart_cnts, _ = cv2.findContours(
            heart_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, heart_cnts, -1, (255, 60, 60), 1)
    if show_lines:
        draw_dashed_vline(rgb, metrics["mid_x"], (0, 220, 255), dash=5, gap=4, thickness=1)
        tx1, tx2, ty = metrics["t_line"]
        cv2.line(rgb, (tx1, ty), (tx2, ty), (0, 255, 120), 2)
        ax1, ax2, ay = metrics["a_line"]
        bx1, bx2, by = metrics["b_line"]
        cv2.line(rgb, (ax1, ay), (ax2, ay), (255, 150, 0), 2)
        cv2.line(rgb, (bx1, by), (bx2, by), (255, 230, 0), 2)

    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_NEAREST)


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_pdf_report(img_256, overlay_rgb, metrics, filename, case_id, thresh):
    W, H = 1240, 1754
    page = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(page)

    f_title = get_font(34)
    f_h2 = get_font(24)
    f_body = get_font(20)
    f_small = get_font(16)

    draw.rectangle([0, 0, W, 130], fill=(22, 32, 48))
    draw.text(
        (50, 28),
        "Cardiometric Coefficient Analysis Report",
        fill=(255, 255, 255),
        font=f_title,
    )
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    ref = case_id.strip() if case_id.strip() else "Not specified"
    draw.text(
        (50, 82),
        f"Case ID: {ref}   |   File: {filename}   |   Generated: {ts}",
        fill=(200, 210, 225),
        font=f_small,
    )

    draw.rectangle([50, 155, W - 50, 210], fill=(255, 244, 214), outline=(220, 170, 50), width=2)
    draw.text(
        (70, 172),
        "DISCLAIMER: For educational & research use only — NOT for medical diagnosis.",
        fill=(120, 75, 0),
        font=f_body,
    )

    orig_pil = Image.fromarray(
        cv2.resize(img_256, (500, 500), interpolation=cv2.INTER_AREA)
    ).convert("RGB")
    ov_pil = Image.fromarray(
        cv2.resize(overlay_rgb, (500, 500), interpolation=cv2.INTER_NEAREST)
    )
    draw.text((60, 240), "Original Chest X-Ray (Padded Square)", fill=(30, 30, 30), font=f_h2)
    draw.text((630, 240), "Predicted Outlines & Midline (A / B / C)", fill=(30, 30, 30), font=f_h2)
    page.paste(orig_pil, (60, 280))
    page.paste(ov_pil, (630, 280))
    draw.rectangle([60, 280, 560, 780], outline=(180, 180, 180), width=2)
    draw.rectangle([630, 280, 1130, 780], outline=(180, 180, 180), width=2)
    draw.text(
        (630, 790),
        "Cyan: Midline | Orange: Right (A) | Yellow: Left (B) | Green: Lungs & C",
        fill=(90, 90, 90),
        font=f_small,
    )

    is_high = metrics["ctr"] > 0.5
    banner_bg = (254, 226, 226) if is_high else (220, 252, 231)
    banner_fg = (153, 27, 27) if is_high else (22, 101, 52)
    draw.rectangle([50, 835, W - 50, 920], fill=banner_bg, outline=banner_fg, width=2)
    draw.text(
        (75, 860),
        f"Result: {metrics['flag']}   |   CTR = {metrics['ctr']:.3f}   (Threshold: 0.50)",
        fill=banner_fg,
        font=f_title,
    )

    gx1, gx2, gy1, gy2 = 60, W - 60, 955, 995
    mid_gx = (gx1 + gx2) // 2
    draw.rectangle([gx1, gy1, mid_gx, gy2], fill=(46, 204, 113))
    draw.rectangle([mid_gx, gy1, gx2, gy2], fill=(231, 76, 60))
    draw.line([(mid_gx, gy1 - 6), (mid_gx, gy2 + 6)], fill=(20, 20, 20), width=3)
    pct = max(0.0, min(1.0, (metrics["ctr"] - 0.25) / 0.50))
    mx = int(gx1 + pct * (gx2 - gx1))
    draw.rectangle([mx - 7, gy1 - 8, mx + 7, gy2 + 8], fill=(20, 20, 20), outline=(255, 255, 255), width=2)
    draw.text((gx1, gy2 + 10), "0.25", fill=(80, 80, 80), font=f_small)
    draw.text((mid_gx - 55, gy2 + 10), "0.50 (Threshold)", fill=(40, 40, 40), font=f_small)
    draw.text((gx2 - 35, gy2 + 10), "0.75", fill=(80, 80, 80), font=f_small)

    draw.text((55, 1055), "Detailed Measurements (256x256 padded image)", fill=(22, 32, 48), font=f_h2)
    rows = [
        ("Cardiothoracic Ratio (CTR)", f"{metrics['ctr']:.4f}"),
        ("Heart Area / Thoracic Area Ratio", f"{metrics['area_ratio']:.4f}"),
        ("Right Heart Extension (A)", f"{metrics['dist_a']} px"),
        ("Left Heart Extension (B)", f"{metrics['dist_b']} px"),
        ("Heart Width (A + B span)", f"{metrics['heart_width']} px"),
        ("Thoracic Width (C)", f"{metrics['thoracic_width']} px"),
        ("Heart Mask Area", f"{metrics['heart_area']} px²"),
        ("Thoracic Envelope Area", f"{metrics['thoracic_area']} px²"),
        ("Segmentation Threshold Used", f"{thresh:.2f}"),
    ]
    y = 1098
    for i, (k, v) in enumerate(rows):
        bg = (245, 247, 250) if i % 2 == 0 else (255, 255, 255)
        draw.rectangle([55, y, W - 55, y + 46], fill=bg, outline=(220, 224, 230), width=1)
        draw.text((75, y + 12), k, fill=(40, 40, 40), font=f_body)
        draw.text((880, y + 12), v, fill=(15, 23, 42), font=f_body)
        y += 46

    y += 28
    draw.text((55, y), "Model & Test-Set Benchmark (21 Unseen Montgomery X-Rays)", fill=(22, 32, 48), font=f_h2)
    y += 38
    draw.text(
        (55, y),
        "ResNet34 U-Net (Dice Loss, Best Epoch 32)  |  Heart Dice: 0.9399  |  Lungs Dice: 0.9774",
        fill=(60, 60, 60),
        font=f_small,
    )
    y += 26
    draw.text(
        (55, y),
        "CTR MAE: 0.0084  |  CTR Correlation (r): 0.9809  |  >0.50 Agreement: 21/21 (100%)  |  Area Ratio MAE: 0.0141",
        fill=(60, 60, 60),
        font=f_small,
    )

    draw.line([(50, H - 75), (W - 50, H - 75)], fill=(200, 200, 200), width=2)
    draw.text(
        (55, H - 55),
        "Academic College Project  |  Montgomery County CXR + PhysioNet Heart Masks  |  Not for clinical diagnosis",
        fill=(110, 110, 110),
        font=f_small,
    )

    buf = io.BytesIO()
    page.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()


def render_ctr_gauge(ctr):
    lo = 0.25
    hi = 0.75
    raw_pct = (ctr - lo) / (hi - lo) * 100.0
    pct = max(0.0, min(100.0, raw_pct))
    marker_color = "#ff5c5c" if ctr > 0.5 else "#2ecc71"
    st.markdown(
        f"""
    <div style="margin:16px 0 8px 0;">
      <div style="font-size:13px;color:#ccc;margin-bottom:6px;">
        CTR Gauge (0.50 clinical screening threshold)
      </div>
      <div style="position:relative;height:18px;border-radius:9px;
                  background:linear-gradient(90deg, #1f9d55 0%, #2ecc71 49.5%, #e74c3c 50.5%, #b91c1c 100%);
                  border:1px solid #444;">
        <div style="position:absolute;left:50%;top:-4px;bottom:-4px;width:2px;background:#fff;opacity:0.9;"></div>
        <div style="position:absolute;left:calc({pct:.1f}% - 7px);top:-4px;width:14px;height:26px;
                    background:{marker_color};border:2px solid #fff;border-radius:4px;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;color:#999;margin-top:4px;">
        <span>0.25</span><span>0.50 (Threshold)</span><span>0.75</span>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def metric_card(label, val, color="#fff", bg="#1e222a", border="#333", size=24):
    return f"""
    <div style="background:{bg};padding:14px;border-radius:10px;border:1px solid {border};text-align:center;">
      <div style="color:#aaa;font-size:13px;">{label}</div>
      <div style="color:{color};font-size:{size}px;font-weight:700;margin-top:4px;">{val}</div>
    </div>
    """


# ---------- Tabs ----------
tab_analyze, tab_compare, tab_batch, tab_about = st.tabs(
    ["Analyze X-Ray", "Compare Two X-Rays", "Batch Analysis", "Model & Results"]
)

model, device = load_model()

if "demo_name" not in st.session_state:
    st.session_state["demo_name"] = None

# --- Tab 1: Single X-Ray Analysis ---
with tab_analyze:
    c_up, c_id = st.columns([3, 1])
    with c_up:
        uploaded = st.file_uploader(
            "Upload a PA chest X-ray image (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
            key="single_upload",
        )
    with c_id:
        case_id = st.text_input("Case ID (optional)", placeholder="e.g. CASE-001")

    st.caption("Or try a built-in public Montgomery County X-ray with 1 click:")
    dcol1, dcol2, dcol3 = st.columns([1.2, 1.2, 2])
    with dcol1:
        if st.button("Demo 1 (MCUCXR_0001_0)", use_container_width=True):
            st.session_state["demo_name"] = "MCUCXR_0001_0.png"
    with dcol2:
        if st.button("Demo 2 (MCUCXR_0140_1)", use_container_width=True):
            st.session_state["demo_name"] = "MCUCXR_0140_1.png"
    with dcol3:
        if st.session_state["demo_name"] is not None:
            if st.button("Clear demo"):
                st.session_state["demo_name"] = None

    active_source = None
    active_name = None
    if uploaded is not None:
        active_source = uploaded
        active_name = uploaded.name
    elif st.session_state["demo_name"] is not None:
        demo_fn = st.session_state["demo_name"]
        try:
            with st.spinner(f"Loading {demo_fn} from NLM..."):
                active_source = io.BytesIO(fetch_sample_bytes(SAMPLE_URLS[demo_fn]))
            active_name = demo_fn
        except Exception as e:
            st.error(f"Could not fetch demo X-ray: {e}")

    if active_source is not None:
        img_256, heart_mask, lung_mask, probs = predict_masks(
            active_source, model, device, threshold
        )
        metrics = compute_cardiometrics(heart_mask, lung_mask)

        if metrics is None:
            st.error(
                "Could not detect heart or lungs clearly. Try adjusting the threshold "
                "in the sidebar or uploading a clearer frontal chest X-ray."
            )
        else:
            # Feature 8: Automatic Quality Check
            q_warnings = check_image_quality(img_256, lung_mask)
            if q_warnings:
                st.warning(
                    "**Image Quality Check:**\n"
                    + "\n".join(f"- {w}" for w in q_warnings)
                )
            else:
                st.info("**Image Quality Check:** Exposure, framing, and lung symmetry look good.")

            overlay = draw_overlay(
                img_256,
                heart_mask,
                lung_mask,
                metrics,
                show_lungs=show_lungs,
                show_heart=show_heart,
                show_lines=show_lines,
                show_fill=show_fill,
                fill_opacity=fill_opacity,
            )
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original (padded square)")
                st.image(
                    cv2.resize(img_256, (512, 512), interpolation=cv2.INTER_AREA),
                    use_container_width=True,
                    caption=f"Source: {active_name}",
                )
            with col2:
                st.subheader("Predicted Outlines & Midline")
                st.image(
                    overlay,
                    use_container_width=True,
                    caption="Cyan: Midline | Orange: Right (A) | Yellow: Left (B) | Green: Lungs & Thoracic (C)",
                )

            # Feature 7: Model Confidence Heatmaps
            if show_heatmap:
                st.subheader("Model Confidence Heatmaps (Red = High, Blue = Low)")
                hcol1, hcol2 = st.columns(2)
                with hcol1:
                    st.image(
                        make_heatmap_overlay(img_256, probs[0]),
                        use_container_width=True,
                        caption="Heart Probability Map (channel 0)",
                    )
                with hcol2:
                    st.image(
                        make_heatmap_overlay(img_256, probs[1]),
                        use_container_width=True,
                        caption="Lungs Probability Map (channel 1)",
                    )

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.markdown(
                metric_card("CTR (Heart / Thoracic Width)", f"{metrics['ctr']:.3f}"),
                unsafe_allow_html=True,
            )
            m2.markdown(
                metric_card("Heart Area / Thoracic Area", f"{metrics['area_ratio']:.3f}"),
                unsafe_allow_html=True,
            )
            m3.markdown(
                metric_card("Screen Result (CTR > 0.50)", metrics["flag"]),
                unsafe_allow_html=True,
            )

            render_ctr_gauge(metrics["ctr"])

            b1, b2, b3 = st.columns(3)
            b1.markdown(
                metric_card("Right Heart (A)", f"{metrics['dist_a']} px", "#ff9600", "#161920", "#2b2f38", 18),
                unsafe_allow_html=True,
            )
            b2.markdown(
                metric_card("Left Heart (B)", f"{metrics['dist_b']} px", "#ffe600", "#161920", "#2b2f38", 18),
                unsafe_allow_html=True,
            )
            b3.markdown(
                metric_card("Thoracic Width (C)", f"{metrics['thoracic_width']} px", "#00ff78", "#161920", "#2b2f38", 18),
                unsafe_allow_html=True,
            )

            if metrics["ctr"] > 0.5:
                st.error(
                    f"**Possible Cardiomegaly** — CTR is **{metrics['ctr']:.3f}** "
                    "(above the 0.50 threshold)."
                )
            else:
                st.success(
                    f"**Normal range** — CTR is **{metrics['ctr']:.3f}** "
                    "(at or below the 0.50 threshold)."
                )

            st.caption(
                f"Threshold: {threshold:.2f} | Measured on 256×256 padded image — "
                f"Heart width: {metrics['heart_width']} px | "
                f"A + B: {metrics['dist_a'] + metrics['dist_b']} px | "
                f"Thoracic width (C): {metrics['thoracic_width']} px | "
                f"Heart area: {metrics['heart_area']} px² | "
                f"Thoracic area: {metrics['thoracic_area']} px²"
            )

            d1, d2 = st.columns(2)
            with d1:
                png_buf = io.BytesIO()
                Image.fromarray(overlay).save(png_buf, format="PNG")
                st.download_button(
                    "Download Annotated Image (PNG)",
                    png_buf.getvalue(),
                    file_name="cardiometric_result.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with d2:
                pdf_bytes = build_pdf_report(
                    img_256, overlay, metrics, active_name, case_id, threshold
                )
                st.download_button(
                    "Download Report (PDF)",
                    pdf_bytes,
                    file_name="cardiometric_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

# --- Tab 2: Compare Two X-Rays (Feature 10) ---
with tab_compare:
    st.subheader("Side-by-Side Comparison (Before / Follow-Up)")
    st.write("Upload two chest X-rays to compare CTR, heart area ratio, and changes between them.")
    u1, u2 = st.columns(2)
    with u1:
        file_a = st.file_uploader(
            "X-Ray 1 (Baseline / Visit 1)",
            type=["png", "jpg", "jpeg"],
            key="cmp_1",
        )
    with u2:
        file_b = st.file_uploader(
            "X-Ray 2 (Follow-Up / Visit 2)",
            type=["png", "jpg", "jpeg"],
            key="cmp_2",
        )

    if file_a is not None and file_b is not None:
        img_a, ha, la, _ = predict_masks(file_a, model, device, threshold)
        img_b, hb, lb, _ = predict_masks(file_b, model, device, threshold)
        ma = compute_cardiometrics(ha, la)
        mb = compute_cardiometrics(hb, lb)

        if ma is None or mb is None:
            st.error("Could not detect heart or lungs in one or both X-rays.")
        else:
            ov_a = draw_overlay(
                img_a, ha, la, ma, show_lungs, show_heart, show_lines, show_fill, fill_opacity
            )
            ov_b = draw_overlay(
                img_b, hb, lb, mb, show_lungs, show_heart, show_lines, show_fill, fill_opacity
            )
            ic1, ic2 = st.columns(2)
            with ic1:
                st.image(
                    ov_a,
                    use_container_width=True,
                    caption=f"Visit 1: {file_a.name} | CTR = {ma['ctr']:.3f} ({ma['flag']})",
                )
            with ic2:
                st.image(
                    ov_b,
                    use_container_width=True,
                    caption=f"Visit 2: {file_b.name} | CTR = {mb['ctr']:.3f} ({mb['flag']})",
                )

            d_ctr = mb["ctr"] - ma["ctr"]
            d_area = mb["area_ratio"] - ma["area_ratio"]
            d_hw = mb["heart_width"] - ma["heart_width"]

            ctr_col = "#ff5c5c" if d_ctr > 0.02 else ("#2ecc71" if d_ctr < -0.02 else "#38bdf8")
            area_col = "#ff5c5c" if d_area > 0.02 else ("#2ecc71" if d_area < -0.02 else "#38bdf8")

            st.divider()
            k1, k2, k3 = st.columns(3)
            k1.markdown(
                metric_card(
                    "Change in CTR (Visit 2 - Visit 1)",
                    f"{ma['ctr']:.3f} -> {mb['ctr']:.3f} ({d_ctr:+.3f})",
                    ctr_col, "#161920", "#2b2f38", 18,
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                metric_card(
                    "Change in Area Ratio",
                    f"{ma['area_ratio']:.3f} -> {mb['area_ratio']:.3f} ({d_area:+.3f})",
                    area_col, "#161920", "#2b2f38", 18,
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                metric_card(
                    "Change in Heart Width",
                    f"{ma['heart_width']} -> {mb['heart_width']} px ({d_hw:+d})",
                    "#fff", "#161920", "#2b2f38", 18,
                ),
                unsafe_allow_html=True,
            )

# --- Tab 3: Batch Upload & CSV Export ---
with tab_batch:
    st.subheader("Batch Chest X-Ray Analysis")
    st.write("Upload multiple PA chest X-rays to measure all of them at once and export a CSV summary.")
    batch_files = st.file_uploader(
        "Upload multiple X-ray images (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if batch_files:
        progress = st.progress(0)
        rows = []
        for idx, bf in enumerate(batch_files):
            _, h_mask, l_mask, _ = predict_masks(bf, model, device, threshold)
            m = compute_cardiometrics(h_mask, l_mask)
            if m is not None:
                rows.append({
                    "File": bf.name,
                    "Right Heart A (px)": m["dist_a"],
                    "Left Heart B (px)": m["dist_b"],
                    "Heart Width (px)": m["heart_width"],
                    "Thoracic Width C (px)": m["thoracic_width"],
                    "CTR": round(m["ctr"], 4),
                    "Area Ratio": round(m["area_ratio"], 4),
                    "Result": m["flag"],
                })
            else:
                rows.append({
                    "File": bf.name,
                    "Right Heart A (px)": None,
                    "Left Heart B (px)": None,
                    "Heart Width (px)": None,
                    "Thoracic Width C (px)": None,
                    "CTR": None,
                    "Area Ratio": None,
                    "Result": "Detection failed",
                })
            progress.progress((idx + 1) / len(batch_files))

        df = pd.DataFrame(rows)
        valid_df = df.dropna(subset=["CTR"])

        s1, s2, s3, s4 = st.columns(4)
        s1.markdown(metric_card("Total Uploaded", str(len(df)), "#fff", "#161920", "#2b2f38", 20), unsafe_allow_html=True)
        s2.markdown(metric_card("Normal (<=0.50)", str((valid_df["CTR"] <= 0.5).sum()), "#2ecc71", "#161920", "#2b2f38", 20), unsafe_allow_html=True)
        s3.markdown(metric_card("Possible Cardiomegaly", str((valid_df["CTR"] > 0.5).sum()), "#ff5c5c", "#161920", "#2b2f38", 20), unsafe_allow_html=True)
        avg_ctr = f"{valid_df['CTR'].mean():.3f}" if len(valid_df) > 0 else "—"
        s4.markdown(metric_card("Average CTR", avg_ctr, "#38bdf8", "#161920", "#2b2f38", 20), unsafe_allow_html=True)

        st.write("")
        st.dataframe(df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Batch Results (CSV)",
            csv_bytes,
            file_name="batch_cardiometric_results.csv",
            mime="text/csv",
        )

# --- Tab 4: Model Performance & Interactive Test Explorer (Feature 9) ---
with tab_about:
    st.subheader("Measured Test-Set Performance (21 Unseen X-Rays)")
    r1, r2, r3 = st.columns(3)
    r1.markdown(
        metric_card("Heart Dice (Test)", "0.9399 ± 0.0299", "#ff6b6b", "#161920", "#2b2f38", 20),
        unsafe_allow_html=True,
    )
    r2.markdown(
        metric_card("Lungs Dice (Test)", "0.9774 ± 0.0078", "#00ff78", "#161920", "#2b2f38", 20),
        unsafe_allow_html=True,
    )
    r3.markdown(
        metric_card(">0.50 Agreement", "21 / 21 (100%)", "#38bdf8", "#161920", "#2b2f38", 20),
        unsafe_allow_html=True,
    )

    st.write("")
    r4, r5, r6 = st.columns(3)
    r4.markdown(
        metric_card("CTR MAE", "0.0084", "#fff", "#161920", "#2b2f38", 20),
        unsafe_allow_html=True,
    )
    r5.markdown(
        metric_card("CTR Correlation (r)", "0.9809", "#fff", "#161920", "#2b2f38", 20),
        unsafe_allow_html=True,
    )
    r6.markdown(
        metric_card("Area Ratio MAE", "0.0141", "#fff", "#161920", "#2b2f38", 20),
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Interactive Test-Set Explorer")
    test_df = None
    if os.path.exists(TEST_CSV_PATH):
        test_df = pd.read_csv(TEST_CSV_PATH)
        st.caption("Loaded `test_results.csv` automatically from the repository.")
    else:
        csv_up = st.file_uploader(
            "Upload `test_results.csv` (or add it to your GitHub repo to load automatically)",
            type=["csv"],
            key="test_csv_upload",
        )
        if csv_up is not None:
            test_df = pd.read_csv(csv_up)

    if test_df is not None and {"true_ctr", "pred_ctr"}.issubset(test_df.columns):
        st.scatter_chart(
            test_df,
            x="true_ctr",
            y="pred_ctr",
            color="pred_flag" if "pred_flag" in test_df.columns else None,
        )
        st.dataframe(test_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Project Details")
    st.markdown(
        """
- **Model:** U-Net (`segmentation-models-pytorch`) with a `resnet34` ImageNet-pretrained encoder, 1 grayscale input channel, and 2 multi-label output channels (heart and lungs).
- **Training:** Multi-label Dice loss, light augmentation (flip, small rotation/shift/scale, mild brightness/contrast), 40 epochs on a T4 GPU. Best validation checkpoint saved at **Epoch 32** (**Heart Dice `0.9410`**, **Lungs Dice `0.9781`**, **Mean Dice `0.9595`**).
- **Preprocessing:** Images and masks are padded to a square with black borders (no stretching) and resized to **256×256** so aspect ratio and CTR are preserved.
- **Formulas:**
  - **CTR** = widest heart width ÷ widest thoracic width (from lung masks). Classical midline view: **`(A + B) / C`**. Above **0.50** flags possible cardiomegaly.
  - **Heart Area / Thoracic Area** = heart mask pixels ÷ row-by-row outer left-to-right lung envelope pixels (includes the mediastinum between lungs).
- **Dataset:** **138 PA chest X-rays** from the **Montgomery County CXR Set** (U.S. National Library of Medicine) paired with **PhysioNet** heart segmentation masks (`mgmy_masks`). Fixed stratified split: **96 train / 21 validation / 21 test**.
- **Limitation:** Built strictly for **college project, educational, and research purposes — NOT for medical diagnosis.**
        """
    )
