import io
import os
import urllib.request
import cv2
import numpy as np
import pandas as pd
from PIL import Image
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

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_unet_resnet34.pth")
MODEL_URL = (
    "https://github.com/saravanan-saro2009/chest-xray-ctr/"
    "releases/download/v1.0/best_unet_resnet34.pth"
)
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


def predict_masks(file_obj, model, device, thresh):
    orig_gray = np.array(Image.open(file_obj).convert("L"))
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
    return img_256, heart_mask, lung_mask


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
tab_analyze, tab_batch, tab_about = st.tabs(
    ["Analyze X-Ray", "Batch Analysis", "Model & Results"]
)

model, device = load_model()

# --- Tab 1: Single X-Ray Analysis ---
with tab_analyze:
    uploaded = st.file_uploader(
        "Upload a PA chest X-ray image (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
        key="single_upload",
    )

    if uploaded is not None:
        img_256, heart_mask, lung_mask = predict_masks(uploaded, model, device, threshold)
        metrics = compute_cardiometrics(heart_mask, lung_mask)

        if metrics is None:
            st.error(
                "Could not detect heart or lungs clearly. Try adjusting the threshold "
                "in the sidebar or uploading a clearer frontal chest X-ray."
            )
        else:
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
                )
            with col2:
                st.subheader("Predicted Outlines & Midline")
                st.image(
                    overlay,
                    use_container_width=True,
                    caption="Cyan: Midline | Orange: Right (A) | Yellow: Left (B) | Green: Lungs & Thoracic (C)",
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

            buf = io.BytesIO()
            Image.fromarray(overlay).save(buf, format="PNG")
            st.download_button(
                "Download Annotated Image (PNG)",
                buf.getvalue(),
                file_name="cardiometric_result.png",
                mime="image/png",
            )

# --- Tab 2: Batch Upload & CSV Export (Feature 4) ---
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
            _, h_mask, l_mask = predict_masks(bf, model, device, threshold)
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

# --- Tab 3: Model Performance & About ---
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
