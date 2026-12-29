import io
import os
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch
import segmentation_models_pytorch as smp

st.set_page_config(page_title="Cardiometric Coefficient Calculator", page_icon="🫁", layout="wide")
st.title("Automatic Calculation of Cardiometric Coefficients on Chest X-Rays")
st.warning(
    "**Disclaimer:** This tool is for **educational and research use only — NOT for medical diagnosis**. "
    "Always consult a qualified doctor or radiologist for clinical decisions."
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_unet_resnet34.pth")
MODEL_URL = "https://github.com/saravanan-saro2009/chest-xray-ctr/releases/download/v1.0/best_unet_resnet34.pth"
IMG_SIZE = 256

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=2).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, device

def pad_to_square(arr, pad_value=0):
    h, w = arr.shape[:2]
    if h == w:
        return arr
    size = max(h, w)
    top = (size - h) // 2
    left = (size - w) // 2
    return cv2.copyMakeBorder(arr, top, size - h - top, left, size - w - left,
                              cv2.BORDER_CONSTANT, value=pad_value)

def keep_largest_components(mask, k=1):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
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
            best_span, best_row, best_x1, best_x2 = span, int(y), int(xs.min()), int(xs.max())
    return best_span, best_row, best_x1, best_x2

def compute_cardiometrics(heart_mask, lung_mask):
    hx = np.where(heart_mask)[1]
    lx = np.where(lung_mask)[1]
    if len(hx) == 0 or len(lx) == 0:
        return None
    heart_width = int(hx.max() - hx.min() + 1)
    thoracic_width = int(lx.max() - lx.min() + 1)
    ctr = heart_width / thoracic_width
    _, h_row, hx1, hx2 = widest_row(heart_mask)
    _, t_row, tx1, tx2 = widest_row(lung_mask)
    ly = np.unique(np.where(lung_mask)[0])
    thoracic_area = sum(int(np.where(lung_mask[y])[0].max() - np.where(lung_mask[y])[0].min() + 1) for y in ly)
    heart_area = int(heart_mask.sum())
    area_ratio = heart_area / thoracic_area if thoracic_area > 0 else 0.0
    return {
        "heart_width": heart_width,
        "thoracic_width": thoracic_width,
        "ctr": ctr,
        "heart_area": heart_area,
        "thoracic_area": thoracic_area,
        "area_ratio": area_ratio,
        "flag": "Possible Cardiomegaly" if ctr > 0.5 else "Normal",
        "h_line": (hx1, hx2, h_row),
        "t_line": (tx1, tx2, t_row),
    }

def draw_overlay(img_256, heart_mask, lung_mask, metrics):
    rgb = cv2.cvtColor(img_256, cv2.COLOR_GRAY2RGB)
    lung_cnts, _ = cv2.findContours(lung_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heart_cnts, _ = cv2.findContours(heart_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, lung_cnts, -1, (0, 220, 90), 1)
    cv2.drawContours(rgb, heart_cnts, -1, (255, 60, 60), 1)
    tx1, tx2, ty = metrics["t_line"]
    hx1, hx2, hy = metrics["h_line"]
    cv2.line(rgb, (tx1, ty), (tx2, ty), (0, 255, 120), 2)
    cv2.line(rgb, (hx1, hy), (hx2, hy), (255, 230, 0), 2)
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_NEAREST)

if not os.path.exists(MODEL_PATH):
    import urllib.request
    with st.spinner("Downloading trained model (93.4 MB)... please wait"):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

model, device = load_model()
uploaded = st.file_uploader("Upload a PA chest X-ray image (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    orig_gray = np.array(Image.open(uploaded).convert("L"))
    img_256 = cv2.resize(pad_to_square(orig_gray, 0), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    inp = torch.from_numpy(img_256.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(inp))[0].cpu().numpy()

    heart_mask = keep_largest_components(probs[0] > 0.5, k=1)
    lung_mask = keep_largest_components(probs[1] > 0.5, k=2)
    metrics = compute_cardiometrics(heart_mask, lung_mask)

    if metrics is None:
        st.error("Could not detect heart or lungs clearly. Please try a clearer frontal chest X-ray.")
    else:
        overlay = draw_overlay(img_256, heart_mask, lung_mask, metrics)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original (padded square)")
            st.image(cv2.resize(img_256, (512, 512), interpolation=cv2.INTER_AREA), use_container_width=True)
        with col2:
            st.subheader("Predicted Outlines & Width Lines")
            st.image(overlay, use_container_width=True, caption="Green: Lungs / Thoracic Width | Red: Heart | Yellow: Heart Width")

        st.divider()
        m1, m2, m3 = st.columns(3)
        card = """
        <div style="background:#1e222a;padding:14px;border-radius:10px;border:1px solid #333;text-align:center;">
          <div style="color:#aaa;font-size:13px;">{label}</div>
          <div style="color:#fff;font-size:24px;font-weight:700;margin-top:4px;">{val}</div>
        </div>
        """
        m1.markdown(card.format(label="CTR (Heart / Thoracic Width)", val=f"{metrics['ctr']:.3f}"), unsafe_allow_html=True)
        m2.markdown(card.format(label="Heart Area / Thoracic Area", val=f"{metrics['area_ratio']:.3f}"), unsafe_allow_html=True)
        m3.markdown(card.format(label="Screen Result (CTR > 0.50)", val=metrics["flag"]), unsafe_allow_html=True)

        if metrics["ctr"] > 0.5:
            st.error(f"**Possible Cardiomegaly** — CTR is **{metrics['ctr']:.3f}** (above the 0.50 threshold).")
        else:
            st.success(f"**Normal range** — CTR is **{metrics['ctr']:.3f}** (at or below the 0.50 threshold).")

        st.caption(
            f"Measured on 256×256 padded image — Heart width: {metrics['heart_width']} px | "
            f"Thoracic width: {metrics['thoracic_width']} px | "
            f"Heart area: {metrics['heart_area']} px² | "
            f"Thoracic area: {metrics['thoracic_area']} px²"
        )

        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        st.download_button("Download Annotated Image (PNG)", buf.getvalue(),
                           file_name="cardiometric_result.png", mime="image/png")
