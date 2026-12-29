import io
import os
import urllib.request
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

# ---------- Sidebar Controls (Feature 2) ----------
with st.sidebar:
    st.header("Display & Model Controls")
    show_lungs   = st.checkbox("Show lung outlines", value=True)
    show_heart   = st.checkbox("Show heart outline", value=True)
    show_lines   = st.checkbox("Show midline & A / B / C lines", value=True)
    show_fill    = st.checkbox("Fill masks (semi-transparent)", value=False)
    fill_opacity = st.slider("Mask fill opacity", 0.10, 0.60, 0.25, 0.05, disabled=not show_fill)
    st.divider()
    threshold    = st.slider("Segmentation threshold", 0.30, 0.70, 0.50, 0.05)
    st.caption("Default is **0.50**. Lower = slightly larger masks; higher = stricter masks.")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading trained model (93.4 MB)... please wait"):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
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
    thoracic_area = sum(int(np.where(lung_mask[y])[0].max() - np.where(lung_mask[y])[0].min() + 1) for y in ly)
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

def draw_dashed_vline(img, x, color, dash=5, gap=4, thickness=1):
    h = img.shape[0]
    for y in range(0, h, dash + gap):
        cv2.line(img, (x, y), (x, min(y + dash, h - 1)), color, thickness)

def draw_overlay(img_256, heart_mask, lung_mask, metrics,
                 show_lungs=True, show_heart=True, show_lines=True,
                 show_fill=False, fill_opacity=0.25):
    rgb = cv2.cvtColor(img_256, cv2.COLOR_GRAY2RGB).astype(np.float32)

    if show_fill:
        if show_lungs:
            rgb[lung_mask] = (1 - fill_opacity) * rgb[lung_mask] + fill_opacity * np.array([0, 220, 90])
        if show_heart:
            rgb[heart_mask] = (1 - fill_opacity) * rgb[heart_mask] + fill_opacity * np.array([255, 60, 60])

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if show_lungs:
        lung_cnts, _ = cv2.findContours(lung_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, lung_cnts, -1, (0, 220, 90), 1)
    if show_heart:
        heart_cnts, _ = cv2.findContours(heart_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    lo, hi = 0.25, 0.75
    pct = max(0.0, min(100.0, (ctr - lo) / (
