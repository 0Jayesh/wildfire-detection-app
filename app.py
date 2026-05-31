"""
Wildfire Detection Demo — Jayesh Kumeriya, MT24AAI032
VNIT Nagpur MTech AAI Dissertation · May 2026

SETUP:
  pip install -r requirements.txt
  python wildfire_demo.py

WEIGHTS NEEDED:
  TAB 1 (Mixed/Generalisation) → model3_ep_17.keras
  TAB 2 (Robust/Degradation)   → Model2_Epoch_36_ValAcc_1.0000.keras
  (place both files in same folder as this script)

MODEL FACTS:
  Tab 1 model — Original MHCNNFD, binary (fire/nofire), 224×224 input,
                 sigmoid output. Trained on mixed dataset (UAVs-FFDB +
                 DeepFire + WILDFIRE-I), clean images only.

  Tab 2 model — Enhanced MHCNNFD (with BN), 4-class softmax, 256×256
                 input. Trained on UAVs-FFDB only, with 5 degradation
                 variants (clean, light noise, heavy noise, blur, fog).
"""

import gradio as gr
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Dropout,
                                     GlobalAveragePooling2D, Dense,
                                     BatchNormalization)
import cv2
from PIL import Image
import os

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

MIXED_WEIGHTS  = "model3_ep_17.keras"
ROBUST_WEIGHTS = "Model2_Epoch_36_ValAcc_1.0000.keras"

# ─────────────────────────────────────────────
# MODEL ARCHITECTURES
# ─────────────────────────────────────────────

def build_mixed_model():
    """
    Original MHCNNFD — binary output, 224×224.
    Matches Model1_MixedDataset notebook exactly.
    """
    inputs = Input(shape=(224, 224, 3))
    x = Conv2D(32,  (3,3), padding='valid', activation='relu')(inputs)
    x = MaxPooling2D(2, 2)(x)
    x = Conv2D(48,  (3,3), padding='valid', activation='relu')(x)
    x = MaxPooling2D(2, 2)(x)
    x = Conv2D(56,  (3,3), padding='valid', activation='relu')(x)
    x = MaxPooling2D(2, 2)(x)
    x = Conv2D(64,  (3,3), padding='valid', activation='relu')(x)
    x = Dropout(0.1)(x)
    x = Conv2D(32,  (3,3), padding='valid', activation='relu')(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(64, activation='selu')(x)
    x = Dense(56, activation='selu')(x)
    x = Dense(32, activation='selu')(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='MHCNNFD_Mixed_Binary')


def build_robust_model():
    """
    Enhanced MHCNNFD with BatchNorm — 4-class softmax, 256×256.
    Matches ROBUST_MHCNNFD_MODEL2 notebook exactly.
    """
    inputs = Input(shape=(256, 256, 3))
    x = Conv2D(64,  (3,3), padding='valid', activation='relu')(inputs)
    x = BatchNormalization()(x); x = MaxPooling2D(2, 2)(x)
    x = Conv2D(128, (3,3), padding='valid', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling2D(2, 2)(x)
    x = Conv2D(256, (3,3), padding='valid', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling2D(2, 2)(x)
    x = Conv2D(128, (3,3), padding='valid', activation='relu')(x)
    x = BatchNormalization()(x)
    x = Conv2D(64,  (3,3), padding='valid', activation='relu')(x)
    x = BatchNormalization()(x); x = Dropout(0.3)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='selu')(x)
    x = Dense(128, activation='selu')(x)
    outputs = Dense(4, activation='softmax')(x)
    return Model(inputs, outputs, name='MHCNNFD_Enhanced_Robust')


# ─────────────────────────────────────────────
# CLASS LABELS
# ─────────────────────────────────────────────

# Tab 1 — binary
BINARY_LABELS = ["No Fire", "Fire"]   # sigmoid < 0.5 → No Fire, >= 0.5 → Fire

# Tab 2 — 4-class (flow_from_directory alphabetical on _aug_img folders)
ROBUST_LABELS = [
    "Evening Fire",
    "Evening Forest",
    "Pre-Evening Fire",
    "Pre-Evening Forest",
]
ROBUST_FIRE_IDX = {0, 2}   # indices that map to FIRE

# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────

mixed_model  = None
robust_model = None
mixed_error  = ""
robust_error = ""


def try_load(path, build_fn, label):
    if not os.path.exists(path):
        return None, f"{label}: file not found → {path}"
    try:
        m = build_fn()
        m.load_weights(path)
        print(f"✅ {label} loaded via load_weights")
        return m, ""
    except Exception:
        pass
    try:
        m = tf.keras.models.load_model(path)
        print(f"✅ {label} loaded via load_model")
        return m, ""
    except Exception as e:
        return None, f"{label} failed: {e}"


mixed_model,  mixed_error  = try_load(MIXED_WEIGHTS,  build_mixed_model,  "Mixed model (Tab 1)")
robust_model, robust_error = try_load(ROBUST_WEIGHTS, build_robust_model, "Robust model (Tab 2)")

# ─────────────────────────────────────────────
# DEGRADATION FUNCTIONS  (Tab 2 only)
# Parameters from dissertation Table 3.4
# ─────────────────────────────────────────────

DEGRADATION_OPTIONS = [
    "Clean",
    "Light Gaussian Noise  (σ=10)",
    "Heavy Gaussian Noise  (σ=25)",
    "Motion Blur  (9×9 kernel)",
    "Fog / Smoke Overlay  (α=0.7)",
]


def apply_degradation(img_f32, mode):
    """img_f32: float32 [0,1], shape (256,256,3). Returns degraded float32 [0,1]."""
    out = img_f32.copy()
    if mode == "Clean":
        return out
    elif mode == "Light Gaussian Noise  (σ=10)":
        sigma = 10.0 / 255.0
        return np.clip(out + np.random.normal(0, sigma, out.shape).astype(np.float32), 0, 1)
    elif mode == "Heavy Gaussian Noise  (σ=25)":
        sigma = 25.0 / 255.0
        return np.clip(out + np.random.normal(0, sigma, out.shape).astype(np.float32), 0, 1)
    elif mode == "Motion Blur  (9×9 kernel)":
        u8 = (out * 255).astype(np.uint8)
        k  = cv2.getGaussianKernel(9, 0)
        k  = (k @ k.T).astype(np.float32)
        return cv2.filter2D(u8, -1, k).astype(np.float32) / 255.0
    elif mode == "Fog / Smoke Overlay  (α=0.7)":
        fog = 180.0 / 255.0
        return np.clip(0.3 * out + 0.7 * np.full_like(out, fog), 0, 1)
    return out


# ─────────────────────────────────────────────
# INFERENCE — TAB 1  (mixed binary model)
# ─────────────────────────────────────────────

def infer_mixed(image):
    if image is None:
        return _html_waiting("Upload an image to begin."), None

    if mixed_model is None:
        return _html_error(f"Mixed model not loaded. Place '{MIXED_WEIGHTS}' in the same folder as this script.<br><small>{mixed_error}</small>"), None

    # Preprocess: 224×224, [0,1]
    img = np.array(
        image.convert("RGB").resize((224, 224), Image.BILINEAR)
    ).astype(np.float32) / 255.0

    # sigmoid output: 0=fire, 1=nofire  (matches training convention)
    score       = float(mixed_model(np.expand_dims(img, 0), training=False).numpy()[0, 0])
    prob_fire   = 1.0 - score
    prob_nofire = score
    is_fire     = score < 0.5
    conf        = prob_fire if is_fire else prob_nofire

    bars = [
        ("Fire",    prob_fire,   True),
        ("No fire", prob_nofire, False),
    ]
    return _html_result(is_fire, conf, bars), image


# ─────────────────────────────────────────────
# INFERENCE — TAB 2  (robust 4-class model)
# ─────────────────────────────────────────────

def infer_robust(image, degradation):
    if image is None:
        return _html_waiting("Upload a UAV image to begin."), None

    if robust_model is None:
        return _html_error(f"Robust model not loaded. Place '{ROBUST_WEIGHTS}' in the same folder as this script.<br><small>{robust_error}</small>"), None

    # Preprocess: 256×256, [0,1]
    img = np.array(
        image.convert("RGB").resize((256, 256), Image.BILINEAR)
    ).astype(np.float32) / 255.0

    deg_img = apply_degradation(img, degradation)
    deg_pil = Image.fromarray((deg_img * 255).astype(np.uint8))

    probs   = robust_model(np.expand_dims(deg_img, 0), training=False).numpy()[0]
    idx     = int(np.argmax(probs))
    conf    = float(probs[idx])
    is_fire = idx in ROBUST_FIRE_IDX

    bars = [(ROBUST_LABELS[i], float(probs[i]), i in ROBUST_FIRE_IDX) for i in range(4)]
    return _html_result(is_fire, conf, bars, subtitle=ROBUST_LABELS[idx]), deg_pil


# ─────────────────────────────────────────────
# HTML RESULT HELPERS
# ─────────────────────────────────────────────

def _bar(label, prob, is_fire_class):
    pct      = prob * 100
    fill_pct = prob * 100
    color    = "#ef4444" if is_fire_class else "#22c55e"
    return f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;font-size:13px;">
      <span style="width:130px;color:#6b7280;flex-shrink:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{label}</span>
      <div style="flex:1;height:6px;background:#f3f4f6;border-radius:3px;overflow:hidden;">
        <div style="height:100%;width:{fill_pct:.1f}%;background:{color};border-radius:3px;"></div>
      </div>
      <span style="width:42px;text-align:right;font-weight:500;color:#111827;">{pct:.1f}%</span>
    </div>"""


def _html_result(is_fire, conf, bars, subtitle=None):
    badge_bg    = "#fef2f2" if is_fire else "#f0fdf4"
    badge_bdr   = "#fca5a5" if is_fire else "#86efac"
    badge_color = "#dc2626" if is_fire else "#16a34a"
    badge_text  = "Fire detected" if is_fire else "No fire"
    sub_html    = f'<span style="font-size:12px;color:#6b7280;margin-left:6px;">→ {subtitle}</span>' if subtitle else ""
    bars_html   = "".join(_bar(lbl, p, fire) for lbl, p, fire in bars)
    return f"""
<div style="font-family:'Inter',system-ui,sans-serif;padding:4px 0;">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
    <span style="background:{badge_bg};border:0.5px solid {badge_bdr};border-radius:6px;
                 padding:5px 12px;font-size:13px;font-weight:500;color:{badge_color};">{badge_text}</span>
    {sub_html}
    <span style="margin-left:auto;font-size:13px;color:#6b7280;">Confidence: <strong style="color:#111827;">{conf*100:.1f}%</strong></span>
  </div>
  {bars_html}
</div>"""


def _html_waiting(msg):
    return f'<div style="font-family:\'Inter\',system-ui,sans-serif;color:#9ca3af;font-size:13px;padding:8px 0;">{msg}</div>'


def _html_error(msg):
    return f'<div style="font-family:\'Inter\',system-ui,sans-serif;color:#dc2626;font-size:13px;padding:8px 0;">⚠️  {msg}</div>'


# ─────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────

css = """
* { font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important; }

/* ── Dark header bar ── */
#wf-header {
    background: #1a1a1a !important;
    border-radius: 12px 12px 0 0 !important;
    padding: 18px 28px !important;
    margin-bottom: 0 !important;
    display: flex !important;
    align-items: center !important;
    gap: 14px !important;
}
#wf-header p { margin: 0 !important; }
#wf-header .title-block { flex: 1; }
#wf-header .wf-title {
    font-size: 1.15rem !important;
    font-weight: 500 !important;
    color: #ffffff !important;
    letter-spacing: -0.01em !important;
    line-height: 1.3 !important;
}
#wf-header .wf-sub {
    font-size: 0.75rem !important;
    color: #9ca3af !important;
    margin-top: 2px !important;
}
#wf-status {
    background: rgba(34,197,94,0.12) !important;
    border: 0.5px solid rgba(34,197,94,0.4) !important;
    border-radius: 20px !important;
    padding: 4px 12px !important;
    font-size: 0.75rem !important;
    color: #4ade80 !important;
    white-space: nowrap !important;
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
}

/* ── Tabs ── */
.tab-container {
    display: flex !important;
    width: 100% !important;
    background: #f9fafb !important;
    margin: 0 !important;
    padding: 0 !important;
    border-bottom: 1px solid #e5e7eb !important;
}
.tab-container > button {
    flex: 1 !important;
    text-align: center !important;
    justify-content: center !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    padding: 14px 0 !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
    color: #6b7280 !important;
    border-radius: 0 !important;
    transition: color 0.15s;
}
.tab-container > button[aria-selected="true"] {
    background: #ffffff !important;
    color: #ef4444 !important;
    border-bottom: 2px solid #ef4444 !important;
}
.tab-container > button:hover:not([aria-selected="true"]) {
    color: #374151 !important;
    background: #f3f4f6 !important;
}

/* ── Finding banner ── */
.finding-banner {
    background: #fafafa !important;
    border-left: 3px solid #ef4444 !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 10px 14px !important;
    margin-bottom: 20px !important;
}
.finding-banner .finding-label {
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    color: #ef4444 !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
    margin-bottom: 3px !important;
}
.finding-banner p { margin: 0 !important; font-size: 0.875rem !important; color: #111827 !important; }

/* ── Stat cards row ── */
#wf-stats { display: flex !important; gap: 10px !important; margin-bottom: 18px !important; }
.wf-stat {
    flex: 1 !important;
    background: #f9fafb !important;
    border: 0.5px solid #e5e7eb !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    text-align: center !important;
}
.wf-stat .sv { font-size: 1.25rem !important; font-weight: 500 !important; color: #111827 !important; }
.wf-stat .sv.green { color: #16a34a !important; }
.wf-stat .sv.red   { color: #ef4444 !important; }
.wf-stat .sl { font-size: 0.72rem !important; color: #6b7280 !important; margin-top: 2px !important; }

/* ── Dataset chips ── */
#wf-chips { display: flex !important; flex-wrap: wrap !important; gap: 6px !important; align-items: center !important; margin-bottom: 18px !important; }
.wf-chip {
    background: #f3f4f6 !important;
    border: 0.5px solid #e5e7eb !important;
    border-radius: 20px !important;
    padding: 3px 10px !important;
    font-size: 0.72rem !important;
    color: #6b7280 !important;
}

/* ── Run button ── */
button.primary {
    background: #ef4444 !important;
    border: none !important;
    border-radius: 8px !important;
    color: white !important;
    font-weight: 500 !important;
}
button.primary:hover { background: #dc2626 !important; }

/* ── Hide Gradio's built-in "Image" toolbar label ── */
.svelte-1l6wqyv, .image-frame .label-wrap,
.image-container .upload-text,
span.svelte-1oiin9d,
.block > .label-wrap { display: none !important; }
[data-testid="image"] .wrap { padding-top: 0 !important; }
[data-testid="image"] > .wrap > .label-wrap,
[data-testid="image"] .float { display: none !important; }

/* ── Tighten gap: capsule sits just above image ── */
.block { margin-top: 4px !important; }
.prose + .block { margin-top: 2px !important; }



/* ── Tab2: stretch preview image to fill column height ── */
#tab2-top-row {
    align-items: stretch !important;
}
#tab2-right-col {
    display: flex !important;
    flex-direction: column !important;
}
#tab2-preview {
    flex: 1 !important;
    min-height: 0 !important;
}
#tab2-preview > .wrap,
#tab2-preview .image-container,
#tab2-preview .image-frame,
#tab2-preview img {
    height: 100% !important;
    object-fit: contain !important;
}

/* ── Footer ── */
#wf-footer p {
    font-size: 0.75rem !important;
    color: #9ca3af !important;
    text-align: center !important;
    padding: 12px 0 !important;
}
"""

_model_status = "Models ready" if (mixed_model and robust_model) else (
    "Tab 1 ready" if mixed_model else ("Tab 2 ready" if robust_model else "No models loaded")
)

with gr.Blocks(title="Wildfire Detection System", theme=gr.themes.Soft(), css=css) as demo:

    # ── Header bar ──────────────────────────────────────────────────────────
    gr.HTML(f"""
<div style="background:#1a1a1a;border-radius:12px 12px 0 0;padding:18px 28px;
            display:flex;align-items:center;gap:14px;margin-bottom:0;">
  <div style="width:36px;height:36px;background:linear-gradient(150deg,#f97316,#ef4444);
              border-radius:8px;display:flex;align-items:center;justify-content:center;
              font-size:20px;flex-shrink:0;">🔥</div>
  <div style="flex:1;">
    <div style="font-size:1.1rem;font-weight:500;color:#fff;letter-spacing:-0.01em;">Wildfire Detection System</div>
    <div style="font-size:0.72rem;color:#9ca3af;margin-top:2px;">UAV imagery · Multi-dataset generalisation</div>
  </div>
  <div style="background:rgba(34,197,94,0.12);border:0.5px solid rgba(34,197,94,0.4);
              border-radius:20px;padding:4px 14px;font-size:0.72rem;color:#4ade80;
              display:flex;align-items:center;gap:6px;">
    <span style="width:6px;height:6px;background:#4ade80;border-radius:50%;display:inline-block;"></span>
    {_model_status}
  </div>
</div>
""")

    with gr.Tabs(elem_id="main-tabs"):

        # ── TAB 1 ──────────────────────────────────────────────────────────
        with gr.TabItem("Cross-dataset generalisation"):

            gr.HTML("""
<div style="margin:20px 0 16px;">
  <div style="background:#fafafa;border-left:3px solid #ef4444;border-radius:0 8px 8px 0;padding:10px 14px;margin-bottom:18px;">
    <div style="font-size:0.68rem;font-weight:600;color:#ef4444;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:3px;">Finding</div>
    <div style="font-size:0.875rem;color:#111827;">A single model generalises across diverse fire datasets</div>
  </div>
  <div style="display:flex;gap:10px;margin-bottom:16px;">
    <div style="flex:1;background:#f9fafb;border:0.5px solid #e5e7eb;border-radius:8px;padding:10px 14px;text-align:center;">
      <div style="font-size:1.2rem;font-weight:500;color:#111827;">20,027</div>
      <div style="font-size:0.72rem;color:#6b7280;margin-top:2px;">Training images</div>
    </div>
    <div style="flex:1;background:#f9fafb;border:0.5px solid #e5e7eb;border-radius:8px;padding:10px 14px;text-align:center;">
      <div style="font-size:1.2rem;font-weight:500;color:#16a34a;">99.15%</div>
      <div style="font-size:0.72rem;color:#6b7280;margin-top:2px;">Test accuracy</div>
    </div>
    <div style="flex:1;background:#f9fafb;border:0.5px solid #e5e7eb;border-radius:8px;padding:10px 14px;text-align:center;">
      <div style="font-size:1.2rem;font-weight:500;color:#ef4444;">99.22%</div>
      <div style="font-size:0.72rem;color:#6b7280;margin-top:2px;">Fire recall</div>
    </div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:4px;">
    <span style="font-size:0.72rem;color:#6b7280;">Trained on:</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">UAVs-FFDB</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">WILDFIRE-I</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">DeepFire</span>
  </div>
</div>
""")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML('<div style="display:inline-flex;align-items:center;gap:6px;background:#fff3f3;border:0.5px solid #fca5a5;border-radius:20px;padding:4px 12px;margin-bottom:0px;"><span style="width:7px;height:7px;background:#ef4444;border-radius:50%;display:inline-block;"></span><span style="font-size:0.75rem;font-weight:500;color:#dc2626;">Upload image</span></div>')
                    tab1_input = gr.Image(type="pil", label="")
                    tab1_btn   = gr.Button("▶  Run generalisation check", variant="primary", size="lg")
                with gr.Column(scale=1):
                    gr.HTML('<div style="display:inline-flex;align-items:center;gap:6px;background:#f3f4f6;border:0.5px solid #d1d5db;border-radius:20px;padding:4px 12px;margin-bottom:0px;"><span style="width:7px;height:7px;background:#9ca3af;border-radius:50%;display:inline-block;"></span><span style="font-size:0.75rem;font-weight:500;color:#374151;">Uploaded image</span></div>')
                    tab1_preview = gr.Image(label="", interactive=False)
                    tab1_result  = gr.HTML(value=_html_waiting("Upload an image to begin."))

            tab1_btn.click(fn=infer_mixed, inputs=[tab1_input], outputs=[tab1_result, tab1_preview])

        # ── TAB 2 ──────────────────────────────────────────────────────────
        with gr.TabItem("Robustness under degradation"):

            gr.HTML("""
<div style="margin:20px 0 16px;">
  <div style="background:#fafafa;border-left:3px solid #ef4444;border-radius:0 8px 8px 0;padding:10px 14px;margin-bottom:18px;">
    <div style="font-size:0.68rem;font-weight:600;color:#ef4444;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:3px;">Finding</div>
    <div style="font-size:0.875rem;color:#111827;">Degradation-inclusive training recovers catastrophic accuracy failure</div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:4px;">
    <span style="font-size:0.72rem;color:#6b7280;">Dataset:</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">UAVs-FFDB only</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">5 degradation variants</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">4-class softmax</span>
    <span style="background:#f3f4f6;border:0.5px solid #e5e7eb;border-radius:20px;padding:3px 10px;font-size:0.72rem;color:#6b7280;">256×256</span>
  </div>
</div>
""")

            with gr.Row(elem_id="tab2-top-row"):
                with gr.Column(scale=1):
                    gr.HTML('<div style="display:inline-flex;align-items:center;gap:6px;background:#fff3f3;border:0.5px solid #fca5a5;border-radius:20px;padding:4px 12px;margin-bottom:0px;"><span style="width:7px;height:7px;background:#ef4444;border-radius:50%;display:inline-block;"></span><span style="font-size:0.75rem;font-weight:500;color:#dc2626;">Upload UAV image</span></div>')
                    tab2_input = gr.Image(type="pil", label="")
                with gr.Column(scale=1, elem_id="tab2-right-col"):
                    gr.HTML('<div style="display:inline-flex;align-items:center;gap:6px;background:#f3f4f6;border:0.5px solid #d1d5db;border-radius:20px;padding:4px 12px;margin-bottom:0px;"><span style="width:7px;height:7px;background:#9ca3af;border-radius:50%;display:inline-block;"></span><span style="font-size:0.75rem;font-weight:500;color:#374151;">What the model sees (after degradation)</span></div>')
                    tab2_preview = gr.Image(label="", interactive=False, elem_id="tab2-preview")

            with gr.Row():
                with gr.Column(scale=1):
                    tab2_deg = gr.Dropdown(choices=DEGRADATION_OPTIONS, value="Clean", label="")
                    tab2_btn = gr.Button("▶  Run robustness check", variant="primary", size="lg")
                with gr.Column(scale=1):
                    tab2_result = gr.HTML(value=_html_waiting("Upload a UAV image to begin."))

            tab2_btn.click(fn=infer_robust, inputs=[tab2_input, tab2_deg], outputs=[tab2_result, tab2_preview])


# ─────────────────────────────────────────────
# LAUNCH
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Wildfire Detection Demo — Jayesh Kumeriya MT24AAI032")
    print("=" * 60)

    if mixed_error:
        print(f"\n⚠️  Tab 1 model not loaded:\n  {mixed_error}")
    else:
        print("✅ Tab 1 — Mixed model loaded")

    if robust_error:
        print(f"\n⚠️  Tab 2 model not loaded:\n  {robust_error}")
    else:
        print("✅ Tab 2 — Robust model loaded")

    print("\nStarting Gradio server...")
    print("=" * 60 + "\n")

    demo.launch(
        share=True,
        show_error=True,
        server_port=7860,
    )