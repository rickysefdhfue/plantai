from pathlib import Path
import os, sys, io, json, base64, hashlib, html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
import torch
from streamlit.components.v1 import declare_component

# ---------------------------------------------------------------- configuration
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path(os.environ.get("PLANTAI_PROJECT_DIR", str(APP_DIR)))
sys.path.insert(0, str(PROJECT_DIR))
from plant_inference import PlantDiseaseClassifier

clipboard = declare_component("plantai_clipboard", path=str(APP_DIR / "clipboard_component"))

st.set_page_config(page_title="PlantAI - Plant Disease Detection", page_icon="🌱",
                   layout="wide", initial_sidebar_state="expanded")

CLASS_NAMES = ["bacterial", "fungal", "healthy", "rust", "viral"]
MODEL_PATHS = {
    "EfficientNet-B0": PROJECT_DIR / "outputs/efficientnet_b0/best.pt",
    "MobileNetV3-Large": PROJECT_DIR / "outputs/mobilenet_v3_large/best.pt",
    "ResNet-50": PROJECT_DIR / "outputs/resnet50/best.pt",
}
CONF_THRESHOLD = 0.65
LEAF_THRESHOLD = 0.50
MAX_IMAGES = 12
TEMPERATURE_FILE = APP_DIR / "temperatures.json"
MODEL_INFO_FILE = PROJECT_DIR / "model_info.json"

CLASS_META = {
    "bacterial": dict(icon="🦠", color="#2563eb",
        symptoms="Water-soaked or angular lesions, yellowing, and sometimes leaf-edge necrosis.",
        advice="Remove badly affected plant material where appropriate, avoid overhead watering, and consult a local agricultural expert."),
    "fungal": dict(icon="🍄", color="#a16207",
        symptoms="Spots, powdery growth, mildew-like patches, or irregular necrotic areas.",
        advice="Improve airflow, avoid prolonged leaf wetness, and consult a local agricultural expert."),
    "healthy": dict(icon="✅", color="#16a34a",
        symptoms="No obvious disease symptoms are indicated by this classifier.",
        advice="Continue routine monitoring and good crop hygiene; consult a local agricultural expert if symptoms appear."),
    "rust": dict(icon="🟠", color="#c2410c",
        symptoms="Orange, yellow, brown, or reddish powdery pustules may appear on leaf surfaces.",
        advice="Avoid handling or spreading affected foliage between plants and consult a local agricultural expert."),
    "viral": dict(icon="🧬", color="#7c3aed",
        symptoms="Mottling, mosaic patterns, curling, distortion, or unusual stunting may occur.",
        advice="Limit plant-to-plant contact and insect-vector exposure where practical, and consult a local agricultural expert."),
}

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
.stApp{background:#f4f8f5;color:#1f2937}
.block-container{padding-top:1.5rem;max-width:1200px}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}

/* sidebar */
[data-testid="stSidebar"]{background:#10261c}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,
[data-testid="stSidebar"] summary,[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{color:#e8f3ec !important}
[data-testid="stSidebar"] hr{border-color:#24473a}
.brand{text-align:center;padding:.4rem 0 .2rem 0}
.brand .b1{font-size:1.7rem;font-weight:800;color:#4ade80}
.brand .b2{font-size:.85rem;color:#a7c4b5}
.pill{padding:.45rem .7rem;border-radius:10px;font-size:.83rem;margin:.25rem 0}
.pill-ok{background:#14532d;color:#dcfce7}
.pill-warn{background:#713f12;color:#fef3c7}

/* hero + cards */
.hero{background:linear-gradient(135deg,#0f3d2a 0%,#15803d 60%,#22c55e 100%);border-radius:22px;
      padding:1.8rem 2.1rem;margin-bottom:1.1rem}
.hero-title{color:#fff;font-size:2.05rem;font-weight:800;line-height:1.2}
.hero-sub{color:#e6fff0;font-size:1.02rem;margin-top:.45rem}
.card{background:#fff;color:#1f2937;border:1px solid #dbe7df;border-radius:16px;padding:1.05rem 1.2rem;
      box-shadow:0 1px 3px rgba(16,38,28,.06);height:100%}
.card-title{font-weight:750;font-size:1.05rem;color:#14532d;margin-bottom:.3rem}
.card p{color:#374151;margin:.2rem 0}
.metric{font-size:2rem;font-weight:800;color:#15803d;line-height:1.1}
.metric-l{color:#52665a;font-size:.9rem}
.cchip{display:inline-block;margin:.2rem .35rem .2rem 0;padding:.3rem .8rem;border-radius:999px;
       background:#fff;border:1px solid #dbe7df;font-weight:650;color:#1f2937}

/* steps */
.step{display:flex;align-items:center;gap:.7rem;margin:1.4rem 0 .6rem 0}
.step .n{background:#16a34a;color:#fff;border-radius:50%;width:30px;height:30px;display:flex;
         align-items:center;justify-content:center;font-weight:700}
.step .t{font-size:1.25rem;font-weight:780;color:#14532d}

/* verdict + model cards */
.verdict{border-radius:16px;padding:1.1rem 1.3rem;border:1px solid;display:flex;gap:1rem;align-items:center}
.verdict .vi{font-size:2.5rem}
.verdict .vt{font-size:1.55rem;font-weight:800;color:#111827;line-height:1.2}
.verdict .vs{color:#374151;margin-top:.2rem}
.verdict.ok{background:#ecfdf3;border-color:#86efac}
.verdict.warn{background:#fffbeb;border-color:#fcd34d}
.verdict.bad{background:#fef2f2;border-color:#fca5a5}
.mc{background:#fff;border:1px solid #dbe7df;border-top:5px solid #16a34a;border-radius:14px;padding:.85rem 1rem}
.mc .nm{color:#475569;font-weight:700;font-size:.88rem}
.mc .pr{font-size:1.3rem;font-weight:800;margin:.1rem 0}
.mc .cf{color:#475569;font-size:.88rem;margin-bottom:.4rem}
.bar{height:8px;background:#e5efe8;border-radius:6px;overflow:hidden}
.bar>span{display:block;height:100%;border-radius:6px}
.chip{display:inline-block;padding:.12rem .55rem;border-radius:999px;font-size:.75rem;font-weight:700;margin-top:.45rem}
.chip-ok{background:#dcfce7;color:#166534}
.chip-no{background:#fee2e2;color:#991b1b}
.notice{background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a;border-radius:12px;padding:.7rem 1rem;margin:.6rem 0}
.disclaimer{color:#52665a;font-size:.85rem;margin-top:1rem}

.stTabs [data-baseweb="tab"]{font-weight:650}
@media(max-width:700px){
  .hero{padding:1.2rem}.hero-title{font-size:1.55rem}
  .verdict{flex-direction:column;align-items:flex-start}
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- loading helpers
@st.cache_resource
def load_models():
    loaded = {}
    for name, path in MODEL_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        clf = PlantDiseaseClassifier(str(path))
        if clf.class_names != CLASS_NAMES:
            raise ValueError(f"{name} class order {clf.class_names} does not match {CLASS_NAMES}")
        loaded[name] = clf
    return loaded


@st.cache_data
def read_json(path_str, mtime):
    """mtime is part of the cache key, so editing the file is picked up without restarting."""
    try:
        return json.loads(Path(path_str).read_text())
    except Exception:
        return None


def get_json(path):
    path = Path(path)
    return read_json(str(path), path.stat().st_mtime if path.exists() else 0.0)


def get_temperatures():
    raw = get_json(TEMPERATURE_FILE)
    if not isinstance(raw, dict):
        return {}, False
    try:
        return {k: max(float(v), 1e-4) for k, v in raw.items()}, True
    except (TypeError, ValueError):
        return {}, False


def macro_f1(info, name):
    entry = (info or {}).get(name, {})
    if not isinstance(entry, dict):
        return None
    val = entry.get("macro_f1", entry.get("val_macro_f1"))
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- inference helpers
def image_from_bytes(data):
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if min(im.size) < 64:
            raise ValueError("image is too small (shorter side must be at least 64 px)")
        return im.copy()


def make_views(image, enabled):
    if not enabled:
        return [image]
    w, h = image.size
    crop = image.crop((int(w * .05), int(h * .05), int(w * .95), int(h * .95))).resize((w, h), Image.Resampling.BILINEAR)
    return [image, ImageOps.mirror(image), crop]


def calibrated_predict(clf, image, temperature=1.0, tta=True):
    batch = torch.stack([clf.transform(v) for v in make_views(image, tta)]).to(clf.device)
    with torch.inference_mode():
        logits = clf.model(batch).float()
        probs = torch.softmax(logits / float(temperature), dim=1).mean(dim=0).cpu().numpy()
    return {c: float(probs[i]) for i, c in enumerate(clf.class_names)}


def ensemble(results, weights=None):
    names = list(results)
    w = np.array([weights.get(n, 1.0) for n in names], dtype=float) if weights else np.ones(len(names))
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones(len(names))
    w = w / w.sum()
    arr = np.array([[results[n][c] for c in CLASS_NAMES] for n in names])
    combined = dict(zip(CLASS_NAMES, np.average(arr, axis=0, weights=w).tolist()))
    preds = {n: max(p, key=p.get) for n, p in results.items()}
    order = sorted(combined, key=combined.get, reverse=True)
    votes = sum(p == order[0] for p in preds.values())
    return combined, preds, votes, order


@st.cache_resource
def load_clip():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    return model, preprocess, open_clip.get_tokenizer("ViT-B-32")


def leaf_likelihood(image):
    model, prep, tokenizer = load_clip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    texts = tokenizer(["a photo of a plant leaf", "a photo of something that is not a plant leaf"]).to(device)
    with torch.inference_mode():
        logits = model(prep(image).unsqueeze(0).to(device), texts)
        return float(logits.softmax(-1)[0, 0].item())


def run_analysis(previews, use_tta, use_clip, weighted):
    models = load_models()
    info = get_json(MODEL_INFO_FILE)
    temps, _ = get_temperatures()
    notices, weights = [], None
    if weighted:
        w = {n: macro_f1(info, n) for n in models}
        if all(v is not None for v in w.values()):
            weights = w
        else:
            notices.append("Macro-F1 weights are missing or incomplete, so equal weights were used.")
    clip_ok = use_clip
    if clip_ok:
        try:
            import open_clip  # noqa: F401
        except ImportError:
            clip_ok = False
            notices.append("open_clip_torch is not installed, so the leaf check was skipped.")

    items, summary, full = [], [], []
    for name, im in previews:
        item = dict(name=name, image=im, status="ok", leaf=None)
        if clip_ok:
            try:
                item["leaf"] = leaf_likelihood(im)
            except Exception as exc:
                clip_ok = False
                notices.append(f"Leaf check skipped: {exc}")
        if item["leaf"] is not None and item["leaf"] < LEAF_THRESHOLD:
            item["status"] = "not_leaf"
            items.append(item)
            summary.append({"Filename": name, "Decision": "Not leaf-like", "Top class": "-",
                            "Confidence (%)": round(item["leaf"] * 100, 1), "Votes": 0})
            continue
        results = {mn: calibrated_predict(clf, im, temps.get(mn, 1.0), use_tta) for mn, clf in models.items()}
        combined, preds, votes, order = ensemble(results, weights)
        top, conf = order[0], combined[order[0]]
        uncertain = conf < CONF_THRESHOLD or votes < 2
        item.update(status="uncertain" if uncertain else "ok", results=results, combined=combined,
                    preds=preds, votes=votes, order=order, temps={mn: temps.get(mn, 1.0) for mn in models})
        items.append(item)
        decision = ("Uncertain: " if uncertain else "Likely ") + top
        summary.append({"Filename": name, "Decision": decision, "Top class": top,
                        "Confidence (%)": round(conf * 100, 1), "Votes": votes})
        for mn, p in results.items():
            full.append({"Filename": name, "Record": "Model", "Model": mn, "Prediction": preds[mn],
                         "Confidence (%)": round(100 * p[preds[mn]], 2), "Decision": decision,
                         **{f"{c.title()} (%)": round(100 * p[c], 2) for c in CLASS_NAMES}})
        full.append({"Filename": name, "Record": "Combined", "Model": "Ensemble", "Prediction": top,
                     "Confidence (%)": round(conf * 100, 2), "Decision": decision,
                     **{f"{c.title()} (%)": round(100 * combined[c], 2) for c in CLASS_NAMES}})
    return dict(items=items, summary=summary, full=full, notices=notices)


# ---------------------------------------------------------------- small UI helpers
def step(n, text):
    st.markdown(f'<div class="step"><div class="n">{n}</div><div class="t">{html.escape(text)}</div></div>',
                unsafe_allow_html=True)


def go_detect():
    st.session_state.page = "Disease Detection"


def clear_pasted():
    st.session_state.pasted = []


def verdict_html(item):
    if item["status"] == "not_leaf":
        cls, icon = "bad", "🚫"
        title = "This does not look like a plant leaf"
        sub = (f"Leaf-check score {item['leaf'] * 100:.0f}% (needs {LEAF_THRESHOLD * 100:.0f}%). "
               "Try a clearer, closer photo of a single leaf.")
    else:
        top, second = item["order"][0], item["order"][1]
        c = item["combined"]
        if item["status"] == "uncertain":
            cls, icon = "warn", "🤔"
            title = f"Uncertain - possibly {top.title()}"
            sub = (f"The models disagree or confidence is low. Top two: {top.title()} {c[top] * 100:.1f}% "
                   f"and {second.title()} {c[second] * 100:.1f}%.")
        else:
            cls, icon = "ok", CLASS_META[top]["icon"]
            title = f"Likely {top.title()}"
            sub = f"{item['votes']}/3 models agree - combined confidence {c[top] * 100:.1f}%."
    return (f'<div class="verdict {cls}"><div class="vi">{icon}</div>'
            f'<div><div class="vt">{html.escape(title)}</div><div class="vs">{html.escape(sub)}</div></div></div>')


def model_card_html(name, item):
    pred = item["preds"][name]
    p = item["results"][name][pred]
    col = CLASS_META[pred]["color"]
    agree = pred == item["order"][0]
    chip = ('<span class="chip chip-ok">agrees with combined result</span>' if agree
            else '<span class="chip chip-no">disagrees with combined result</span>')
    return (f'<div class="mc"><div class="nm">{html.escape(name)}</div>'
            f'<div class="pr" style="color:{col}">{CLASS_META[pred]["icon"]} {pred.upper()}</div>'
            f'<div class="cf">Confidence {p * 100:.1f}% - T={item["temps"][name]:.2f}</div>'
            f'<div class="bar"><span style="width:{p * 100:.1f}%;background:{col}"></span></div>{chip}</div>')


def combined_chart(item):
    order = item["order"]
    fig = go.Figure(go.Bar(
        x=[item["combined"][c] * 100 for c in reversed(order)],
        y=[c.title() for c in reversed(order)], orientation="h",
        marker_color=[CLASS_META[c]["color"] for c in reversed(order)],
        text=[f"{item['combined'][c] * 100:.1f}%" for c in reversed(order)],
        textposition="outside", cliponaxis=False))
    fig.update_layout(template="plotly_white", height=290, margin=dict(l=10, r=50, t=10, b=10),
                      font=dict(color="#1f2937", size=14), paper_bgcolor="white", plot_bgcolor="white",
                      xaxis=dict(range=[0, 105], title="Calibrated estimate (%)"))
    return fig


def per_model_chart(item):
    palette = ["#16a34a", "#0ea5e9", "#f59e0b"]
    fig = go.Figure()
    for (mn, p), color in zip(item["results"].items(), palette):
        fig.add_bar(name=mn, x=[c.title() for c in CLASS_NAMES], y=[p[c] * 100 for c in CLASS_NAMES],
                    marker_color=color)
    fig.update_layout(template="plotly_white", barmode="group", height=320, margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(color="#1f2937", size=14), paper_bgcolor="white", plot_bgcolor="white",
                      yaxis=dict(range=[0, 105], title="Probability (%)"), legend=dict(orientation="h", y=-0.2))
    return fig


def gradcam_panel(item):
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    except ImportError as exc:
        st.error(f"Grad-CAM dependency missing: {exc}")
        st.info("Add grad-cam to requirements.txt and reboot the app.")
        return

    try:
        models = load_models()
        cols = st.columns(3)

        for col, mn in zip(cols, MODEL_PATHS):
            clf = models[mn]
            model = clf.model
            model.eval()

            if mn == "ResNet-50":
                target_layers = [model.layer4[-1]]
            else:
                target_layers = [model.features[-1]]

            input_tensor = (
                clf.transform(item["image"])
                .unsqueeze(0)
                .to(clf.device)
            )

            predicted_class = CLASS_NAMES.index(
                item["preds"][mn]
            )

            targets = [
                ClassifierOutputTarget(predicted_class)
            ]

            # Grad-CAM requires gradients
            with torch.enable_grad():
                cam = GradCAM(
                    model=model,
                    target_layers=target_layers
                )

                grayscale_cam = cam(
                    input_tensor=input_tensor,
                    targets=targets
                )[0]

            image_resized = item["image"].resize(
                (
                    input_tensor.shape[-1],
                    input_tensor.shape[-2]
                )
            )

            rgb_img = (
                np.asarray(image_resized)
                .astype(np.float32) / 255.0
            )

            visualization = show_cam_on_image(
                rgb_img,
                grayscale_cam,
                use_rgb=True
            )

            with col:
                st.image(
                    visualization,
                    caption=f"{mn} Grad-CAM",
                    use_container_width=True
                )

    except Exception as exc:
        st.error(f"Grad-CAM generation failed: {exc}")


def render_item(item):
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.image(item["image"], caption=item["name"], use_container_width=True)
    with right:
        st.markdown(verdict_html(item), unsafe_allow_html=True)
        if item["status"] == "not_leaf":
            st.caption("The leaf check is a heuristic. Turn it off in the sidebar if it wrongly rejects a real leaf.")
            return
        st.write("")
        cols = st.columns(3)
        for col, mn in zip(cols, MODEL_PATHS):
            with col:
                st.markdown(model_card_html(mn, item), unsafe_allow_html=True)
        if item["votes"] < 3:
            st.markdown('<div class="notice"><b>Model votes:</b> ' + " - ".join(
                f"{html.escape(m)}: {p}" for m, p in item["preds"].items()) + "</div>", unsafe_allow_html=True)

    top = item["order"][0]
    meta = CLASS_META[top]
    st.write("")
    a, b = st.columns([1.3, 1], gap="large")
    with a:
        tab1, tab2, tab3 = st.tabs(["Combined probabilities", "Per-model comparison", "Probability table"])
        with tab1:
            st.plotly_chart(combined_chart(item), use_container_width=True, theme=None)
            st.caption("Calibrated estimates (averaged over the three models), not guarantees.")
        with tab2:
            st.plotly_chart(per_model_chart(item), use_container_width=True, theme=None)
        with tab3:
            df = pd.DataFrame(item["results"]).T[CLASS_NAMES] * 100
            df.columns = [c.title() for c in CLASS_NAMES]
            df.index.name = "Model"
            st.dataframe(df, use_container_width=True, column_config={
                c.title(): st.column_config.ProgressColumn(c.title(), format="%.1f%%", min_value=0, max_value=100)
                for c in CLASS_NAMES})
    with b:
        st.markdown(
            f'<div class="card"><div class="card-title">{meta["icon"]} About "{top.title()}"</div>'
            f'<p><b>What it often looks like:</b> {html.escape(meta["symptoms"])}</p>'
            f'<p><b>General next step:</b> {html.escape(meta["advice"])}</p></div>', unsafe_allow_html=True)

    if st.toggle("Show where each model looked (Grad-CAM)", key=f"cam_{hashlib.md5(item['name'].encode()).hexdigest()}"):
        gradcam_panel(item)


# ---------------------------------------------------------------- sidebar
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "pasted" not in st.session_state:
    st.session_state.pasted = []

with st.sidebar:
    st.markdown('<div class="brand"><div class="b1">🌱 PlantAI</div>'
                '<div class="b2">Plant disease detection</div></div>', unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigation", ["Home", "Disease Detection", "About Project"], key="page")
    st.divider()
    st.markdown("**Inference settings**")
    use_tta = st.checkbox("Test-time augmentation", value=True,
                          help="Averages predictions over the original, a mirrored copy and a slight crop.")
    use_clip = st.checkbox("Leaf check (CLIP)", value=True,
                           help="Rejects photos that do not look like a plant leaf. A heuristic only.")
    weighted = st.checkbox("Weight models by macro-F1", value=False)
    temperatures, calibrated = get_temperatures()
    if calibrated:
        st.markdown('<div class="pill pill-ok">✔ Calibration file loaded</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="pill pill-warn">⚠ Uncalibrated (temperatures.json missing)</div>',
                    unsafe_allow_html=True)
    with st.expander("Model details"):
        info = get_json(MODEL_INFO_FILE)
        for name in MODEL_PATHS:
            f1 = macro_f1(info, name)
            st.write(f"**{name}** - macro-F1: {f1:.3f}" if f1 is not None else f"**{name}** - macro-F1: n/a")
        st.write("Classes: " + ", ".join(CLASS_NAMES))
        st.write(f"Confidence threshold: {CONF_THRESHOLD:.0%}")
    st.caption("Research / decision-support prototype")

# ---------------------------------------------------------------- pages
if page == "Home":
    st.markdown('<div class="hero"><div class="hero-title">🌱 AI crop disease detection</div>'
                '<div class="hero-sub">Three deep-learning models vote on the health of a leaf photo '
                'and tell you when they are not sure.</div></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, val, label in [(c1, "3", "Deep-learning models"), (c2, "5", "Result categories"),
                            (c3, f"{CONF_THRESHOLD:.0%}", "Confidence needed for a firm answer")]:
        with col:
            st.markdown(f'<div class="card"><div class="metric">{val}</div><div class="metric-l">{label}</div></div>',
                        unsafe_allow_html=True)
    st.write("")
    s1, s2, s3 = st.columns(3)
    for col, n, title, text in [
        (s1, "1", "Add a photo", "Upload files, paste a screenshot or copied image, or take a picture with your camera."),
        (s2, "2", "Models analyse it", "EfficientNet-B0, MobileNetV3-Large and ResNet-50 each give their view."),
        (s3, "3", "Read the verdict", "You get a combined answer, how many models agree, and a clear warning when unsure.")]:
        with col:
            st.markdown(f'<div class="card"><div class="card-title">{n}. {title}</div><p>{text}</p></div>',
                        unsafe_allow_html=True)
    st.write("")
    st.markdown("".join(f'<span class="cchip">{m["icon"]} {c.title()}</span>' for c, m in CLASS_META.items()),
                unsafe_allow_html=True)
    st.write("")
    st.button("Start disease detection →", type="primary", on_click=go_detect)

elif page == "Disease Detection":
    st.markdown('<div class="hero"><div class="hero-title">🌿 Plant disease detection</div>'
                '<div class="hero-sub">Add one or more leaf photos, check the preview, then press Analyse.</div></div>',
                unsafe_allow_html=True)

    step(1, "Add your images")
    tab_up, tab_paste, tab_cam = st.tabs(["📁 Upload files", "📋 Paste image", "📷 Camera"])
    with tab_up:
        uploads = st.file_uploader("Choose JPG, JPEG or PNG images", type=["jpg", "jpeg", "png"],
                                   accept_multiple_files=True, key="plant_uploads")
    with tab_paste:
        val = clipboard(key="clipboard_image", default=None)
        if isinstance(val, dict) and val.get("id") and val.get("data"):
            if val["id"] not in {p["id"] for p in st.session_state.pasted}:
                try:
                    raw = base64.b64decode(val["data"].split(",", 1)[-1])
                    st.session_state.pasted.append(
                        dict(id=val["id"], name=val.get("name") or "pasted.png", bytes=raw))
                    st.session_state.pasted = st.session_state.pasted[-MAX_IMAGES:]
                except Exception:
                    st.warning("The pasted image could not be decoded. Try again or use Upload.")
        if st.session_state.pasted:
            st.caption(f"{len(st.session_state.pasted)} pasted image(s) added.")
            st.button("Clear pasted images", on_click=clear_pasted)
        else:
            st.caption("Copy an image (or a screenshot), click the box, then press Ctrl+V. "
                       "If your browser blocks pasting, use Upload instead.")
    with tab_cam:
        shot = st.camera_input("Take a photo of a leaf")

    items = [(f.name, f.getvalue()) for f in (uploads or [])]
    items += [(p["name"], p["bytes"]) for p in st.session_state.pasted]
    if shot is not None:
        items.append(("camera.jpg", shot.getvalue()))
    unique, seen = [], set()
    for n, b in items:
        h = hashlib.sha256(b).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append((n, b, h))
    if len(unique) > MAX_IMAGES:
        st.warning(f"Only the first {MAX_IMAGES} images are used.")
        unique = unique[:MAX_IMAGES]

    previews, errors = [], []
    for n, b, h in unique:
        try:
            previews.append((n, image_from_bytes(b), h))
        except Exception as exc:
            errors.append(f"{n}: {exc}")
    for e in errors:
        st.error(f"Skipped {e}")

    if previews:
        step(2, "Check the preview")
        cols = st.columns(4)
        for i, (n, im, h) in enumerate(previews):
            with cols[i % 4]:
                st.image(im, caption=f"{n} - {im.width}x{im.height}", use_container_width=True)
        step(3, "Run the analysis")
        if st.button("⚡ Analyse images", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading models and analysing..."):
                    result = run_analysis([(n, im) for n, im, h in previews], use_tta, use_clip, weighted)
                result["hashes"] = [h for _, _, h in previews]
                st.session_state["analysis"] = result
            except Exception as exc:
                st.session_state.pop("analysis", None)
                st.error(f"Analysis failed: {exc}")
    else:
        st.markdown('<div class="notice">No images yet. Add one above to get started.</div>', unsafe_allow_html=True)

    analysis = st.session_state.get("analysis")
    current = [h for _, _, h in previews]
    if analysis and analysis["hashes"] != current:
        st.markdown('<div class="notice">Your images changed. Press <b>Analyse images</b> to update the results.</div>',
                    unsafe_allow_html=True)
        analysis = None
    if analysis:
        step(4, "Results")
        for note in analysis["notices"]:
            st.markdown(f'<div class="notice">{html.escape(note)}</div>', unsafe_allow_html=True)
        names = [it["name"] for it in analysis["items"]]
        chosen = names[0]
        if len(names) > 1:
            chosen = st.selectbox("Show details for", names)
        render_item(next(it for it in analysis["items"] if it["name"] == chosen))

        if len(names) > 1:
            st.markdown("#### All images")
            sdf = pd.DataFrame(analysis["summary"])
            st.dataframe(sdf, use_container_width=True, hide_index=True, column_config={
                "Confidence (%)": st.column_config.ProgressColumn("Confidence (%)", format="%.1f", min_value=0, max_value=100)})
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("⬇ Download summary (CSV)", pd.DataFrame(analysis["summary"]).to_csv(index=False).encode(),
                               file_name="plantai_summary.csv", mime="text/csv", use_container_width=True)
        with d2:
            st.download_button("⬇ Download per-model report (CSV)", pd.DataFrame(analysis["full"]).to_csv(index=False).encode(),
                               file_name="plantai_full_report.csv", mime="text/csv", use_container_width=True,
                               disabled=not analysis["full"])
        st.markdown('<div class="disclaimer">AI-assisted screening only, not a definitive diagnosis. '
                    'Confirm important decisions with an agricultural expert.</div>', unsafe_allow_html=True)

elif page == "About Project":
    st.markdown('<div class="hero"><div class="hero-title">About PlantAI</div>'
                '<div class="hero-sub">How the app reaches its answer, and what it cannot do.</div></div>',
                unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="card"><div class="card-title">Models and classes</div>'
                    '<p>EfficientNet-B0, MobileNetV3-Large and ResNet-50 classify a leaf image into '
                    'bacterial, fungal, healthy, rust or viral.</p>'
                    '<div class="card-title" style="margin-top:.8rem">Ensemble and calibration</div>'
                    '<p>Each model\'s probabilities can be temperature-scaled using a held-out validation set. '
                    'The ensemble averages the calibrated distributions, optionally weighted by validation macro-F1.</p></div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card"><div class="card-title">How to read a result</div>'
                    '<p><b>Likely</b> - at least two models agree and combined confidence is above the threshold.</p>'
                    '<p><b>Uncertain</b> - the models disagree or confidence is low. Treat it as a hint only.</p>'
                    '<p><b>Not leaf-like</b> - the optional leaf check rejected the photo.</p>'
                    '<div class="card-title" style="margin-top:.8rem">Limitations</div>'
                    '<p>The leaf check is a heuristic. Grad-CAM shows influential regions but does not prove causal reasoning. '
                    'Predictions are estimates, not professional agricultural advice, and the five classes are broad groups, '
                    'not specific diseases or crops.</p></div>', unsafe_allow_html=True)
