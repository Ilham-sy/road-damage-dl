"""
RoadScan AI - interactive dashboard for the DSA4050 term paper
"Intelligent Road Damage Detection and Classification Using Deep Learning".

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import io
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ROOT / "models"
SAMPLES = ROOT / "samples"

CLASSES = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]
CODES = {"Longitudinal crack": "D00", "Transverse crack": "D10", "Alligator crack": "D20", "Pothole": "D40"}
COLORS = {"Longitudinal crack": "#2a78d6", "Transverse crack": "#eb6834",
          "Alligator crack": "#1baf7a", "Pothole": "#eda100"}
# Severity weight = how urgently each damage type needs repair (used for the Road Health Score)
SEVERITY = {"Longitudinal crack": 1.0, "Transverse crack": 1.5, "Alligator crack": 3.0, "Pothole": 4.0}
REPAIR = {
    "Longitudinal crack": "Crack sealing - low cost, prevents water getting in.",
    "Transverse crack": "Crack sealing / routing - watch for widening in cold or wet seasons.",
    "Alligator crack": "Structural failure of the base - needs full-depth patching or resurfacing.",
    "Pothole": "Safety hazard - fill and compact (cold or hot mix) as soon as possible.",
}
MODEL_LABELS = {"yolo11n_closeups": "YOLO11n + close-ups (retrained)", "yolo11n": "YOLO11n (2024)",
                "yolov8n": "YOLOv8n (2023)"}

st.set_page_config(page_title="RoadScan AI - Road Damage Detection", page_icon="🛣️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg, #1f2a37 0%, #2a3f57 60%, #2a78d6 140%);
       border-radius: 14px; padding: 22px 28px; color: #f5f7fa; margin-bottom: 14px;}
.hero h1 {color: #fff; font-size: 2.0rem; margin: 0 0 4px 0;}
.hero p {margin: 0; color: #d6dde6; font-size: 1.02rem;}
.chip {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .82rem;
       margin: 6px 6px 0 0; background: rgba(255,255,255,.12); color:#fff;}
.grade {border-radius: 12px; padding: 16px 18px; text-align:center; border: 1px solid #e3e6ea;}
.grade .big {font-size: 2.6rem; font-weight: 700; line-height: 1;}
.grade .lab {font-size: 1.0rem; font-weight: 600; margin-top: 6px;}
.legend-dot {display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:middle;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ loaders
@st.cache_resource(show_spinner="Loading the deep learning model...")
def load_model(name):
    from ultralytics import YOLO
    return YOLO(str(MODELS / f"{name}_best.pt"))


@st.cache_data
def load_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_csv(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


def available_models():
    return [m for m in ["yolo11n_closeups", "yolo11n", "yolov8n"] if (MODELS / f"{m}_best.pt").exists()]


def sample_list():
    return sorted(p.stem for p in (SAMPLES / "images").glob("*.jpg"))


def ground_truth(stem, W, H):
    f = SAMPLES / "labels" / f"{stem}.txt"
    out = []
    if f.exists():
        for l in f.read_text().split("\n"):
            if l.strip():
                c, x, y, w, h = l.split()
                c, x, y, w, h = int(c), float(x), float(y), float(w), float(h)
                out.append({"class": CLASSES[c], "x1": (x - w / 2) * W, "y1": (y - h / 2) * H,
                            "x2": (x + w / 2) * W, "y2": (y + h / 2) * H, "confidence": 1.0})
    return out


# ------------------------------------------------------------------ inference + scoring
def _predict(model, arr, conf, iou):
    r = model.predict(arr, imgsz=416, conf=conf, iou=iou, device="cpu", verbose=False)[0]
    return r.boxes.xyxy.numpy(), r.boxes.cls.numpy().astype(int), r.boxes.conf.numpy(), r.speed["inference"]


def detect(model, img, conf, iou, closeup=False):
    """Run the detector. closeup=True adds a 'zoomed-out' pass: the photo is shrunk inside a grey
    frame so close-up damage looks as small as in the training photos (taken from a motorbike)."""
    arr = np.array(img.convert("RGB"))[..., ::-1].copy()  # PIL RGB -> OpenCV BGR
    H, W = arr.shape[:2]
    boxes, cls, scores, ms = _predict(model, arr, conf, iou)
    if closeup:
        f = 2.5
        canvas = np.full((int(H * f), int(W * f), 3), 114, np.uint8)
        y0, x0 = (canvas.shape[0] - H) // 2, (canvas.shape[1] - W) // 2
        canvas[y0:y0 + H, x0:x0 + W] = arr
        b2, c2, s2, ms2 = _predict(model, canvas, conf, iou)
        ms += ms2
        if len(b2):
            b2 = b2 - np.array([x0, y0, x0, y0])
            b2[:, [0, 2]] = b2[:, [0, 2]].clip(0, W)
            b2[:, [1, 3]] = b2[:, [1, 3]].clip(0, H)
            keep = ((b2[:, 2] - b2[:, 0]) > 4) & ((b2[:, 3] - b2[:, 1]) > 4)
            boxes = np.concatenate([boxes, b2[keep]]); cls = np.concatenate([cls, c2[keep]])
            scores = np.concatenate([scores, s2[keep]])
        if len(boxes):  # merge duplicates from the two passes (per class)
            import torch
            from torchvision.ops import batched_nms
            k = batched_nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32),
                            torch.tensor(cls), iou).numpy()
            boxes, cls, scores = boxes[k], cls[k], scores[k]
    dets = [{"class": CLASSES[int(c)], "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
             "confidence": float(sc)} for b, c, sc in zip(boxes, cls, scores)]
    return dets, ms


def open_photo(f):
    """Open an uploaded photo the right way up (phones store rotation in EXIF)."""
    return ImageOps.exif_transpose(Image.open(f)).convert("RGB")


def health_score(dets, W, H):
    """0-100: starts at 100 and loses points for every damage, weighted by type, size and confidence."""
    penalty = 0.0
    for d in dets:
        area_pct = 100 * (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]) / (W * H)
        penalty += SEVERITY[d["class"]] * d["confidence"] * (4 + 0.5 * area_pct)
    return max(0, round(100 - penalty))


def grade(score):
    if score >= 85:
        return "Good", "#1baf7a", "Routine inspection only."
    if score >= 65:
        return "Fair", "#eda100", "Monitor - schedule preventive maintenance."
    if score >= 40:
        return "Poor", "#eb6834", "Repair soon - damage is spreading."
    return "Critical", "#e34948", "Urgent repair - risk to road users."


def draw(img, dets, dashed=False):
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(12, img.width // 40))
    except OSError:
        font = ImageFont.load_default()
    lw = max(2, img.width // 170)
    for det in dets:
        col = COLORS[det["class"]]
        box = [det["x1"], det["y1"], det["x2"], det["y2"]]
        if dashed:
            x1, y1, x2, y2 = box
            for x in np.arange(x1, x2, 12):
                d.line([(x, y1), (min(x + 6, x2), y1)], fill=col, width=lw)
                d.line([(x, y2), (min(x + 6, x2), y2)], fill=col, width=lw)
            for y in np.arange(y1, y2, 12):
                d.line([(x1, y), (x1, min(y + 6, y2))], fill=col, width=lw)
                d.line([(x2, y), (x2, min(y + 6, y2))], fill=col, width=lw)
        else:
            d.rectangle(box, outline=col, width=lw)
        txt = f"{CODES[det['class']]} {det['class']}" + ("" if dashed else f" {det['confidence']:.0%}")
        tb = d.textbbox((0, 0), txt, font=font)
        tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 6
        ty = det["y1"] - th if det["y1"] - th > 0 else det["y1"]
        d.rectangle([det["x1"], ty, det["x1"] + tw, ty + th], fill=col)
        d.text((det["x1"] + 4, ty + 2), txt, fill="#111111", font=font)
    return img


def grade_card(score):
    g, col, advice = grade(score)
    st.markdown(f"""<div class="grade" style="border-top: 6px solid {col}">
        <div style="color:#5b6470;font-size:.85rem">ROAD HEALTH SCORE</div>
        <div class="big">{score}<span style="font-size:1.1rem;color:#5b6470">/100</span></div>
        <div class="lab">{g}</div><div style="color:#5b6470;font-size:.88rem;margin-top:4px">{advice}</div>
        </div>""", unsafe_allow_html=True)


def gauge(score):
    g, col, _ = grade(score)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix": "/100"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f2a37", "thickness": 0.25},
               "steps": [{"range": [0, 40], "color": "#f6d4d3"}, {"range": [40, 65], "color": "#fbe0d3"},
                         {"range": [65, 85], "color": "#fcecc7"}, {"range": [85, 100], "color": "#d2f0e4"}]},
        title={"text": f"Road condition: <b>{g}</b>"}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def legend_html():
    return " ".join(f'<span style="margin-right:14px"><span class="legend-dot" style="background:{COLORS[c]}"></span>'
                    f'{CODES[c]} {c}</span>' for c in CLASSES)


# ------------------------------------------------------------------ header + sidebar
eda = load_json("eda.json") or {}
det_res = {m: load_json(f"detection_{m}.json") for m in ["yolo11n", "yolov8n"]}
best_det = max([m for m in det_res if det_res[m]], key=lambda m: det_res[m]["mAP50"], default=None)

st.markdown(f"""<div class="hero"><h1>🛣️ RoadScan AI</h1>
<p>Upload a road photo - a deep learning model finds cracks and potholes, draws boxes around them and grades the road.</p>
<span class="chip">Dataset: RDD2022 · {eda.get('n_images', '')} images · {eda.get('n_boxes', '')} damages</span>
<span class="chip">Models: YOLO11n vs YOLOv8n + 7 classifiers</span>
<span class="chip">DSA4050 Deep Learning · USIU-Africa</span></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Controls")
    models = available_models()
    if not models:
        st.error("No trained model found in models/. Run src/train_detection.py first.")
        st.stop()
    recommended = "yolo11n_closeups" if "yolo11n_closeups" in models else best_det
    model_name = st.selectbox("Detection model", models, index=models.index(recommended) if recommended in models else 0,
                              format_func=lambda m: MODEL_LABELS[m] + ("  ⭐ recommended" if m == recommended else ""))
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05,
                     help="Only show boxes the model is at least this sure about. Lower = more boxes, more false alarms.")
    iou = st.slider("Overlap (IoU) threshold", 0.2, 0.9, 0.5, 0.05,
                    help="How much two boxes may overlap before the weaker one is removed.")
    closeup = st.toggle("Close-up photo mode", value=True,
                        help="The model learned from photos taken from a motorbike, where damage looks small. "
                             "This adds a second, zoomed-out pass so close-up photos of potholes are found too. "
                             "Used for your own uploads; the test images do not need it.")
    st.markdown("---")
    st.markdown("**Damage classes**")
    for c in CLASSES:
        st.markdown(f'<span class="legend-dot" style="background:{COLORS[c]}"></span>{CODES[c]} {c}',
                    unsafe_allow_html=True)
    st.caption("Severity weights used in the health score: " +
               ", ".join(f"{CODES[c]}×{SEVERITY[c]:g}" for c in CLASSES))

model = load_model(model_name)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔍 Live Detector", "🧭 Road Survey (batch)", "📊 Dataset Explorer",
                                         "🏆 Model Arena", "💡 About the Project"])

# ------------------------------------------------------------------ TAB 1 live detector
with tab1:
    left, right = st.columns([1, 2.2])
    with left:
        src = st.radio("Image source", ["Pick a test image", "Upload your own photo"], horizontal=False)
        stem = None
        if src == "Upload your own photo":
            up = st.file_uploader("Road photo (jpg / png)", type=["jpg", "jpeg", "png"])
            img = open_photo(up) if up else None
        else:
            samples = sample_list()
            if "pick" not in st.session_state:
                # default demo photo: contains all four damage types
                demo = [x for x in samples if x.startswith("road_17_")]
                st.session_state.pick = demo[0] if demo else samples[0]
            if st.button("🎲 Random road", width="stretch"):
                st.session_state.pick = random.choice(samples)
            stem = st.selectbox("Test image (never seen in training)", samples,
                                index=samples.index(st.session_state.pick))
            img = Image.open(SAMPLES / "images" / f"{stem}.jpg")
        show_gt = stem is not None and st.toggle("Compare with human labels", value=True)

    if img is None:
        with right:
            st.info("⬅️ Upload a photo of a road, or switch to 'Pick a test image'.")
    else:
        W, H = img.size
        use_closeup = closeup and stem is None
        dets, ms = detect(model, img, conf, iou, closeup=use_closeup)
        score = health_score(dets, W, H)
        with right:
            if show_gt:
                c1, c2 = st.columns(2)
                c1.image(draw(img, ground_truth(stem, W, H), dashed=True), caption="Human labels (ground truth)",
                         width="stretch")
                c2.image(draw(img, dets), caption=f"{MODEL_LABELS[model_name]} prediction",
                         width="stretch")
            else:
                st.image(draw(img, dets), caption=f"{MODEL_LABELS[model_name]} prediction", width="stretch")
            st.markdown(legend_html(), unsafe_allow_html=True)

        st.markdown("---")
        k1, k2, k3, k4 = st.columns([1.3, 1, 1, 1])
        with k1:
            if dets:
                grade_card(score)
            else:
                st.markdown('''<div class="grade" style="border-top: 6px solid #9aa5b1">
                    <div style="color:#5b6470;font-size:.85rem">ROAD HEALTH SCORE</div>
                    <div class="big">–</div><div class="lab">No damage detected</div>
                    <div style="color:#5b6470;font-size:.88rem;margin-top:4px">See the note below.</div>
                    </div>''', unsafe_allow_html=True)
        k2.metric("Damages found", len(dets))
        k3.metric("Worst damage", max(dets, key=lambda d: SEVERITY[d["class"]])["class"].split()[0] if dets else "None")
        k4.metric("Inference time", f"{ms:.0f} ms", help="Time for the neural network to process this image on CPU")

        if dets:
            df = pd.DataFrame(dets)
            df["area % of image"] = (100 * (df.x2 - df.x1) * (df.y2 - df.y1) / (W * H)).round(2)
            df["confidence"] = (df.confidence * 100).round(1)
            df["recommended action"] = df["class"].map(REPAIR)
            st.markdown("#### What the model found")
            st.dataframe(df[["class", "confidence", "area % of image", "recommended action"]]
                         .rename(columns={"confidence": "confidence %"}), width="stretch", hide_index=True)
            buf = io.BytesIO(); draw(img, dets).save(buf, format="PNG")
            st.download_button("⬇️ Download annotated image", buf.getvalue(), "roadscan_result.png", "image/png")
        else:
            hint, _ = detect(model, img, 0.05, iou, closeup=True)
            msg = (f"No damage found at {conf:.0%} confidence. This does NOT prove the road is healthy: "
                   "the model was trained on photos taken from a motorbike, so very close, angled or "
                   "unusual photos can be missed.")
            if hint:
                best = max(hint, key=lambda d: d["confidence"])
                msg += (f" At a very low threshold it suspects a **{best['class'].lower()}** "
                        f"({best['confidence']:.0%} sure). Try moving the confidence slider down to about "
                        f"{max(0.05, round(best['confidence'] - 0.02, 2)):.2f}.")
            st.warning(msg)

# ------------------------------------------------------------------ TAB 2 batch survey
with tab2:
    st.markdown("#### Simulate a road survey")
    st.caption("A road agency (e.g. KeNHA, KURA or a county) drives a route and takes a photo every few metres. "
               "Here the model scans many photos at once and ranks which stretches need repair first.")
    cA, cB = st.columns([1, 2])
    with cA:
        mode = st.radio("Photos", ["Use test images", "Upload several photos"])
        if mode == "Use test images":
            n = st.slider("Number of road photos", 5, len(sample_list()), min(20, len(sample_list())))
            go_btn = st.button("🚗 Run survey", type="primary", width="stretch")
            files = [(s, Image.open(SAMPLES / "images" / f"{s}.jpg")) for s in sample_list()[:n]] if go_btn else []
        else:
            ups = st.file_uploader("Road photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
            files = [(u.name, open_photo(u)) for u in ups] if ups else []
    if files:
        rows, all_dets = [], []
        bar = st.progress(0.0, text="Scanning road photos...")
        for i, (name, im) in enumerate(files):
            d, _ = detect(model, im, conf, iou, closeup=closeup and mode != "Use test images")
            s = health_score(d, *im.size)
            rows.append({"photo": name, "segment": f"{i + 1:02d}", "health score": s,
                         "grade": grade(s)[0], "damages": len(d),
                         **{c: sum(x["class"] == c for x in d) for c in CLASSES}})
            all_dets += d
            bar.progress((i + 1) / len(files), text=f"Scanned {i + 1}/{len(files)}")
        bar.empty()
        sv = pd.DataFrame(rows)
        st.session_state.survey = (sv, files)

    if "survey" in st.session_state:
        sv, files = st.session_state.survey
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Photos scanned", len(sv))
        m2.metric("Average health", f"{sv['health score'].mean():.0f}/100")
        m3.metric("Total damages", int(sv.damages.sum()))
        m4.metric("Segments needing repair", int((sv["health score"] < 65).sum()))
        c1, c2 = st.columns([1.6, 1])
        with c1:
            fig = go.Figure()
            gc = {"Good": "#1baf7a", "Fair": "#eda100", "Poor": "#eb6834", "Critical": "#e34948"}
            fig.add_bar(x=sv.segment, y=sv["health score"], marker_color=[gc[g] for g in sv.grade],
                        customdata=sv[["grade", "damages"]], marker_cornerradius=4,
                        hovertemplate="Segment %{x}<br>Health %{y}/100<br>%{customdata[0]} · %{customdata[1]} damages<extra></extra>")
            fig.add_hline(y=65, line_dash="dot", line_color="#5b6470", annotation_text="repair line (65)",
                          annotation_position="top left")
            fig.update_layout(title="Health score along the route", height=340, yaxis_range=[0, 105],
                              xaxis_title="route segment", xaxis_tickangle=0,
                              margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)")
            fig.update_yaxes(gridcolor="#eceff3")
            st.plotly_chart(fig, width="stretch")
        with c2:
            tot = sv[CLASSES].sum().reset_index(); tot.columns = ["class", "count"]
            fig = px.bar(tot, x="count", y="class", orientation="h", color="class",
                         color_discrete_map=COLORS, text="count")
            fig.update_traces(marker_cornerradius=4)
            fig.update_layout(title="Damage types found", showlegend=False, height=340,
                              yaxis={"categoryorder": "array", "categoryarray": CLASSES[::-1], "title": ""},
                              margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        st.markdown("#### 🚧 Repair priority list (worst first)")
        st.dataframe(sv.sort_values("health score")[["segment", "photo", "health score", "grade", "damages"] + CLASSES],
                     width="stretch", hide_index=True,
                     column_config={"health score": st.column_config.ProgressColumn("health score", min_value=0, max_value=100, format="%d")})
        worst = sv.sort_values("health score").head(4)
        lookup = dict((n, im) for n, im in files)
        cols = st.columns(4)
        for col, (_, r) in zip(cols, worst.iterrows()):
            im = lookup[r.photo]
            d, _ = detect(model, im, conf, iou, closeup=closeup and mode != "Use test images")
            col.image(draw(im, d), caption=f"Segment {r.segment}: {r['health score']}/100 ({r.grade})", width="stretch")
        st.download_button("⬇️ Download survey report (CSV)", sv.to_csv(index=False), "road_survey.csv", "text/csv")

# ------------------------------------------------------------------ TAB 3 dataset explorer
with tab3:
    ann = load_csv("annotations.csv")
    st.markdown("#### The data: RDD2022 Road Damage Dataset (China MotorBike subset)")
    st.caption("Real smartphone photos of road surfaces taken from a motorbike, each damage hand-labelled with a box. "
               "Released for the IEEE Big Data 2022 Crowdsensing-based Road Damage Detection Challenge.")
    if eda:
        a, b, c, d = st.columns(4)
        a.metric("Images", f"{eda['n_images']:,}", f"{eda['n_train_images']} train / {eda['n_val_images']} test", delta_color="off")
        b.metric("Labelled damages", f"{eda['n_boxes']:,}")
        c.metric("Damages per image", eda["mean_boxes_per_image"], f"max {eda['max_boxes_per_image']}", delta_color="off")
        d.metric("Class imbalance", f"{eda['imbalance_ratio']}×", "most vs least common", delta_color="off")
    if ann is not None:
        pick = st.multiselect("Filter damage types", CLASSES, default=CLASSES)
        sub = ann[ann["class"].isin(pick)]
        c1, c2 = st.columns(2)
        with c1:
            cnt = sub.groupby(["class", "split"]).size().reset_index(name="boxes")
            cnt["split"] = cnt.split.map({"train": "Training", "val": "Test"})
            fig = px.bar(cnt, x="boxes", y="class", color="class", pattern_shape="split", orientation="h",
                         color_discrete_map=COLORS, category_orders={"class": CLASSES},
                         pattern_shape_map={"Training": "", "Test": "/"})
            fig.update_traces(marker_cornerradius=4)
            fig.update_layout(title="How many of each damage? (hatched = test set)", height=330, barmode="stack",
                              yaxis_title="", margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)",
                              legend_title="")
            st.plotly_chart(fig, width="stretch")
        with c2:
            fig = px.box(sub, x="class", y="area_pct", color="class", color_discrete_map=COLORS, points=False,
                         category_orders={"class": CLASSES}, log_y=True)
            fig.update_layout(title="How big is each damage? (% of photo, log scale)", height=330, showlegend=False,
                              xaxis_title="", yaxis_title="box area %", margin=dict(l=10, r=10, t=50, b=10),
                              plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        c3, c4 = st.columns(2)
        with c3:
            fig = px.density_heatmap(sub, x="x", y="y", nbinsx=20, nbinsy=20, color_continuous_scale="Blues")
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Where in the photo does damage appear?", height=360,
                              xaxis_title="left → right", yaxis_title="top → bottom", margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        with c4:
            fig = px.scatter(sub.sample(min(1500, len(sub)), random_state=1), x="w", y="h", color="class",
                             color_discrete_map=COLORS, opacity=0.55, category_orders={"class": CLASSES})
            fig.update_layout(title="Shape of each damage box (width vs height)", height=360,
                              xaxis_title="box width (fraction of photo)", yaxis_title="box height",
                              margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)", legend_title="")
            st.plotly_chart(fig, width="stretch")
        st.info("**What this tells us:** longitudinal cracks are 11× more common than potholes (class imbalance), "
                "transverse cracks are wide-and-flat while longitudinal cracks are tall-and-thin, and potholes are tiny "
                "(median 0.2% of the photo). Small, rare objects are the hardest for any model.")
        with st.expander("🖼️ Browse labelled photos"):
            cls = st.selectbox("Show photos containing", CLASSES, index=3)
            stems = [s for s in sample_list()
                     if any(l.split()[0] == str(CLASSES.index(cls))
                            for l in (SAMPLES / "labels" / f"{s}.txt").read_text().split("\n") if l.strip())]
            gcols = st.columns(4)
            for col, s in zip(gcols * 3, stems[:8]):
                im = Image.open(SAMPLES / "images" / f"{s}.jpg")
                col.image(draw(im, ground_truth(s, *im.size), dashed=True), width="stretch")

# ------------------------------------------------------------------ TAB 4 model arena
with tab4:
    st.markdown("#### Round 1 - Object detection: which YOLO finds damage best?")
    st.caption("Both networks start from COCO-pretrained weights and are fine-tuned on the same 1,581 training photos "
               "with identical settings. Scored on 396 unseen test photos.")
    rows = [{**{k: v for k, v in r.items() if not isinstance(v, dict) and k != "note"}, "model": MODEL_LABELS[m]}
            for m, r in det_res.items() if r]
    if rows:
        dt = pd.DataFrame(rows)
        show = dt[["model", "mAP50", "mAP50_95", "precision", "recall", "inference_ms_per_image", "params_millions", "train_minutes"]]
        st.dataframe(show.rename(columns={"mAP50": "mAP@50", "mAP50_95": "mAP@50-95", "inference_ms_per_image": "ms / image",
                                          "params_millions": "params (M)", "train_minutes": "train min (CPU)"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["mAP@50", "mAP@50-95", "precision", "recall"]})
        c1, c2 = st.columns(2)
        with c1:
            pc = []
            for m, r in det_res.items():
                if r:
                    for k, v in r["per_class_mAP50"].items():
                        name = k.split(" (")[0]
                        pc.append({"model": MODEL_LABELS[m], "class": name, "mAP@50": v})
            pc = pd.DataFrame(pc)
            fig = px.bar(pc, x="class", y="mAP@50", color="model", barmode="group",
                         color_discrete_sequence=["#2a78d6", "#9aa5b1"], text_auto=".2f",
                         category_orders={"class": CLASSES})
            fig.update_traces(marker_cornerradius=4)
            fig.update_layout(title="Accuracy per damage type (mAP@50)", height=360, xaxis_title="", legend_title="",
                              margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")
        with c2:
            metric = st.selectbox("Training curve", ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)",
                                                     "metrics/recall(B)", "train/box_loss", "val/box_loss", "train/cls_loss"])
            fig = go.Figure()
            for m, col in zip(["yolo11n", "yolov8n"], ["#2a78d6", "#9aa5b1"]):
                h = load_csv(f"training_{m}.csv")
                if h is not None:
                    h.columns = [c.strip() for c in h.columns]
                    fig.add_scatter(x=h.epoch, y=h[metric], name=MODEL_LABELS[m], mode="lines+markers",
                                    line=dict(color=col, width=2), marker=dict(size=7))
            fig.update_layout(title=f"Learning over epochs: {metric.split('/')[-1]}", height=320, hovermode="x unified",
                              xaxis_title="epoch", margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)",
                              legend=dict(orientation="h", y=-0.25))
            fig.update_yaxes(gridcolor="#eceff3")
            st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.markdown("#### Round 2 - Classification: classical machine learning vs deep learning")
    cl = load_json("classification.json")
    if cl:
        st.caption(f"Every labelled damage was cut out of its photo ({cl['n_train_crops']:,} training patches, "
                   f"{cl['n_val_crops']} test patches). Each model must name the damage type. Classical models see "
                   "hand-made HOG texture + colour features; deep models learn their own features from raw pixels.")
        cr = pd.DataFrame(cl["results"])
        best = cr.iloc[0]
        b1, b2, b3 = st.columns(3)
        b1.metric("🥇 Best model", best.model)
        b2.metric("Accuracy", f"{best.accuracy:.1%}")
        b3.metric("Macro F1 (treats rare classes fairly)", f"{best.macro_f1:.3f}")
        c1, c2 = st.columns([1.4, 1])
        with c1:
            long = cr.melt(id_vars=["model", "family"], value_vars=["accuracy", "macro_f1"], var_name="metric")
            long["metric"] = long.metric.map({"accuracy": "Accuracy", "macro_f1": "Macro F1"})
            fig = px.bar(long, y="model", x="value", color="metric", barmode="group", orientation="h",
                         color_discrete_sequence=["#2a78d6", "#eb6834"], text_auto=".3f",
                         category_orders={"model": cr.model.tolist()}, hover_data=["family"])
            fig.update_traces(marker_cornerradius=4)
            fig.update_layout(title="All 7 classifiers, best at top", height=460, yaxis_title="", xaxis_range=[0, 1.08],
                              legend_title="", margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        with c2:
            mname = st.selectbox("Confusion matrix for", cr.model.tolist())
            cm = np.array(cr[cr.model == mname].confusion.iloc[0])
            pct = cm / cm.sum(1, keepdims=True)
            short = ["Longit.", "Transv.", "Alligator", "Pothole"]
            fig = px.imshow(pct, x=short, y=short, color_continuous_scale="Blues", zmin=0, zmax=1,
                            labels=dict(x="Predicted", y="Actual", color="share"))
            fig.update_traces(text=[[f"{cm[i, j]}<br>{pct[i, j]:.0%}" for j in range(4)] for i in range(4)],
                              texttemplate="%{text}")
            fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
        hist = pd.DataFrame(cl["cnn_history"])
        with st.expander("📈 How the CNN learned (epoch by epoch)"):
            fig = px.line(hist, x="epoch", y=["val_acc", "val_macro_f1"], markers=True,
                          color_discrete_sequence=["#2a78d6", "#eb6834"])
            fig.update_layout(height=300, yaxis_title="score", legend_title="", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        with st.expander("🔢 Full results table"):
            pcf = pd.json_normalize(cl["results"])[["model", "family", "accuracy", "macro_f1", "weighted_f1", "train_seconds"]
                                                   + [f"per_class_f1.{c}" for c in CLASSES]]
            pcf.columns = [c.replace("per_class_f1.", "F1 ") for c in pcf.columns]
            st.dataframe(pcf, hide_index=True, width="stretch")

    ce = load_json("closeup_experiment.json")
    if ce:
        st.markdown("---")
        st.markdown("#### Round 3 - Fixing close-up photos (domain shift)")
        st.caption("The RDD2022 photos are taken from a motorbike, so their potholes are tiny (median 0.2% of the photo). "
                   "Close-up photos of potholes were missed. YOLO11n was retrained on RDD2022 plus 994 close-up pothole "
                   "photos (Gala et al., 2020) and tested on 249 close-ups it never saw.")
        b, a = ce["before"], ce["after"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Close-up potholes found (mAP@50)", f"{a['closeup_test']['mAP50']:.2f}",
                  f"{a['closeup_test']['mAP50'] - b['closeup_test']['mAP50']:+.2f} vs before")
        m2.metric("Road photos, all damage (mAP@50)", f"{a['rdd_test']['mAP50']:.2f}",
                  f"{a['rdd_test']['mAP50'] - b['rdd_test']['mAP50']:+.2f} vs before")
        m3.metric("Road photos, potholes (mAP@50)", f"{a['rdd_test']['pothole_mAP50']:.2f}",
                  f"{a['rdd_test']['pothole_mAP50'] - b['rdd_test']['pothole_mAP50']:+.2f} vs before")
        comp = pd.DataFrame([
            {"test set": "Close-up potholes (249)", "model": "Before (RDD only)", "mAP@50": b["closeup_test"]["mAP50"]},
            {"test set": "Close-up potholes (249)", "model": "After (+ close-ups)", "mAP@50": a["closeup_test"]["mAP50"]},
            {"test set": "Road photos (396)", "model": "Before (RDD only)", "mAP@50": b["rdd_test"]["mAP50"]},
            {"test set": "Road photos (396)", "model": "After (+ close-ups)", "mAP@50": a["rdd_test"]["mAP50"]},
        ])
        fig = px.bar(comp, x="test set", y="mAP@50", color="model", barmode="group", text_auto=".2f",
                     color_discrete_sequence=["#9aa5b1", "#2a78d6"])
        fig.update_traces(marker_cornerradius=4)
        fig.update_layout(title="Before vs after retraining", height=360, xaxis_title="", legend_title="",
                          yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ TAB 5 about
with tab5:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("""
#### The problem
Kenya's road register lists about **161,451 km** of roads, and in 2016 **56%** of the network was in poor condition
(Kenya Roads Board, RSIP II, 2018). Most damage is still found by engineers driving and looking.
Manual inspection is slow, subjective and expensive, so small cracks grow into potholes before anyone records them.

#### Why deep learning?
1. **Images are unstructured data.** A crack is a pattern of thousands of pixels - deep convolutional networks learn
   these visual features automatically instead of us hand-designing them.
2. **Detection, not just classification.** YOLO networks answer *what* the damage is **and** *where* it is, in one pass.
3. **Robust to the real world** - shadows, lane paint, manholes, wet roads and different phones.
4. **Fast and cheap.** A nano YOLO model runs on a phone, so any matatu or boda boda could become a road sensor.

#### Pipeline
`Phone photos → RDD2022 labels → YOLO fine-tuning → evaluation (mAP, F1) → Road Health Score → repair priority list`
""")
    with c2:
        st.markdown("#### Severity → action")
        st.dataframe(pd.DataFrame({"code": [CODES[c] for c in CLASSES], "damage": CLASSES,
                                   "weight": [SEVERITY[c] for c in CLASSES],
                                   "action": [REPAIR[c] for c in CLASSES]}), hide_index=True, width="stretch")
        st.markdown("#### Road Health Score")
        st.latex(r"\text{score} = 100 - \sum_{i} w_{\text{class}_i}\cdot p_i \cdot (4 + 0.5\,a_i)")
        st.caption("w = severity weight, p = model confidence, a = box area as % of the photo. "
                   "85+ Good · 65-84 Fair · 40-64 Poor · below 40 Critical.")
        st.plotly_chart(gauge(72), width="stretch")
        st.caption("Example gauge for a road scoring 72.")
