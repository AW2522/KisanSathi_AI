"""Scan a Leaf: photo -> trained model -> traffic-light result, voice advice, treatment, reminder and feedback.
Every scan is saved to the signed-in user's history."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import streamlit as st
from PIL import ImageFilter

from utils import db, farm
from utils.disease_detector import (InvalidImageError, ModelNotAvailableError, gradcam, load_config, predict,
                                    to_pil)
from utils.knowledge import CATEGORY_UR, disclaimer, get_info, voice_script
from utils.session import L, current_user, is_expert, lang
from utils.tts_engine import advisory_audio, synthesize
from utils.ui import bullet_list, esc, level_pill, pct, stepper

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "assets" / "test_samples"
user = current_user()
LANG = lang()
UR = LANG == "ur"
EXPERT = is_expert(user)


# ---------------------------------------------------------------- cached model calls
@st.cache_data(show_spinner=False, max_entries=64)
def run_prediction(image_bytes: bytes) -> dict:
    return asdict(predict(image_bytes, k=3))


@st.cache_data(show_spinner=False, max_entries=32)
def run_gradcam(image_bytes: bytes):
    return gradcam(image_bytes)


@st.cache_data(show_spinner=False)
def load_samples() -> list[dict]:
    index = SAMPLES_DIR / "index.json"
    if not index.exists():
        return []
    items = json.loads(index.read_text(encoding="utf-8"))
    return [s for s in items if (SAMPLES_DIR / s["file"]).exists()]


@st.cache_data(show_spinner=False)
def photo_guide_images():
    """Good / blurry / too-far examples made from one real test photo."""
    samples = [s for s in load_samples() if s["source"] == "lab" and "Tomato___Early_blight" in s["file"]]
    if not samples:
        return None
    good = to_pil((SAMPLES_DIR / samples[0]["file"]).read_bytes()).resize((180, 180))
    blurry = good.filter(ImageFilter.GaussianBlur(6))
    far = good.copy()
    far.paste((214, 205, 190), (0, 0, 180, 180))
    far.paste(good.resize((44, 44)), (68, 68))
    return good, blurry, far


def label_text(label: str) -> str:
    info = get_info(label)
    return info["disease_ur"] if UR else info["disease_en"]


ZOOM_LEVELS = [100, 85, 75, 65]          # % of the photo kept around its centre


def zoom_center(img, keep: float):
    """Crop the centre of the photo so a small leaf fills more of the picture (the model learned from close-ups)."""
    w, h = img.size
    cw, ch = w * keep, h * keep
    return img.crop((round((w - cw) / 2), round((h - ch) / 2), round((w + cw) / 2), round((h + ch) / 2)))


def to_jpeg_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# ---------------------------------------------------------------- header
INSTRUCTIONS = {
    "en": "Step one: take a close photo of one leaf in daylight, so the leaf fills the picture. "
          "Step two: the AI checks the leaf. Step three: read or listen to the treatment.",
    "ur": "پہلا قدم: دن کی روشنی میں ایک پتے کی قریب سے تصویر لیں تاکہ پتا پوری تصویر میں ہو۔ "
          "دوسرا قدم: اے آئی پتے کو جانچتا ہے۔ تیسرا قدم: علاج پڑھیں یا سنیں۔",
}
h1, h2 = st.columns([4, 1.3], vertical_alignment="center")
h1.markdown(f'<div class="ks-greet"><h1>{L("Scan a leaf", "پتا چیک کریں")}</h1>'
            f'<p>{L("Three easy steps. You can listen to every step.", "تین آسان قدم۔ ہر قدم آواز میں سن سکتے ہیں۔")}</p></div>',
            unsafe_allow_html=True)
if h2.button(f"🔊 {L('Listen to instructions', 'ہدایات سنیں')}", width="stretch"):
    audio = synthesize(INSTRUCTIONS[LANG], LANG)
    if audio:
        h2.audio(str(audio), format="audio/mp3", autoplay=True)
    else:
        h2.caption(INSTRUCTIONS[LANG])

steps_slot = st.empty()
col_in, col_out = st.columns([1, 1.3], gap="large")

# ---------------------------------------------------------------- 1. photo
image_bytes, true_label = None, None
zoom_available = False
with col_in:
    with st.container(border=True):
        st.markdown(f"**{L('Your leaf photo', 'آپ کے پتے کی تصویر')}**")
        options = {"camera": f"📷 {L('Camera', 'کیمرہ')}", "upload": f"📁 {L('Upload', 'اپ لوڈ')}",
                   "samples": f"🧪 {L('Try a sample', 'نمونہ تصویر')}"}
        default_mode = st.session_state.pop("scan_mode", None) or "upload"
        mode = st.segmented_control("input", list(options), format_func=options.get, default=default_mode,
                                    label_visibility="collapsed", key="scan_input_mode") or "upload"

        known_fields = db.fields(user["id"])
        default_field = st.session_state.pop("scan_field", None) or (known_fields[0] if known_fields else "Field 1")
        field = st.text_input(L("Field / plot name", "کھیت کا نام"), value=default_field, max_chars=40,
                              help=L("Used to track the same field over time (before / after).",
                                     "ایک ہی کھیت کو وقت کے ساتھ دیکھنے کے لیے"))

        if mode == "upload":
            up = st.file_uploader(L("Upload a JPG or PNG photo of one leaf", "ایک پتے کی تصویر اپ لوڈ کریں"),
                                  type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                image_bytes = up.getvalue()
        elif mode == "camera":
            cam = st.camera_input(L("Take a close-up photo of one leaf", "ایک پتے کی قریب سے تصویر لیں"))
            if cam is not None:
                image_bytes = cam.getvalue()
        else:
            samples = load_samples()
            if not samples:
                st.info(L("No test images found.", "نمونہ تصاویر موجود نہیں"))
            else:
                st.caption(L("Test images the model never saw during training. The true answer is shown so you can check it.",
                             "یہ تصاویر ماڈل نے تربیت میں نہیں دیکھیں۔ اصل جواب دکھایا گیا ہے۔"))
                src = st.radio(L("Image source", "تصویر کا ذریعہ"), ["field", "lab"], horizontal=True,
                               format_func=lambda s: L("Real field photos", "کھیت کی تصاویر") if s == "field"
                               else L("Lab photos", "لیبارٹری کی تصاویر"))
                pool = sorted((s for s in samples if s["source"] == src),
                              key=lambda s: (label_text(s["true_label"]), s["file"]))    # alphabetical, easy to browse
                choice = st.selectbox(L("Choose a test image", "تصویر منتخب کریں"), range(len(pool)),
                                      format_func=lambda i: f"{label_text(pool[i]['true_label'])} · #{i + 1}")
                image_bytes = (SAMPLES_DIR / pool[choice]["file"]).read_bytes()
                true_label = pool[choice]["true_label"]

        if image_bytes:
            try:
                photo = to_pil(image_bytes)
                zoom_available = not true_label          # sample photos are checked exactly as stored
                zoom = st.select_slider(
                    f"🔍 {L('Zoom in on the leaf', 'پتے پر زوم کریں')}", options=ZOOM_LEVELS, value=100,
                    format_func=lambda z: L("Whole photo", "پوری تصویر") if z == 100 else f"{z}%",
                    key="scan_zoom",
                    help=L("If the leaf is small or has a lot of background around it, zoom in so the leaf fills the "
                           "picture. The AI is more sure on close-ups.",
                           "اگر پتا چھوٹا ہے یا اردگرد بہت کچھ ہے تو زوم کریں تاکہ پتا پوری تصویر میں ہو۔")
                ) if zoom_available else 100
                if zoom < 100:
                    photo = zoom_center(photo, zoom / 100)
                    image_bytes = to_jpeg_bytes(photo)
                st.image(photo, width="stretch",
                         caption=f"{L('True answer', 'اصل جواب')}: {label_text(true_label)}" if true_label else None)
            except InvalidImageError:
                st.error(L("Could not read this file as an image. Please use a JPG or PNG photo.",
                           "یہ فائل تصویر کے طور پر نہیں کھل سکی"))
                image_bytes = None

    guide = photo_guide_images()
    with st.container(border=True):
        st.markdown(f"**{L('How to take a good photo', 'اچھی تصویر کیسے لیں')}**")
        if guide:
            g = st.columns(3)
            for c, img, cap in zip(g, guide, [L("✅ One leaf, daylight", "✅ ایک پتا، دن کی روشنی"),
                                              L("❌ Blurry", "❌ دھندلی"), L("❌ Too far away", "❌ بہت دور")]):
                c.image(img, caption=cap, width="stretch")
        else:
            st.caption(L("One leaf, daylight, fill the frame, avoid blur.", "ایک پتا، دن کی روشنی، دھندلی نہ ہو۔"))


# ---------------------------------------------------------------- 2-3. result
def sure_box(conf: float, status: str, thr: float) -> str:
    key = farm.sureness(conf, status)
    n = farm.SURENESS[key][0]
    color = {"very": "#1B4D3E", "fairly": "#9A6400", "not": "#5F6B63"}[key]
    bars = "".join(f'<div style="background:{color if i < n else "#E1E7E2"}"></div>' for i in range(3))
    labels = "".join(f'<span style="{"font-weight:700;color:#16231D" if i == n - 1 else ""}">'
                     f'{esc(farm.sureness_text(k, LANG))}</span>' for i, k in enumerate(["not", "fairly", "very"]))
    detail = (f'<div class="x">{L("Expert detail", "تفصیل")}: {pct(conf)} {L("confidence", "اعتماد")} · '
              f'{L("threshold", "حد")} {pct(thr, 0)}</div>') if EXPERT else ""
    return (f'<div class="ks-sure"><div class="row"><span>{L("How sure is the AI?", "اے آئی کتنا یقینی ہے؟")}</span>'
            f'<b style="color:{color}">{esc(farm.sureness_text(key, LANG))}</b></div><div class="bars">{bars}</div>'
            f'<div class="lbl">{labels}</div>{detail}</div>')


def banner(level: str, title: str, sub: str) -> str:
    col, _, icon, *_ = farm.LEVELS[level]
    legend = "".join(
        f'<span class="{"on" if lv == level else ""}">{farm.LEVELS[lv][2]} {esc(farm.level_text(lv, LANG)[0])} = '
        f'{esc(farm.level_text(lv, LANG)[1])}</span>' for lv in ("ok", "watch", "act"))
    return (f'<div class="ks-banner" style="background:{col}"><span class="i">{icon}</span><div>'
            f'<b>{esc(title)}</b><span class="u">{esc(sub)}</span></div></div><div class="ks-legend">{legend}</div>')


def play_voice(label: str) -> None:
    audio = advisory_audio(label, voice_script(label, LANG), LANG)
    if audio:
        st.markdown(f"**🔊 {L('Listen to the advice', 'مشورہ سنیں')}**")
        st.audio(str(audio), format="audio/mp3", autoplay=st.session_state.get("autoplay", True))
    else:
        st.caption(L("Voice is unavailable right now. Read the advice below.", "آواز دستیاب نہیں۔ نیچے پڑھیں۔"))


current_step = 0
with col_out:
    if not image_bytes:
        st.markdown(f"""<div class="ks-card ks-empty"><div class="big">🍃</div>
            <div>{L("Add a leaf photo on the left to start.", "شروع کرنے کے لیے بائیں طرف تصویر دیں۔")}</div></div>""",
                    unsafe_allow_html=True)
    else:
        try:
            with st.spinner(L("The AI is checking your leaf…", "اے آئی پتے کو جانچ رہا ہے…")):
                pred = run_prediction(image_bytes)
        except ModelNotAvailableError as exc:
            st.error(str(exc))
            pred = None
        except InvalidImageError:
            st.error(L("Could not read this image.", "تصویر نہیں کھل سکی"))
            pred = None

        if pred:
            current_step = 2
            label, conf, status, thr = pred["label"], pred["confidence"], pred["status"], pred["threshold"]
            level = farm.level_for(label, status)
            info = get_info(label)

            # save once per photo + field in this session
            digest = hashlib.sha1(image_bytes).hexdigest()[:16]
            saved = st.session_state.setdefault("saved_scans", {})
            key = f"{digest}|{field.strip()}"
            if key not in saved:
                saved[key] = db.add_scan(
                    user["id"], image_hash=digest, field=field, label=label, confidence=conf, status=status,
                    level=level, thumb=db.make_thumbnail(to_pil(image_bytes)),
                    remind_at=farm.default_reminder(level) if status == "ok" else None)
            scan_id = saved[key]
            scan = db.get_scan(user["id"], scan_id)

            if true_label:
                ok = true_label == label
                st.markdown(f'<span class="ks-chip {"ks-ok" if ok else "ks-bad"}">'
                            f'{"✔ " + L("AI answer matches the true answer", "درست جواب") if ok else "✘ " + L("AI answer does not match", "غلط جواب")}'
                            f'</span>', unsafe_allow_html=True)

            if status == "not_leaf":
                st.markdown(banner("retake", L("This does not look like a crop leaf", "یہ فصل کا پتا نہیں لگتا"),
                                   L("Please take a photo of one leaf", "براہ کرم ایک پتے کی تصویر لیں")) +
                            f'<div class="ks-resbody">{esc(info["summary_ur" if UR else "summary_en"])}'
                            f'{sure_box(conf, "ok", thr) if EXPERT else ""}</div>', unsafe_allow_html=True)
            elif status == "uncertain":
                others = [f"<b>{esc(label_text(l))}</b>" for l, p in pred["top_k"][1:]
                          if p >= 0.05 and l != load_config().get("not_a_leaf_label", "Not_a_leaf")]
                others_html = (f'<div style="margin-top:.3rem;font-size:.9rem;color:#4F5D55">'
                               f'{L("Other possibilities", "دوسرے امکانات")}: {" · ".join(others)}</div>') if others else ""
                tip = (L("Tip: use <b>Zoom in on the leaf</b> on the left so the leaf fills the picture, or take a closer "
                         "photo of one leaf in daylight. The AI is more sure on close-ups.",
                         "مشورہ: بائیں طرف <b>پتے پر زوم کریں</b> استعمال کریں تاکہ پتا پوری تصویر میں ہو، یا دن کی روشنی "
                         "میں ایک پتے کی قریب سے تصویر لیں۔") if zoom_available else
                       L("Tip: take a closer photo of one leaf in daylight, so the leaf fills the picture.",
                         "مشورہ: دن کی روشنی میں ایک پتے کی قریب سے تصویر لیں۔"))
                st.markdown(banner("retake", L("Not sure — please take a clearer photo", "یقین نہیں — صاف تصویر لیں"),
                                   L("Do not spray based on this result", "اس نتیجے پر اسپرے نہ کریں")) +
                            f'<div class="ks-resbody"><div style="font-size:.9rem;color:#4F5D55">'
                            f'{L("Most likely", "زیادہ امکان")}</div>'
                            f'<div class="ks-result-title" style="font-size:1.35rem">{esc(label_text(label))}</div>'
                            f'{others_html}{sure_box(conf, status, thr)}'
                            f'<div class="ks-note" style="margin-top:.7rem">💡 {tip}</div></div>',
                            unsafe_allow_html=True)
            else:
                name, todo = farm.level_text(level, LANG)
                title = f"{name}: {todo}" if level != "ok" else L("Healthy leaf — no action needed", "صحت مند پتا — کسی علاج کی ضرورت نہیں")
                other_lang = farm.level_text(level, "en" if UR else "ur")
                cat = CATEGORY_UR.get(info["category"], info["category"]) if UR else info["category"]
                main_title = (f'<div class="ks-urdu-title">{esc(info["disease_ur"])}</div>'
                              f'<div class="ks-result-sub">{esc(info["disease_en"])}</div>') if UR else (
                    f'<div class="ks-result-title">{esc(info["disease_en"])}</div>'
                    f'<div class="ks-urdu" style="text-align:left;color:#1B4D3E">{esc(info["disease_ur"])}</div>')
                alts = [f"<b>{esc(label_text(l))}</b>" for l, p in pred["top_k"][1:] if p >= 0.02]
                alt_html = (f'<div style="margin-top:.6rem;font-size:.85rem;color:#4F5D55">'
                            f'{L("Could also be", "یہ بھی ہو سکتا ہے")}: {" · ".join(alts)}</div>') if alts else ""
                latency = (f'<div class="ks-muted" style="margin-top:.4rem;font-size:.75rem">⏱ {pred["latency_s"] * 1000:.0f} ms · CPU</div>'
                           if EXPERT else "")
                st.markdown(banner(level, title, f"{other_lang[0]} — {other_lang[1]}") +
                            f'<div class="ks-resbody"><span class="ks-chip">🌱 {esc(info["crop_ur" if UR else "crop_en"])}</span>'
                            f'<span class="ks-chip">🧬 {esc(cat)}</span>{main_title}'
                            f'<div class="{"ks-urdu" if UR else ""}" style="margin-top:.3rem">{esc(info["summary_ur" if UR else "summary_en"])}</div>'
                            f'{sure_box(conf, status, thr)}{alt_html}{latency}</div>', unsafe_allow_html=True)

                # before / after for this field
                trend = farm.trend(db.previous_scan(user["id"], scan["field"], scan_id), scan)
                if trend:
                    prev = db.previous_scan(user["id"], scan["field"], scan_id)
                    icon, en, ur = {"better": ("📈", "is getting better", "بہتر ہو رہا ہے"),
                                    "worse": ("📉", "is getting worse", "خراب ہو رہا ہے"),
                                    "same": ("➖", "has not changed", "ویسا ہی ہے")}[trend]
                    st.markdown(f'<div class="ks-trend"><span style="font-size:1.5rem">{icon}</span><div>'
                                f'<b>{esc(scan["field"])} {L(en, ur)}</b><div style="font-size:.85rem;color:#4F5D55">'
                                f'{prev["created_at"]:%d %b}: {level_pill(prev["level"], LANG)} → '
                                f'{L("now", "اب")}: {level_pill(level, LANG)}</div></div></div>', unsafe_allow_html=True)

                play_voice(label)

                tab_names = [f"💊 {L('What to do', 'کیا کریں')}"]
                if info["prevention_en"]:
                    tab_names.append(f"🛡️ {L('Prevent it next time', 'آئندہ بچاؤ')}")
                if st.session_state.get("show_gradcam", True):
                    tab_names.append(f"🔬 {L('Why did the AI say this?', 'اے آئی نے یہ کیوں کہا؟')}")
                tabs = st.tabs(tab_names)
                with tabs[0]:
                    st.markdown(bullet_list(info["treatment_ur" if UR else "treatment_en"], rtl=UR), unsafe_allow_html=True)
                if info["prevention_en"]:
                    with tabs[1]:
                        st.markdown(bullet_list(info["prevention_ur" if UR else "prevention_en"], rtl=UR),
                                    unsafe_allow_html=True)
                if st.session_state.get("show_gradcam", True):
                    with tabs[-1]:
                        c1, c2 = st.columns(2)
                        c1.image(to_pil(image_bytes), caption=L("Your photo", "آپ کی تصویر"), width="stretch")
                        with st.spinner("Grad-CAM…"):
                            c2.image(run_gradcam(image_bytes), caption=L("Where the AI looked", "اے آئی نے کہاں دیکھا"),
                                     width="stretch")
                        cfg = load_config()
                        st.caption(L("Bright areas are the parts of the leaf the model relied on most (Grad-CAM).",
                                     "روشن حصے وہ ہیں جن پر ماڈل نے سب سے زیادہ توجہ دی۔")
                                   + f" · {cfg['img_size']}×{cfg['img_size']}")

                if level in farm.REMIND_DAYS:
                    days = farm.REMIND_DAYS[level]
                    want = st.toggle(L(f"Remind me to {'re-spray' if level == 'act' else 're-check'} in {days} days",
                                       f"{days} دن بعد {'دوبارہ اسپرے' if level == 'act' else 'دوبارہ چیک'} کی یاد دہانی"),
                                     value=scan["remind_at"] is not None, key=f"remind_{scan_id}",
                                     help=L("It appears under the bell and in Today's tasks.", "یہ گھنٹی اور آج کے کاموں میں نظر آئے گی"))
                    if want != (scan["remind_at"] is not None):
                        db.set_reminder(user["id"], scan_id, farm.default_reminder(level) if want else None)

            # feedback
            with st.container(border=True):
                fb = st.columns([2.2, 1, 1, 1.2], vertical_alignment="center")
                fb[0].markdown(f"**{L('Was this result correct?', 'کیا یہ نتیجہ درست تھا؟')}**")
                current = scan["feedback"]
                for col, value, text in [(fb[1], "yes", L("👍 Yes", "👍 ہاں")), (fb[2], "no", L("👎 No", "👎 نہیں")),
                                         (fb[3], "unsure", L("Not sure", "معلوم نہیں"))]:
                    if col.button(text, key=f"fb_{value}_{scan_id}", width="stretch",
                                  type="primary" if current == value else "secondary"):
                        db.set_feedback(user["id"], scan_id, value)
                        st.rerun()
                if current:
                    st.caption(L("Thank you! Your answer helps us improve the model.",
                                 "شکریہ! آپ کا جواب ماڈل بہتر بنانے میں مدد دیتا ہے۔"))
            st.caption(f"ⓘ {disclaimer(LANG)}")

steps_slot.markdown(stepper([(L("Photo", "تصویر"), L("One leaf, daylight", "ایک پتا")),
                             (L("AI check", "اے آئی جانچ"), L("About 1 second", "تقریباً ایک سیکنڈ")),
                             (L("Treatment", "علاج"), L("Read or listen", "پڑھیں یا سنیں"))],
                            current_step if image_bytes else 0), unsafe_allow_html=True)
