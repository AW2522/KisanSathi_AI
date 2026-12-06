"""User-interface strings in English and Urdu. ``t(key)`` returns the string for the active language."""

from __future__ import annotations

STRINGS = {
    # navigation / shell
    "app_title": {"en": "KisanSathi AI", "ur": "کسان ساتھی AI"},
    "tagline": {"en": "Leaf photo in, diagnosis and voice advice out — in your language.",
                "ur": "پتے کی تصویر دیں، بیماری کی تشخیص اور آواز میں مشورہ پائیں۔"},
    "nav_diagnose": {"en": "Diagnose", "ur": "تشخیص"},
    "nav_performance": {"en": "Model Performance", "ur": "ماڈل کی کارکردگی"},
    "nav_about": {"en": "How It Works", "ur": "یہ کیسے کام کرتا ہے"},
    "language": {"en": "Language", "ur": "زبان"},
    "autoplay": {"en": "Auto-play voice advice", "ur": "آواز خودبخود چلائیں"},
    "show_gradcam": {"en": "Show AI attention map", "ur": "AI کی توجہ کا نقشہ دکھائیں"},
    "model_status": {"en": "Model status", "ur": "ماڈل کی حالت"},
    "model_ready": {"en": "Trained model loaded", "ur": "تربیت یافتہ ماڈل تیار ہے"},
    "model_missing": {"en": "Model not found — run ml/train.py", "ur": "ماڈل موجود نہیں"},
    "supported_crops": {"en": "Supported crops", "ur": "شامل فصلیں"},

    # input
    "step1": {"en": "1 · Add a leaf photo", "ur": "۱ · پتے کی تصویر دیں"},
    "tab_upload": {"en": "Upload", "ur": "اپ لوڈ"},
    "tab_camera": {"en": "Camera", "ur": "کیمرہ"},
    "tab_samples": {"en": "Test images", "ur": "نمونہ تصاویر"},
    "upload_label": {"en": "Upload a JPG or PNG photo of one leaf", "ur": "ایک پتے کی تصویر اپ لوڈ کریں"},
    "camera_label": {"en": "Take a close-up photo of one leaf", "ur": "ایک پتے کی قریب سے تصویر لیں"},
    "samples_help": {"en": "Held-out test images the model never saw during training. The true label is shown so you can check the prediction.",
                     "ur": "یہ وہ تصاویر ہیں جو ماڈل نے تربیت کے دوران کبھی نہیں دیکھیں۔"},
    "sample_source": {"en": "Image source", "ur": "تصویر کا ذریعہ"},
    "src_field": {"en": "Field photos (PlantDoc)", "ur": "کھیت کی تصاویر"},
    "src_lab": {"en": "Lab photos (PlantVillage)", "ur": "لیبارٹری کی تصاویر"},
    "sample_pick": {"en": "Choose a test image", "ur": "نمونہ تصویر منتخب کریں"},
    "true_label": {"en": "True label", "ur": "اصل لیبل"},
    "photo_tips": {"en": "Tips: one leaf, daylight, fill the frame, avoid blur.",
                   "ur": "مشورہ: ایک پتا، دن کی روشنی، پتا پوری تصویر میں ہو، تصویر دھندلی نہ ہو۔"},
    "empty_state": {"en": "Add a leaf photo to start the diagnosis.", "ur": "تشخیص شروع کرنے کے لیے پتے کی تصویر دیں۔"},

    # results
    "step2": {"en": "2 · Diagnosis", "ur": "۲ · تشخیص"},
    "analyzing": {"en": "Analysing leaf…", "ur": "پتے کا جائزہ لیا جا رہا ہے…"},
    "crop": {"en": "Crop", "ur": "فصل"},
    "confidence": {"en": "Confidence", "ur": "اعتماد"},
    "severity": {"en": "Urgency", "ur": "فوری ضرورت"},
    "category": {"en": "Type", "ur": "قسم"},
    "latency": {"en": "Inference time", "ur": "وقت"},
    "top3": {"en": "Other possibilities", "ur": "دیگر امکانات"},
    "uncertain_title": {"en": "Not sure — please retake the photo", "ur": "یقین نہیں — براہ کرم دوبارہ تصویر لیں"},
    "uncertain_body": {"en": "The model's confidence ({conf}) is below the safety threshold ({thr}). The most likely possibilities are listed below, but do not spray based on this result.",
                       "ur": "ماڈل کا اعتماد ({conf}) حفاظتی حد ({thr}) سے کم ہے۔ اس نتیجے پر اسپرے نہ کریں، بہتر تصویر لیں۔"},
    "notleaf_title": {"en": "This does not look like a crop leaf", "ur": "یہ فصل کا پتا نہیں لگتا"},
    "voice": {"en": "Voice advice", "ur": "آواز میں مشورہ"},
    "voice_unavailable": {"en": "Voice is unavailable (no internet and no pre-generated audio). Read the advice below.",
                          "ur": "آواز دستیاب نہیں۔ نیچے دیا گیا مشورہ پڑھیں۔"},
    "treatment": {"en": "Treatment", "ur": "علاج"},
    "prevention": {"en": "Prevention", "ur": "احتیاطی تدابیر"},
    "explain": {"en": "Why this answer?", "ur": "یہ جواب کیوں؟"},
    "gradcam_caption": {"en": "Bright areas are the parts of the leaf the model relied on most (Grad-CAM).",
                        "ur": "روشن حصے وہ ہیں جن پر ماڈل نے سب سے زیادہ توجہ دی۔"},
    "your_photo": {"en": "Your photo", "ur": "آپ کی تصویر"},
    "attention": {"en": "AI attention", "ur": "AI کی توجہ"},
    "history": {"en": "This session's scans", "ur": "اس سیشن کے نتائج"},
    "clear_history": {"en": "Clear", "ur": "صاف کریں"},
    "bad_image": {"en": "Could not read this file as an image. Please upload a JPG or PNG photo.",
                  "ur": "یہ فائل تصویر کے طور پر نہیں کھل سکی۔"},
    "correct": {"en": "Correct", "ur": "درست"},
    "incorrect": {"en": "Incorrect", "ur": "غلط"},
}


def t(key: str, lang: str = "en", **fmt) -> str:
    entry = STRINGS.get(key)
    if entry is None:
        return key
    text = entry.get(lang) or entry["en"]
    return text.format(**fmt) if fmt else text
