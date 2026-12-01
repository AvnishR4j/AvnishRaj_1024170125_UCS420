"""
UCS420 Cognitive Computing - Assignment 9: Vision based Cognitive System
Name: Avnish Raj   Roll No: 1024170125

Two assistants:
  Part A  Medicine-label reading assistant   (image -> OCR -> text parsing -> safety rules -> spoken/printed answer)
  Part B  Emotion-aware assistant            (face image -> expression classifier -> response policy)

HONEST STATUS
  * The text-understanding and response-policy layers (parse_label, label_assistant, emotion_policy) are
    fully runnable and are tested below on sample text.
  * The two vision steps need an image dataset / model that could not be downloaded in the environment where this was
    written, so they were NOT trained or evaluated here:
        - read_label_image()  needs Tesseract OCR (or a LandingLens OCR/detection project) and bottle photos
        - classify_emotion()  needs a trained facial-expression model (e.g. FER-2013 CNN, or DeepFace / a LandingLens
                              classification project)
    Run them in Colab with the commands in the README and paste your own screenshots/results into the report.
"""
import re

# ------------------------------------------------------------------ Part A
def read_label_image(path):
    """Step 1 (vision): OCR a medicine-bottle photo. Needs: !apt-get install tesseract-ocr; pip install pytesseract pillow"""
    from PIL import Image, ImageOps
    import pytesseract
    img = ImageOps.autocontrast(ImageOps.grayscale(Image.open(path)))
    return pytesseract.image_to_string(img)


FIELDS = {
    "name": r"(?:medicine|drug|name|product)\s*[:\-]\s*(.+)",
    "strength": r"(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu))\b",
    "dose": r"(?:dose|dosage|directions?|take)\s*[:\-]?\s*(.+)",
    "expiry": r"(?:exp(?:iry)?\.?(?: date)?|use before)\s*[:\-]?\s*([A-Za-z]{3}[\s./-]*\d{2,4}|\d{1,2}[/.-]\d{2,4})",
    "storage": r"(?:store|storage)\s*[:\-]?\s*(.+)",
    "warning": r"(?:warning|caution|do not)\s*[:\-]?\s*(.+)",
}


def parse_label(text):
    out = {}
    for key, pat in FIELDS.items():
        m = re.search(pat, text, flags=re.I)
        out[key] = m.group(1).strip() if m else None
    return out


def expiry_status(expiry, today=(2026, 12)):
    if not expiry:
        return "unknown"
    m = re.search(r"(\d{1,2})\s*[/.-]\s*(\d{2,4})", expiry)
    months = {m_: i + 1 for i, m_ in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
    if m:
        mon, yr = int(m.group(1)), int(m.group(2))
    else:
        m2 = re.match(r"([A-Za-z]{3})\D*(\d{2,4})", expiry)
        if not m2:
            return "unknown"
        mon, yr = months.get(m2.group(1).lower(), 0), int(m2.group(2))
    yr = yr + 2000 if yr < 100 else yr
    return "EXPIRED" if (yr, mon) < today else "in date"


def label_assistant(text):
    f = parse_label(text)
    lines = ["Medicine label summary:"]
    for k in ("name", "strength", "dose", "expiry", "storage", "warning"):
        lines.append(f"  - {k}: {f[k] or 'not found'}")
    st = expiry_status(f["expiry"])
    if st == "EXPIRED":
        lines.append("ALERT: this medicine appears to be expired - do not use it; ask a pharmacist.")
    elif st == "unknown":
        lines.append("Note: expiry date could not be read - please check the bottle yourself.")
    lines.append("This is a reading aid only; follow your doctor's or pharmacist's instructions.")
    return "\n".join(lines)


# ------------------------------------------------------------------ Part B
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def classify_emotion(path):
    """Step 1 (vision): face image -> (emotion, confidence). Needs: pip install deepface  (or your trained CNN / LandingLens model)"""
    from deepface import DeepFace
    r = DeepFace.analyze(img_path=path, actions=["emotion"], enforce_detection=False)[0]
    emo = r["dominant_emotion"]
    return emo, r["emotion"][emo] / 100.0


POLICY = {
    "happy": "You look cheerful! Want to keep the momentum going with your next task?",
    "sad": "You seem a bit low. Would you like a short break, some calming music, or to talk to someone you trust?",
    "angry": "You seem frustrated. Let's pause for a few slow breaths before continuing.",
    "fear": "You seem worried. I can break the task into smaller steps to make it feel easier.",
    "surprise": "Something surprised you! Do you want me to explain what happened?",
    "disgust": "Something seems off. Tell me what is bothering you and I will try to help.",
    "neutral": "How can I help you today?",
}


def emotion_policy(emotion, confidence):
    if confidence < 0.5:
        return "I'm not sure how you're feeling - could you tell me?"
    return POLICY.get(emotion, POLICY["neutral"])


if __name__ == "__main__":
    sample = """Medicine: Paracetamol Tablets IP
500 mg
Directions: Take 1 tablet every 6 hours if needed. Max 4 tablets in 24 hours.
Exp: 08/2026
Store below 25 C in a dry place.
Warning: Do not exceed the stated dose."""
    print("=== Part A: parsing sample OCR text (not a real photo) ===")
    print(label_assistant(sample))
    print("\n=== Part B: response policy on sample classifier outputs ===")
    for e, c in [("sad", 0.82), ("happy", 0.9), ("fear", 0.3)]:
        print(f"{e} ({c}): {emotion_policy(e, c)}")
