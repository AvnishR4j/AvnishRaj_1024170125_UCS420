# Assignment 9 - Vision based Cognitive System (Landing AI)

**Status: partly complete.** The text-understanding and response-policy code runs (see `output.txt`, tested on sample text).
The vision models were **not** trained or evaluated, because the image datasets could not be downloaded here.

To finish in Colab:
1. Part A: `!apt-get install -y tesseract-ocr && pip install pytesseract pillow`, download a medicine-label dataset
   (e.g. from Kaggle/Roboflow), call `read_label_image(path)` then `label_assistant(text)`.
   Or create an object-detection/OCR project in LandingLens and screenshot the result.
2. Part B: `pip install deepface`, call `classify_emotion(path)` then `emotion_policy(...)`, or train a LandingLens
   classification project on FER-2013 and screenshot the result.
3. Add your screenshots/results here before submitting.
