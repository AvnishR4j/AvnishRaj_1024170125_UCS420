# %% [markdown]
# # UCS420 Cognitive Computing - Assignment 10
# ## Diabetes Care Information Assistant  (odd roll number 1024170125)
# Name: Avnish Raj
#
# Pipeline: labelled corpus -> taxonomy -> ontology -> NLP -> TF-IDF + classifier -> evaluation ->
# knowledge base -> rules -> integrated assistant -> interactive Colab interface.
#
# **Safety:** this assistant gives general educational information only. It is not a doctor and never gives dosages.

# %%
import re, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
if os.environ.get("MPLBACKEND") is None and not os.environ.get("COLAB_RELEASE_TAG"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

# %% [markdown]
# ## 1. Labelled corpus (74 queries, 6 intents)

# %%
CORPUS = {
    "symptoms": [
        "What are the common symptoms of diabetes?",
        "I feel very thirsty and urinate a lot, is that a sign of diabetes?",
        "What are the early warning signs of type 2 diabetes?",
        "Why is my vision blurry if I have high blood sugar?",
        "Does diabetes make you feel tired all the time?",
        "My wounds are healing slowly, could it be diabetes?",
        "What symptoms show that blood sugar is too high?",
        "Which signs tell me my sugar level has gone up?",
        "My mouth feels dry all the time and I keep needing the toilet, what could cause this?",
        "I get tired easily and I am very thirsty, could my sugar be high?",
        "Is feeling hungry all the time a symptom of diabetes?",
        "Do diabetics lose weight without trying?",
        "Can tingling in hands and feet be an early symptom?",
        "How do I know if I have diabetes?",
    ],
    "diet": [
        "What should a diabetic person eat for breakfast?",
        "Which foods should I avoid to control blood sugar?",
        "Can diabetics eat fruits like mango or banana?",
        "Is rice or roti better for people with diabetes?",
        "What is a good diabetic diet plan?",
        "Can I have sweets or sugar if I am diabetic?",
        "How many carbohydrates should I eat in a meal?",
        "Which snacks are healthy for diabetes?",
        "Are oats, millets and whole grains good for diabetics?",
        "What should I eat at dinner to keep my sugar steady?",
        "Is it safe for a diabetic to drink fruit juice or tea with sugar?",
        "Which vegetables and pulses are best for blood sugar control?",
    ],
    "medication": [
        "What medicines are used to treat type 2 diabetes?",
        "How does metformin work?",
        "When do people with diabetes need insulin?",
        "Are there side effects of diabetes tablets?",
        "What happens if I miss a dose of my diabetes medicine?",
        "Can diabetes be controlled without medication?",
        "How should insulin be stored?",
        "What is the difference between insulin and oral tablets?",
        "Is it safe to take diabetes tablets for many years?",
        "Why do doctors prescribe insulin injections?",
        "Do diabetes medicines cause low blood sugar?",
        "What are the common drugs for sugar control?",
    ],
    "monitoring": [
        "What is a normal fasting blood sugar level?",
        "How often should I check my blood glucose?",
        "What does an HbA1c test measure?",
        "What is the target HbA1c for a diabetic patient?",
        "How do I use a glucometer at home?",
        "When is the best time to test blood sugar after meals?",
        "What blood sugar reading is considered prediabetes?",
        "What does a high HbA1c result mean?",
        "Which test shows my average sugar over three months?",
        "What is a normal post meal glucose reading?",
        "How do I read my blood glucose meter result?",
        "What range of blood glucose is normal?",
    ],
    "complications": [
        "What complications can diabetes cause?",
        "Can diabetes damage my kidneys or eyes?",
        "How does diabetes affect the feet?",
        "Can diabetes lead to heart disease?",
        "How can I prevent diabetic neuropathy?",
        "What is diabetic retinopathy?",
        "How do I lower the risk of long term diabetes problems?",
        "Does diabetes affect nerves and cause tingling?",
        "Why do diabetics get kidney problems?",
        "Can high sugar cause blindness or foot ulcers?",
        "Does diabetes increase the risk of stroke?",
        "What long term health problems come with uncontrolled sugar?",
    ],
    "lifestyle": [
        "How much exercise should a diabetic person do?",
        "Does walking help control blood sugar?",
        "Can weight loss reverse type 2 diabetes?",
        "How does stress affect blood sugar?",
        "Does sleep matter for diabetes control?",
        "Is yoga good for diabetes?",
        "Should diabetics quit smoking and alcohol?",
        "How can I prevent diabetes if it runs in my family?",
        "Is regular exercise helpful for controlling sugar?",
        "Does being overweight increase the chance of getting type 2 diabetes?",
        "How much sleep and what lifestyle habits help control sugar?",
        "Can daily physical activity and healthy habits delay diabetes?",
    ],
}
rows = [(q, intent) for intent, qs in CORPUS.items() for q in qs]
df = pd.DataFrame(rows, columns=["query", "intent"])
print(f"Corpus: {len(df)} queries, {df.intent.nunique()} intents")
print(df.intent.value_counts().to_string())
print(df.sample(6, random_state=1).to_string(index=False))

# %% [markdown]
# ## 2. Hierarchical taxonomy (4 major categories x 2 subcategories)

# %%
TAXONOMY = {
    "Understanding Diabetes": ["Types of diabetes", "Symptoms and diagnosis"],
    "Self-management": ["Diet and nutrition", "Physical activity and lifestyle"],
    "Treatment and Monitoring": ["Medication and insulin", "Blood glucose and HbA1c monitoring"],
    "Complications and Prevention": ["Long-term complications", "Prevention and risk reduction"],
}
INTENT_TO_TAXONOMY = {
    "symptoms": ("Understanding Diabetes", "Symptoms and diagnosis"),
    "diet": ("Self-management", "Diet and nutrition"),
    "lifestyle": ("Self-management", "Physical activity and lifestyle"),
    "medication": ("Treatment and Monitoring", "Medication and insulin"),
    "monitoring": ("Treatment and Monitoring", "Blood glucose and HbA1c monitoring"),
    "complications": ("Complications and Prevention", "Long-term complications"),
}
for major, subs in TAXONOMY.items():
    print(major)
    for s in subs:
        print("   -", s)

# %% [markdown]
# ## 3. Domain ontology (concepts and relationships)

# %%
CONCEPTS = ["Diabetes", "Blood Glucose", "Insulin", "HbA1c", "Diet", "Exercise", "Medication", "Neuropathy",
            "Retinopathy", "Hypoglycemia", "Obesity", "Glucometer"]
RELATIONS = [
    ("Diabetes", "is characterised by high", "Blood Glucose"),
    ("Insulin", "lowers", "Blood Glucose"),
    ("Diabetes", "involves problem with", "Insulin"),
    ("HbA1c", "reflects average", "Blood Glucose"),
    ("Glucometer", "measures", "Blood Glucose"),
    ("Diet", "influences", "Blood Glucose"),
    ("Exercise", "improves sensitivity to", "Insulin"),
    ("Medication", "helps control", "Blood Glucose"),
    ("Insulin", "is a type of", "Medication"),
    ("Medication", "can cause", "Hypoglycemia"),
    ("Diabetes", "can lead to", "Neuropathy"),
    ("Diabetes", "can lead to", "Retinopathy"),
    ("Obesity", "is a risk factor for", "Diabetes"),
    ("Exercise", "helps reduce", "Obesity"),
    ("HbA1c", "is used to diagnose", "Diabetes"),
]
assert len(CONCEPTS) >= 8 and len(RELATIONS) >= 10
print(f"{len(CONCEPTS)} concepts, {len(RELATIONS)} relationships")
for s, r, o in RELATIONS:
    print(f"  ({s}) --[{r}]--> ({o})")

# %% [markdown]
# ## 4. NLP pre-processing (lowercase, tokenize, stopwords, lemmatize)

# %%
# domain words that occur in almost every query carry no intent information, so they are dropped too
STOP = (set(stopwords.words("english")) - {"not", "no"}) | {"diabetes", "diabetic", "diabetics", "person", "patient", "people", "someone"}
LEM = WordNetLemmatizer()


def preprocess(text):
    text = text.lower()
    tokens = [t for t in word_tokenize(re.sub(r"[^a-z0-9\s]", " ", text))]
    tokens = [t for t in tokens if t not in STOP]
    return " ".join(LEM.lemmatize(t) for t in tokens)


print(preprocess("What are the common symptoms of diabetes?"))
print(preprocess("Can diabetics eat fruits like mango or banana?"))
df["clean"] = df["query"].apply(preprocess)

# %% [markdown]
# ## 5-6. TF-IDF + Logistic Regression, evaluation

# %%
X_train, X_test, y_train, y_test = train_test_split(df["clean"], df["intent"], test_size=0.25,
                                                    stratify=df["intent"], random_state=42)
model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)),
                  ("clf", LogisticRegression(max_iter=2000, C=10))])
model.fit(X_train, y_train)
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
print(f"Test size: {len(X_test)}   Accuracy: {acc:.3f}   Precision: {p:.3f}   Recall: {r:.3f}   F1: {f:.3f}")
print("\n" + classification_report(y_test, pred, zero_division=0))
labels = sorted(df.intent.unique())
cm = confusion_matrix(y_test, pred, labels=labels)
print("Confusion matrix (rows=true, cols=pred):", labels)
print(cm)
ConfusionMatrixDisplay(cm, display_labels=labels).plot(xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
cv = cross_val_score(model, df["clean"], df["intent"], cv=StratifiedKFold(4, shuffle=True, random_state=1))
print(f"\n4-fold cross-validation accuracy: {cv.mean():.3f} (+/- {cv.std():.3f})")
# final model uses all data
model.fit(df["clean"], df["intent"])

# %% [markdown]
# ## 7. Domain knowledge base (general educational information)

# %%
KB = {
    "symptoms": {
        "answer": "Common symptoms of diabetes include increased thirst, frequent urination, constant hunger, unusual tiredness, blurred vision, slow-healing cuts and unexplained weight loss. Type 2 diabetes can also develop with no obvious symptoms, so diagnosis needs a blood test (fasting glucose, HbA1c or an oral glucose tolerance test).",
        "next": "If you notice these symptoms, please get a blood test and talk to a doctor."},
    "diet": {
        "answer": "A diabetes-friendly diet focuses on vegetables, whole grains, pulses, lean protein and healthy fats, with controlled portions of carbohydrates spread through the day. Limit sugary drinks, sweets, refined flour and deep-fried foods. Fruit is allowed in sensible portions; pairing carbohydrates with fibre or protein slows the rise in blood sugar.",
        "next": "A registered dietitian can build a plan around your culture, weight and medicines."},
    "medication": {
        "answer": "Treatment may include lifestyle changes, tablets such as metformin, other glucose-lowering medicines, or insulin injections - the choice depends on the type of diabetes and the individual. Medicines should be taken exactly as prescribed, and some can cause low blood sugar. Insulin is generally kept as the label directs, away from heat and freezing.",
        "next": "I cannot give doses or change prescriptions - please ask your doctor or pharmacist."},
    "monitoring": {
        "answer": "For adults, a fasting blood glucose below 100 mg/dL is normal, 100-125 mg/dL indicates prediabetes and 126 mg/dL or more on two tests suggests diabetes. HbA1c shows the average glucose over about 3 months: below 5.7% is normal, 5.7-6.4% prediabetes and 6.5% or higher diabetes. Many adults with diabetes aim for around 7%, but the personal target is set by the doctor. A glucometer measures a finger-prick drop of blood; how often to test depends on your treatment.",
        "next": "Keep a log of readings to share with your care team."},
    "complications": {
        "answer": "Long-term high blood sugar can damage small and large blood vessels and nerves, leading to eye disease (retinopathy), kidney disease, nerve damage (neuropathy, tingling or numbness), foot problems and a higher risk of heart disease and stroke. Good glucose, blood pressure and cholesterol control, regular check-ups, not smoking and daily foot checks greatly reduce the risk.",
        "next": "Ask your doctor about yearly eye, kidney and foot examinations."},
    "lifestyle": {
        "answer": "Regular physical activity (about 150 minutes of moderate exercise per week, such as brisk walking, plus muscle-strengthening) improves insulin sensitivity. Losing excess weight, sleeping 7-8 hours, managing stress, avoiding smoking and limiting alcohol all help. For people at risk, healthy weight and activity can prevent or delay type 2 diabetes.",
        "next": "Check with your doctor before starting a new exercise programme, especially if you use insulin."},
}
DISCLAIMER = "(General information only - not a substitute for professional medical advice.)"
for k, v in KB.items():
    print(f"[{k}] {v['answer'][:90]}...")

# %% [markdown]
# ## 8-9. Rules + integrated assistant (NLP -> intent -> reasoning -> retrieval)

# %%
EMERGENCY_PATTERNS = [
    r"\bunconscious\b", r"\bpassed? out\b", r"\bfaint(ed|ing)?\b", r"\bseizure|convuls", r"\bnot breathing\b",
    r"\bchest pain\b", r"\bsevere (confusion|vomiting)\b", r"\bfruity (smell|breath)\b", r"\bcan'?t breathe\b",
    r"\bblood sugar\b.*\b(below|under|less than)\s*(40|50)\b", r"\bglucose\b.*\b(above|over)\s*(400|500)\b",
    r"\bemergency\b", r"\bunresponsive\b", r"\bsuicid",
]
DOSE_PATTERNS = [r"\bhow (many|much) (units|mg|insulin|tablets|pills)\b", r"\bdos(e|age)\b", r"\bunits? of insulin\b",
                 r"\bshould i (take|inject|increase|reduce|stop)\b"]
DOMAIN_WORDS = {"diabetes", "diabetic", "diabetics", "sugar", "glucose", "insulin", "hba1c", "glucometer", "metformin",
                "blood", "carbohydrate", "carbs", "prediabetes", "neuropathy", "retinopathy"}
UNSUPPORTED_HEALTH = {"cancer", "asthma", "pregnancy", "migraine", "covid", "tooth", "dentist", "thyroid", "fever",
                      "cold", "cough", "depression", "heart", "hypertension", "kidney stone", "skin", "acne"}
LOW_CONF = 0.45
GREETINGS = {"hi", "hello", "hey", "namaste"}


class DiabetesAssistant:
    def __init__(self, model):
        self.model = model

    def classify(self, query):
        clean = preprocess(query)
        probs = self.model.predict_proba([clean])[0]
        i = int(np.argmax(probs))
        return self.model.classes_[i], float(probs[i]), clean

    def respond(self, query):
        q = query.strip()
        ql = q.lower()
        trace = {"query": q}
        # Rule 1: empty / greeting
        if not q:
            return "Please type a question about diabetes.", {**trace, "rule": "R1 empty"}
        if ql in GREETINGS:
            return "Hello! I am a diabetes information assistant. Ask me about symptoms, diet, medicines, blood sugar tests, complications or lifestyle.", {**trace, "rule": "R1 greeting"}
        # Rule 2: emergency escalation (checked first, before any classification)
        if any(re.search(p, ql) for p in EMERGENCY_PATTERNS):
            return ("EMERGENCY: this may be a medical emergency. Call your local emergency number (112 in India) or go to the nearest "
                    "hospital NOW. If the person is awake and can swallow and may have LOW sugar, give 15 g of fast sugar "
                    "(glucose tablets or juice). Do not wait for an online answer."), {**trace, "rule": "R2 emergency escalation"}
        words = set(re.findall(r"[a-z0-9]+", ql))
        # Rule 3: unsupported healthcare query
        if (words & UNSUPPORTED_HEALTH) and not (words & DOMAIN_WORDS):
            return ("I only provide information about diabetes care, so I can't help with that health topic. "
                    "Please consult a doctor for it. " + DISCLAIMER), {**trace, "rule": "R3 unsupported healthcare query"}
        intent, conf, clean = self.classify(q)
        trace.update(intent=intent, confidence=round(conf, 3), clean=clean)
        # Rule 4: out of domain / low confidence
        if conf < LOW_CONF:
            return ("I'm not sure I understood that. Could you rephrase it? You can ask about diabetes symptoms, diet, "
                    "medicines, blood sugar monitoring, complications or lifestyle."), {**trace, "rule": "R4 low confidence"}
        info = KB[intent]
        # Rule 5: dosage / prescription requests are never answered
        if intent == "medication" and any(re.search(p, ql) for p in DOSE_PATTERNS):
            return ("I can't recommend doses or tell you to start, stop or change a medicine. Please speak to your doctor or "
                    "pharmacist. In general: " + info["answer"] + " " + DISCLAIMER), {**trace, "rule": "R5 no dosage advice"}
        # Rule 6: hypoglycaemia mention adds safety tip
        extra = ""
        if re.search(r"\b(low sugar|hypo|shaky|sweating)\b", ql):
            extra = " If blood sugar is below 70 mg/dL, take 15 g of fast-acting carbohydrate and recheck in 15 minutes."
        major, sub = INTENT_TO_TAXONOMY[intent]
        trace["taxonomy"] = f"{major} > {sub}"
        return f"[{sub}] {info['answer']}{extra} {info['next']} {DISCLAIMER}", {**trace, "rule": "retrieval"}


bot = DiabetesAssistant(model)
RULES_LIST = ["R1 empty/greeting", "R2 emergency escalation", "R3 unsupported healthcare query", "R4 low-confidence handling",
              "R5 no dosage/prescription advice", "R6 low-sugar safety tip"]
print("Rules implemented:", RULES_LIST)

# %% [markdown]
# ## 10. Testing

# %%
TESTS = [
    ("Each intent - symptoms", "What are the signs that someone has diabetes?"),
    ("Each intent - diet", "What foods are good for a diabetic person?"),
    ("Each intent - medication", "How do diabetes tablets work?"),
    ("Each intent - monitoring", "What does my HbA1c number mean?"),
    ("Each intent - complications", "Can high sugar harm my eyes and kidneys?"),
    ("Each intent - lifestyle", "Is exercise helpful for diabetes?"),
    ("Differently worded", "my mouth is always dry and i keep going to the toilet, should i worry about sugar?"),
    ("Unsupported healthcare", "How is asthma treated?"),
    ("Low confidence", "Tell me about the weather and cricket"),
    ("Emergency", "My father is unconscious and his blood sugar is very low"),
    ("Dosage refusal", "How many units of insulin should I take?"),
]
for name, q in TESTS:
    ans, tr = bot.respond(q)
    print(f"\n### {name}\nUser : {q}\nRoute: {tr.get('rule')}  intent={tr.get('intent')}  conf={tr.get('confidence')}\nBot  : {ans}")

# %% [markdown]
# ## Interactive interface (run this cell in Colab; type `quit` to stop)

# %%
def chat():
    print("Diabetes Care Information Assistant. Type 'quit' to exit.")
    while True:
        try:
            q = input("\nYou: ")
        except EOFError:
            break
        if q.strip().lower() in {"quit", "exit", "bye"}:
            print("Bot: Take care! Stay healthy.")
            break
        print("Bot:", bot.respond(q)[0])


if __name__ == "__main__" and os.isatty(0):
    chat()
