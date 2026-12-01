"""
UCS420 Cognitive Computing - Assignment (NLP using Python-II)
Feature extraction from text, sentiment analysis and text generation
Name: Avnish Raj   Roll No: 1024170125
Run: python assignment_8_nlp_ii.py
"""
import os, re, string
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOP = set(stopwords.words("english"))


def banner(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


# ---------------------------------------------------------------- Q1
banner("Q1. Text pre-processing of my own paragraph (topic: cricket)")
paragraph = ("Cricket is more than a game in India; it is a shared emotion that brings millions of people together. "
             "I started playing cricket in my neighbourhood lane with a tennis ball and a broken bat. "
             "Watching the IPL final with friends is my favourite way to spend a summer evening. "
             "Batsmen need patience, while bowlers need discipline and clever planning. "
             "Fielding wins matches, because a single dropped catch can change the whole result. "
             "Even after a tough defeat, the spirit of the game teaches us to stay positive and try again.")
print(paragraph)

lower_clean = re.sub(r"[^\w\s]", "", paragraph.lower())
print("\n1. Lowercase + punctuation removed (re):\n", lower_clean)

sentences = sent_tokenize(paragraph)
words = word_tokenize(paragraph)
print(f"\n2. Sentences ({len(sentences)}):")
for i, s in enumerate(sentences, 1):
    print(f"   {i}. {s}")
print(f"   Words via word_tokenize ({len(words)}):", words)

split_words = paragraph.split()
nltk_words = word_tokenize(paragraph)
print("\n3. split() vs word_tokenize()")
print(f"   split()         -> {len(split_words)} tokens, e.g. {split_words[:8]}")
print(f"   word_tokenize() -> {len(nltk_words)} tokens, e.g. {nltk_words[:8]}")
print("   Difference: split() only cuts on whitespace, so punctuation stays glued to words "
      "('India;', 'together.'); word_tokenize() separates punctuation into its own tokens "
      "(and also splits contractions).")
print("   Tokens only in split():", sorted(set(split_words) - set(nltk_words))[:8])

clean_tokens = lower_clean.split()
no_stop = [w for w in clean_tokens if w not in STOP]
print(f"\n4. After stopword removal ({len(no_stop)} of {len(clean_tokens)} words kept):\n  ", no_stop)

freq = Counter(no_stop)
print("\n5. Word frequency distribution (excluding stopwords), top 10:")
for w, c in freq.most_common(10):
    print(f"   {w:12s} {c}")
top = freq.most_common(10)
plt.figure(figsize=(7, 4))
plt.bar([w for w, _ in top], [c for _, c in top])
plt.xticks(rotation=45, ha="right")
plt.title("Word frequency (stopwords removed)")
plt.tight_layout()
plt.savefig("q1_word_frequency.png", dpi=120)
plt.close()

# ---------------------------------------------------------------- Q2
banner("Q2. Stemming vs lemmatization (same paragraph)")
alpha = re.findall(r"[A-Za-z]+", paragraph)
print("1. Alphabet-only words (re.findall):", alpha)
alpha_ns = [w.lower() for w in alpha if w.lower() not in STOP]
print("\n2. After stopword removal:", alpha_ns)
ps, wl = PorterStemmer(), WordNetLemmatizer()
stemmed = [ps.stem(w) for w in alpha_ns]
lemmas = [wl.lemmatize(w) for w in alpha_ns]
lemmas_v = [wl.lemmatize(w, pos="v") for w in alpha_ns]
print("\n3. Porter stems   :", stemmed)
print("4. Lemmas (noun)  :", lemmas)
print("   Lemmas (verb)  :", lemmas_v)
print("\n5. Words where stem and lemma differ:")
print(f"   {'word':14s}{'stem':14s}{'lemma(n)':14s}{'lemma(v)':14s}")
seen = set()
for w, s, l, lv in zip(alpha_ns, stemmed, lemmas, lemmas_v):
    if (w not in seen) and len({s, l, lv}) > 1:
        seen.add(w)
        print(f"   {w:14s}{s:14s}{l:14s}{lv:14s}")
print("""
   Stem vs lemma: a stemmer chops suffixes with rules, so it is fast but can output non-words
   ('batsmen'->'batsmen', 'planning'->'plan', 'patience'->'patienc', 'discipline'->'disciplin').
   A lemmatizer uses a dictionary (WordNet) and returns real words ('playing' -> 'play' only with pos='v').
   Prefer STEMMING for speed and recall in search / information retrieval / large corpora where exact
   word forms do not matter. Prefer LEMMATIZATION when meaning and readable output matter - chatbots,
   sentiment analysis, text generation, question answering.""")

# ---------------------------------------------------------------- Q3
banner("Q3. Bag of Words and TF-IDF on 3 short texts")
texts = [
    "The new smartphone has a brilliant camera and a very fast processor.",
    "The restaurant served delicious pasta but the service was extremely slow.",
    "Scientists launched a powerful telescope to study distant galaxies and black holes.",
]
for i, t in enumerate(texts, 1):
    print(f"Text {i}: {t}")

cv = CountVectorizer(stop_words="english")
bow = cv.fit_transform(texts)
print("\n1. Bag of Words (stopwords removed):")
import pandas as pd
print(pd.DataFrame(bow.toarray(), columns=cv.get_feature_names_out(), index=["T1", "T2", "T3"]).T.to_string())

tv = TfidfVectorizer(stop_words="english")
tfidf = tv.fit_transform(texts)
names = tv.get_feature_names_out()
print("\n2. TF-IDF matrix (rounded):")
print(pd.DataFrame(tfidf.toarray().round(3), columns=names, index=["T1", "T2", "T3"]).T.to_string())
print("\n3. Top 3 TF-IDF keywords per text:")
for i in range(3):
    row = tfidf[i].toarray().ravel()
    idx = row.argsort()[::-1][:3]
    print(f"   Text {i + 1}: " + ", ".join(f"{names[j]} ({row[j]:.3f})" for j in idx))
print("""   Interpretation: every word that appears in only ONE text gets a high IDF, so all the unique
   content words score about equally; words shared by several texts would score lower. The keywords
   (camera/processor/smartphone, pasta/service/slow, telescope/galaxies/distant) do describe each text's topic.""")

# ---------------------------------------------------------------- Q4
banner("Q4. Jaccard and cosine similarity (AI vs Blockchain)")
t_ai = ("Artificial intelligence enables machines to learn from data and make decisions. "
        "Machine learning models find patterns in large datasets to predict outcomes. "
        "Deep learning uses neural networks for vision, speech and language tasks. "
        "AI systems improve automatically as they receive more data.")
t_bc = ("Blockchain is a distributed ledger that records transactions across many computers. "
        "Each block stores data and is linked to the previous block using cryptographic hashes. "
        "Because records cannot be altered easily, blockchain provides trust without a central authority. "
        "It is widely used in cryptocurrency and secure data sharing.")


def prep(t):
    toks = word_tokenize(t.lower())
    return [wl.lemmatize(w) for w in toks if w.isalpha() and w not in STOP]


a, b = prep(t_ai), prep(t_bc)
print("AI tokens        :", a)
print("Blockchain tokens:", b)
sa, sb = set(a), set(b)
jac = len(sa & sb) / len(sa | sb)
print(f"\na. Jaccard similarity = |A and B| / |A or B| = {len(sa & sb)}/{len(sa | sb)} = {jac:.4f}   shared: {sorted(sa & sb)}")
tfv = TfidfVectorizer()
m = tfv.fit_transform([" ".join(a), " ".join(b)])
cos = cosine_similarity(m[0], m[1])[0][0]
print(f"b. Cosine similarity (TF-IDF)  = {cos:.4f}")
# same-topic reference pair to show the metrics can discriminate
t_ai2 = "Machine learning and deep learning let computers learn patterns from data to make predictions."
r = tfv.fit_transform([" ".join(a), " ".join(prep(t_ai2))])
print(f"   Reference: AI text vs another AI text -> cosine {cosine_similarity(r[0], r[1])[0][0]:.4f}, "
      f"Jaccard {len(sa & set(prep(t_ai2))) / len(sa | set(prep(t_ai2))):.4f}")
print("""c. Analysis: Jaccard only asks whether words are shared (a set overlap), so it ignores how often a word
   occurs and treats 'data' like any rare word. Cosine on TF-IDF weights words by frequency and rarity, so shared
   but common words count less and distinctive terms count more. In my case both scores are low (different
   technologies), but cosine gives the finer-grained and more reliable comparison; Jaccard is a quick, simple check.""")

# ---------------------------------------------------------------- Q5
banner("Q5. Sentiment analysis of product reviews (TextBlob)")
from textblob import TextBlob
from wordcloud import WordCloud

reviews = [
    "The headphones sound amazing and the battery lasts all day. Totally worth the price!",
    "Terrible service. The delivery was late and the package arrived damaged.",
    "The laptop arrived on Tuesday. The box contains a charger and a user manual.",
    "Absolutely love this phone. The camera is excellent and the screen is gorgeous.",
    "Worst purchase ever. The product stopped working after two days and support was rude.",
    "Good value for money, comfortable to use and very easy to set up.",
    "The app has a dashboard, a settings page and a profile section.",
    "Fantastic quality and fast shipping. I would happily buy again.",
]
rows = []
for r in reviews:
    s = TextBlob(r).sentiment
    label = "Positive" if s.polarity > 0.1 else "Negative" if s.polarity < -0.1 else "Neutral"
    rows.append((r, round(s.polarity, 3), round(s.subjectivity, 3), label))
print(pd.DataFrame(rows, columns=["Review", "Polarity", "Subjectivity", "Class"]).to_string(index=False, max_colwidth=60))
print("\nRule: polarity > 0.1 Positive, < -0.1 Negative, otherwise Neutral.")
print("Counts:", Counter(r[3] for r in rows))
pos_text = " ".join(r[0] for r in rows if r[3] == "Positive")
wc = WordCloud(width=800, height=400, background_color="white", stopwords=STOP).generate(pos_text)
wc.to_file("q5_positive_wordcloud.png")
print("Saved q5_positive_wordcloud.png (word cloud of positive reviews)")

# ---------------------------------------------------------------- Q6
banner("Q6. Text generation with Keras (Tokenizer + LSTM)")
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

tf.random.set_seed(1024170125)
np.random.seed(1024170125)
corpus = ("Learning to code is a journey that rewards patience. Every error teaches a new lesson and every small "
          "program builds confidence. A good programmer reads the problem carefully and plans the steps before "
          "writing any code. Practice makes the logic clear and the syntax natural. With time, difficult problems "
          "become simple, and simple ideas become powerful tools. Keep learning, keep building and keep improving "
          "every single day.")
tok = Tokenizer()
tok.fit_on_texts([corpus.lower()])
total_words = len(tok.word_index) + 1
print("Vocabulary size:", total_words - 1)

seqs = []
for line in re.split(r"(?<=[.])\s+", corpus.lower()):
    ids = tok.texts_to_sequences([line])[0]
    for i in range(2, len(ids) + 1):
        seqs.append(ids[:i])
max_len = max(len(s) for s in seqs)
seqs = pad_sequences(seqs, maxlen=max_len, padding="pre")
X, y = seqs[:, :-1], seqs[:, -1]
y = tf.keras.utils.to_categorical(y, num_classes=total_words)
print(f"Training sequences: {len(X)}, max length: {max_len}")

model = Sequential([Embedding(total_words, 32), LSTM(64), Dense(total_words, activation="softmax")])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
hist = model.fit(X, y, epochs=300, verbose=0)
print(f"Final training accuracy: {hist.history['accuracy'][-1]:.3f}, loss: {hist.history['loss'][-1]:.3f}")

inv = {i: w for w, i in tok.word_index.items()}


def generate(seed, n_words=8):
    text = seed.lower()
    for _ in range(n_words):
        ids = tok.texts_to_sequences([text])[0]
        ids = pad_sequences([ids], maxlen=max_len - 1, padding="pre")
        nxt = int(np.argmax(model.predict(ids, verbose=0), axis=-1)[0])
        text += " " + inv.get(nxt, "")
    return text


print("\nGenerated lines:")
for seed in ["learning", "practice", "every"]:
    print(f"  seed '{seed}': {generate(seed)}")
