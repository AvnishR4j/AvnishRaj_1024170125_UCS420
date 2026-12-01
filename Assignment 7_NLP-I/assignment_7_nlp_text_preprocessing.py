"""
UCS420 Cognitive Computing - Lab Assignment (NLP-I: Text Preprocessing)
Name: Avnish Raj      Roll No: 1024170125

The dataset generator and preprocessing pipeline are copied unchanged from the
starter notebook (UCS420_LA9_Starter). Only the Q1-Q5 code is mine.
Run:  python assignment_7_nlp_text_preprocessing.py
"""
ROLL_NO = 1024170125
NAME = "Avnish Raj"

import random, hashlib, re, string, math
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import nltk
from nltk import pos_tag, ngrams
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, LancasterStemmer, RegexpStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize, RegexpTokenizer

assert ROLL_NO > 0 and NAME, "Enter your roll number and name first"


# ---------------------------------------------------------------------------
# Dataset generator - do not modify (starter code)
# ---------------------------------------------------------------------------
def generate_dataset(roll_no):
    """Return (DataFrame of tickets, focus ticket IDs, fingerprint) for a roll number. Do not modify."""
    rng = random.Random(int(roll_no))

    subjects = [("LMS", ["LMS", "lms"]), ("Wi-Fi", ["Wi-Fi", "WiFi", "wifi"]), ("VPN", ["VPN"]),
                ("email", ["email", "e-mail"]), ("password", ["password"]), ("portal", ["student portal"]),
                ("projector", ["projector"]), ("laptop", ["laptop"]), ("MATLAB", ["MATLAB", "Matlab"]),
                ("Python", ["Python"]), ("printer", ["printer"]), ("server", ["server"])]
    actions = ["is not working", "keeps disconnecting", "failed to open", "is running slowly",
               "crashes while opening", "stopped responding", "is showing an error", "was working yesterday",
               "has stopped syncing", "keeps asking for login"]
    user_actions = ["cannot access", "can't open", "couldn't connect to", "am unable to use",
                    "tried restarting", "was locked out of", "keep getting logged out of", "reinstalled"]
    contexts = ["after resetting my password", "during the lab", "on my laptop", "since yesterday",
                "after the latest update", "when I use mobile hotspot", "before the assignment deadline",
                "while uploading the file", "after restarting the system", "when connected to campus Wi-Fi"]
    endings = ["Please help.", "Can you check this?", "I have tried several times!", "It worked yesterday.",
               "I don't know what changed.", "The same problem occurs again.", "Is there another solution?",
               "It works on another computer.", "This is urgent.", "Please resolve it."]
    challenges = {
        "negation": ["The Wi-Fi works, but the VPN doesn't.", "Why isn't the portal opening?",
                     "I can't login and I didn't change anything.", "It's not the laptop; it's the server.",
                     "Nothing works and nobody has replied.", "The printer won't print; it isn't jammed."],
        "numbers": ["Python 3.12 was installed yesterday.", "The file is 95.5% uploaded.",
                    "Error code 0x80070005 appears.", "I need Windows 11 by 5.30 p.m. today.",
                    "Only 2 of 30 PCs boot after 3.5 hours.", "Version 2.0.1 crashes at 99%."],
        "identifiers": ["Email me at helpdesk@university.edu.", "See https://lms.thapar.edu/help for details.",
                        "My roll no. is 1023-03-021.", "Ticket #4521 is still open.",
                        "Call me on +91 98765 43210 or 0175-239-3201.",
                        "Write to it.helpdesk@thapar.edu or visit www.thapar.edu/it."],
        "punctuation": ["I tried again... still no response!!!", "The LMS says 'Not Submitted'.",
                        "Dr. Rao's lab PC (No. 14) is down.", "Is it fixed?? Pls reply ASAP :(",
                        "The state-of-the-art lab (Lab-3) is closed.", "Re-installing didn't help; log-in still fails!"],
    }

    tickets = []
    for _ in range(8 + int(roll_no) % 5):
        _, variants = rng.choice(subjects)
        s = rng.choice(variants)
        template = rng.randrange(3)
        if template == 0:
            text = f"{s} {rng.choice(actions)} {rng.choice(contexts)}. {rng.choice(endings)}"
        elif template == 1:
            text = f"I {rng.choice(user_actions)} the {s} {rng.choice(contexts)}. {rng.choice(endings)}"
        else:
            text = f"The {s} {rng.choice(actions)}. {rng.choice(endings)}"
        tickets.append(text[0].upper() + text[1:])
    for category in ["negation", "numbers", "identifiers", "punctuation"]:
        tickets.append(rng.choice(challenges[category]))
    rng.shuffle(tickets)

    df = pd.DataFrame({"Ticket_ID": [f"T{i + 1:02d}" for i in range(len(tickets))], "Ticket_Text": tickets})
    focus = [f"T{i:02d}" for i in sorted(rng.sample(range(1, len(tickets) + 1), 2))]
    fingerprint = hashlib.md5(("|".join(tickets) + str(int(roll_no))).encode()).hexdigest()[:8].upper()
    return df, focus, fingerprint


# ---------------------------------------------------------------------------
# Preprocessing pipeline - do not modify (starter code)
# ---------------------------------------------------------------------------
STOP = set(stopwords.words("english"))


def is_punct(token):
    """A token is punctuation if EVERY character in it is in string.punctuation (e.g. '.', '...', '``', "''")."""
    return all(ch in string.punctuation for ch in token)


def process_ticket(text):
    """The official pipeline. Returns sentences, lowercase tokens, punctuation, stopwords and final tokens."""
    sentences = sent_tokenize(text)
    tokens = [t.lower() for s in sentences for t in word_tokenize(s)]
    punct = [t for t in tokens if is_punct(t)]
    stops = [t for t in tokens if t in STOP]
    final = [t for t in tokens if not is_punct(t) and t not in STOP]
    return {"sentences": sentences, "tokens": tokens, "punct": punct, "stops": stops, "final": final}


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


df, FOCUS, FINGERPRINT = generate_dataset(ROLL_NO)
banner(f"Roll number: {ROLL_NO}   Name: {NAME}   Fingerprint: {FINGERPRINT}   Tickets: {len(df)}")
print(df.to_string(index=False))
print("Focus tickets:", FOCUS)
df.to_csv(f"{ROLL_NO}_generated_dataset.csv", index=False)

# ---------------------------------------------------------------------------
# Q1. Preprocessing pipeline
# ---------------------------------------------------------------------------
banner("Q1. Preprocessing pipeline")
rows, results = [], {}
for tid, text in zip(df.Ticket_ID, df.Ticket_Text):
    r = process_ticket(text)
    results[tid] = r
    rows.append({"Ticket_ID": tid, "Sentences": len(r["sentences"]), "Tokens": len(r["tokens"]),
                 "Punctuation": len(r["punct"]), "Stopwords": len(r["stops"]),
                 "Unique_Tokens": len(set(r["tokens"])), "Final_Tokens": len(r["final"])})
q1 = pd.DataFrame(rows)
total = {"Ticket_ID": "TOTAL"}
for c in q1.columns[1:]:
    total[c] = int(q1[c].sum())
q1 = pd.concat([q1, pd.DataFrame([total])], ignore_index=True)
print(q1.to_string(index=False))
q1.to_csv(f"{ROLL_NO}_q1_table.csv", index=False)

all_final = [t for r in results.values() for t in r["final"]]
odd = sorted({t for t in all_final if t in {"n't", "'s", "ca", "wo", "'m", "'ll", "'re", "'ve", "'d"} or t.startswith("'")
              or t.endswith("'")})
print("\nFocus ticket detail:")
for tid in FOCUS:
    print(f"  {tid}: {df.set_index('Ticket_ID').loc[tid, 'Ticket_Text']}")
    print(f"      final = {results[tid]['final']}")
print("\nNon-word final tokens found:", odd)
print("OBSERVE: tokens such as n't, 's and ca are not real words. word_tokenize (Penn Treebank style) splits "
      "contractions: \"can't\" -> 'ca' + \"n't\", \"didn't\" -> 'did' + \"n't\", \"It's\" -> 'it' + \"'s\". "
      "\"n't\" and \"'s\" are not in the stopword list (which holds 'not', 'did'...), so they survive into the final tokens, "
      "and 'ca' (from can't) survives as well.")

# ---------------------------------------------------------------------------
# Q2. Regular expressions
# ---------------------------------------------------------------------------
banner("Q2. Regular expressions")
TEST_LINES = [
    "Mail it.helpdesk@thapar.edu or a.b-c@dept.univ.ac.in; visit https://lms.thapar.edu/help or www.thapar.edu/it.",
    "Call +91 98765 43210, +91-98765-43210 or 0175-239-3201. Version 2.0.1 is 95.5% done; fee Rs 1,250.",
    "The state-of-the-art lab isn't open; log-in at 5.30 p.m. didn't work.",
]

EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
URL = r"(?:https?://|www\.)[\w-]+(?:\.[\w-]+)+(?:/[\w\-./?%&=#]*[\w/\-#=])?"
# +91 98765 43210 | +91-98765-43210 | 0175-239-3201
PHONE = r"(?:\+\d{1,3}[\s-]?\d{5}[\s-]?\d{5}|\b0\d{3}-\d{3}-\d{4}\b)"
NUMBER = r"\d+(?:[.,]\d+)*"                      # 95.5, 2.0.1, 1,250, 3.12
LONG_WORD = r"\b[A-Za-z]{6,}\b"                  # words longer than 5 letters
CAPITALIZED = r"\b[A-Z][A-Za-z]*\b"
VOWEL_WORD = r"\b[AEIOUaeiou][A-Za-z]*(?:'[a-z]+)?\b"


def extract_all(text):
    # remove emails/urls/phones first for the "word" patterns so e-mail/URL pieces are not counted as words
    return {
        "long_words": re.findall(LONG_WORD, text),
        "numbers": re.findall(NUMBER, re.sub(PHONE, " ", text)),   # phone numbers are not "numbers"
        "capitalized": re.findall(CAPITALIZED, text),
        "vowel_words": re.findall(VOWEL_WORD, text),
    }


def mask(text):
    # order matters: emails first (they contain dots), then URLs, then phones
    text = re.sub(EMAIL, "<EMAIL>", text)
    text = re.sub(URL, "<URL>", text)
    text = re.sub(PHONE, "<PHONE>", text)
    return text


print("--- TEST_LINES ---")
for line in TEST_LINES:
    print("\nRAW   :", line)
    ex = extract_all(line)
    for k, v in ex.items():
        print(f"  {k:12s}: {v}")
    print("  MASKED:", mask(line))

raw = " ".join(df.Ticket_Text)
print("\n--- Roll-number tickets (all raw tickets joined) ---")
ex = extract_all(raw)
for k, v in ex.items():
    print(f"  {k:12s} ({len(v)}): {v}")
print("\nMasked tickets with identifiers:")
for t in df.Ticket_Text:
    m = mask(t)
    if m != t:
        print("  ", t, "->", m)

sent_start_caps = 0
for t in df.Ticket_Text:
    for s in sent_tokenize(t):
        w = re.findall(CAPITALIZED, s)
        if w and re.match(r"\s*" + re.escape(w[0]), s):
            sent_start_caps += 1
n_caps = len(ex["capitalized"])
print(f"\nOBSERVE: {sent_start_caps} of {n_caps} capitalized words are capitalized only because they start a "
      f"sentence (acronyms like LMS/VPN/MATLAB/Python are capitalized for real).")

# ---------------------------------------------------------------------------
# Q3. Custom tokenizer
# ---------------------------------------------------------------------------
banner("Q3. Custom tokenizer")
# One pattern, alternatives tried left to right (most specific first):
#   email | url | phone | version/decimal | hyphenated words | contractions/words
MY_PATTERN = (
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"                                       # email
    r"|(?:https?://|www\.)[\w-]+(?:\.[\w-]+)+(?:/[\w\-./?%&=#]*[\w/\-#=])?"         # url
    r"|\+\d{1,3}[\s-]?\d{5}[\s-]?\d{5}|\b0\d{3}-\d{3}-\d{4}\b"             # phone
    r"|\d+(?:[.,]\d+)+|\d+"                                                # 95.5, 2.0.1, 1,250, 5
    r"|[A-Za-z]+(?:['\-][A-Za-z]+)*"                                       # isn't, Wi-Fi, state-of-the-art
    r"|[^\w\s]"                                                            # any other punctuation mark
)
_tok = RegexpTokenizer(MY_PATTERN)


def my_tokenize(text):
    return _tok.tokenize(text)


for line in TEST_LINES:
    print("\nLINE        :", line)
    print("my_tokenize :", my_tokenize(line))
    print("word_tokenize:", word_tokenize(line))

diff = 0
diff_rows = []
for tid, t in zip(df.Ticket_ID, df.Ticket_Text):
    a, b = my_tokenize(t), word_tokenize(t)
    if a != b:
        diff += 1
        diff_rows.append((tid, t, a, b))
print(f"\n{diff} of {len(df)} tickets are tokenized differently by my_tokenize and word_tokenize")
for tid, t, a, b in diff_rows:
    print(f"\n  {tid}: {t}\n    mine : {a}\n    nltk : {b}")
print(f"\nOBSERVE: {diff}/{len(df)} tickets differ. my_tokenize keeps contractions (isn't), hyphenated words "
      "(Wi-Fi), versions/decimals (2.0.1, 95.5), emails, URLs and phone numbers whole, whereas word_tokenize splits "
      "contractions into ca + n't and breaks emails/URLs/phones/versions into several pieces.")

# ---------------------------------------------------------------------------
# Q4. Stemming and lemmatization
# ---------------------------------------------------------------------------
banner("Q4. Stemming and lemmatization")
unique_final = sorted(set(all_final))
porter, lancaster, lemm = PorterStemmer(), LancasterStemmer(), WordNetLemmatizer()
# suffix rule chosen after looking at my own words (running, disconnecting, crashes, restarting, ...)
regexp = RegexpStemmer(r"ing$|ed$|es$|s$|ly$", min=4)


def wn_pos(tag):
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


tagged = dict(pos_tag(unique_final))
rows = []
for w in unique_final:
    rows.append({"Word": w, "POS": tagged[w], "Porter": porter.stem(w), "Lancaster": lancaster.stem(w),
                 "Regexp": regexp.stem(w), "Lemma": lemm.lemmatize(w, wn_pos(tagged[w]))})
q4 = pd.DataFrame(rows)
differ = q4[q4[["Porter", "Lancaster", "Regexp", "Lemma"]].nunique(axis=1) > 1]
print(f"{len(unique_final)} unique final tokens; {len(differ)} where the four outputs differ:\n")
print(differ.to_string(index=False))
q4.to_csv(f"{ROLL_NO}_q4_table.csv", index=False)

row = q4.set_index("Word")
print("\nOBSERVE (over-stemming): Lancaster cuts too aggressively - 'open' -> '%s', 'several' -> '%s', 'server' -> '%s'; "
      "different meanings/shapes collapse into meaningless stubs." % (row.loc["open", "Lancaster"], row.loc["several", "Lancaster"], row.loc["server", "Lancaster"]))
print("OBSERVE (under-stemming): Porter leaves 'projector' as '%s' while Lancaster gives '%s', so words from the same "
      "family ('project', 'projector') are not conflated by Porter; the lemmatizer also keeps them apart." % (row.loc["projector", "Porter"], row.loc["projector", "Lancaster"]))

# ---------------------------------------------------------------------------
# Q5. Corpus statistics
# ---------------------------------------------------------------------------
banner("Q5. Corpus statistics")
S1 = [t for r in results.values() for t in r["tokens"]]                       # all tokens
S2 = [t for t in S1 if not is_punct(t)]                                       # no punctuation
S3 = all_final                                                                # final tokens
S4 = [porter.stem(t) for t in S3]                                             # S3 after Porter
stats = []
for name, s in [("S1 all tokens", S1), ("S2 no punctuation", S2), ("S3 final tokens", S3), ("S4 S3+Porter", S4)]:
    stats.append({"Set": name, "Tokens": len(s), "Unique": len(set(s)), "TTR": round(len(set(s)) / len(s), 4)})
print(pd.DataFrame(stats).to_string(index=False))

print("\nTop 10 words S1:", Counter(S1).most_common(10))
print("Top 10 words S3:", Counter(S3).most_common(10))

freq = Counter(S3).most_common()
ranks = [math.log(i + 1) for i in range(len(freq))]
logf = [math.log(c) for _, c in freq]
plt.figure(figsize=(6, 4))
plt.plot(ranks, logf, "o-")
plt.xlabel("log(rank)")
plt.ylabel("log(frequency)")
plt.title("Zipf plot of S3 (final tokens)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{ROLL_NO}_zipf_S3.png", dpi=120)
print(f"\nSaved {ROLL_NO}_zipf_S3.png")

print("\nTop 5 bigrams S1:", Counter(ngrams(S1, 2)).most_common(5))
print("Top 5 bigrams S3:", Counter(ngrams(S3, 2)).most_common(5))
print("\nOBSERVE: TTR rises from S1 to S3 because removing punctuation and stopwords (which repeat very often: "
      "'.', 'the', 'is') removes many repeated tokens, so a larger share of what is left is unique. From S3 to S4 "
      "stemming merges variants (crashes/crash, restarting/restart), so unique count drops and TTR falls slightly.")
