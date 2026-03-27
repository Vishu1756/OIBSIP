"""
Task 4: Email Spam Detection with Machine Learning
===================================================
Classifies emails as spam or ham using NLP + Naive Bayes.
Dataset: SMS Spam Collection (UCI) — download from:
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
or: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection

Place the file as 'spam.csv' in the same directory.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import re
import string
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_curve, auc)
from sklearn.pipeline import Pipeline

# ── 1. Load Dataset ─────────────────────────────────────────────────────────────

try:
    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]
    print(f"Dataset loaded: {len(df):,} rows")
except FileNotFoundError:
    print("spam.csv not found — generating synthetic dataset for demo...")
    np.random.seed(42)
    spam_texts = [
        "CONGRATULATIONS! You've won a FREE iPhone! Click here to claim now!!!",
        "Urgent: Your account will be suspended. Verify immediately.",
        "Win cash prizes! Limited time offer. Act now, guaranteed!",
        "FREE entry to our exclusive draw. Text WIN to 80085.",
        "You have been selected for a $1000 gift card. Claim today!",
        "WINNER! Our records show you won a prize. Call 0800-PRIZE.",
        "Get rich quick! 100% guaranteed returns. Invest now!",
        "Hot singles in your area! Click here for free access.",
        "Your loan has been approved! No credit check. Apply now!",
        "Congratulations dear, you have won 1 million dollars.",
    ] * 75
    ham_texts = [
        "Hi, are we still meeting at 3pm today?",
        "Please find attached the report for Q3.",
        "Can you review the proposal before Thursday?",
        "Dinner tonight? I was thinking 7:30.",
        "Don't forget to submit your timesheet by Friday.",
        "The project deadline has been moved to next week.",
        "Thanks for your help on the presentation.",
        "Could you send me the latest version of the doc?",
        "I'll be late to the meeting — stuck in traffic.",
        "Happy birthday! Hope you have a great day.",
    ] * 483
    labels = ["spam"] * len(spam_texts) + ["ham"] * len(ham_texts)
    texts  = spam_texts + ham_texts
    df = pd.DataFrame({"label": labels, "text": texts}).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Synthetic dataset created: {len(df):,} rows")

df["label_num"] = df["label"].map({"spam": 1, "ham": 0})

# ── 2. EDA ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("   EXPLORATORY DATA ANALYSIS")
print("=" * 55)
print(df["label"].value_counts())
print(f"\nSpam %  : {df['label'].value_counts(normalize=True)['spam']*100:.1f}%")
print(f"Ham %   : {df['label'].value_counts(normalize=True)['ham']*100:.1f}%")

df["text_length"]  = df["text"].apply(len)
df["word_count"]   = df["text"].apply(lambda x: len(x.split()))
df["excl_count"]   = df["text"].apply(lambda x: x.count("!"))
df["caps_ratio"]   = df["text"].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))

print("\nText length by label:")
print(df.groupby("label")["text_length"].describe().round(1))

# ── 3. Text Preprocessing ───────────────────────────────────────────────────────

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(preprocess)

# ── 4. Train/Test Split ─────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label_num"],
    test_size=0.2, random_state=42, stratify=df["label_num"]
)
print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

# ── 5. TF-IDF Vectorizer ────────────────────────────────────────────────────────

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ── 6. Model Training & Evaluation ─────────────────────────────────────────────

models = {
    "Naive Bayes":         MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Linear SVM":          LinearSVC(random_state=42, max_iter=2000),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
}

results = {}
print("\n" + "=" * 55)
print("   MODEL COMPARISON")
print("=" * 55)
print(f"{'Model':<22} {'Accuracy':>10} {'F1 Score':>10}")
print("-" * 45)

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds)
    results[name] = {"model": model, "accuracy": acc, "f1": f1, "preds": preds}
    print(f"{name:<22} {acc*100:>9.2f}% {f1*100:>9.2f}%")

best_name = max(results, key=lambda k: results[k]["accuracy"])
best      = results[best_name]
print(f"\nBest model: {best_name} ({best['accuracy']*100:.2f}% accuracy)")

# ── 7. Detailed Report for Best Model ──────────────────────────────────────────

print(f"\n{best_name} — Classification Report:")
print(classification_report(y_test, best["preds"], target_names=["Ham", "Spam"]))

cm = confusion_matrix(y_test, best["preds"])
tn, fp, fn, tp = cm.ravel()
print(f"Confusion matrix:  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

# ── 8. Top TF-IDF Spam Features ────────────────────────────────────────────────

nb_model    = results["Naive Bayes"]["model"]
feature_names = tfidf.get_feature_names_out()
log_probs   = nb_model.feature_log_prob_
spam_scores = log_probs[1] - log_probs[0]
top_n       = 20
top_idx     = np.argsort(spam_scores)[-top_n:][::-1]
top_words   = [(feature_names[i], spam_scores[i]) for i in top_idx]

print("\nTop 20 spam-indicator words/phrases:")
for w, s in top_words:
    print(f"  {w:<20}  score: {s:+.3f}")

# ── 9. Visualisation ────────────────────────────────────────────────────────────

sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

fig = plt.figure(figsize=(16, 14))
fig.suptitle("Email Spam Detection — ML Analysis Dashboard", fontsize=15, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4)

SPAM_COLOR = "#e24b4a"
HAM_COLOR  = "#378add"

# Plot 1 — Class distribution
ax1 = fig.add_subplot(gs[0, 0])
counts = df["label"].value_counts()
bars = ax1.bar(counts.index, counts.values, color=[SPAM_COLOR, HAM_COLOR], edgecolor="none", width=0.5)
ax1.set_title("Class distribution", fontsize=11)
ax1.set_ylabel("Count")
for b in bars:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 30, f"{b.get_height():,}", ha="center", fontsize=10)

# Plot 2 — Text length distribution
ax2 = fig.add_subplot(gs[0, 1])
for lbl, color in [("ham", HAM_COLOR), ("spam", SPAM_COLOR)]:
    subset = df[df["label"] == lbl]["text_length"]
    ax2.hist(subset, bins=40, alpha=0.6, color=color, label=lbl.capitalize(), edgecolor="none")
ax2.set_title("Text length distribution", fontsize=11)
ax2.set_xlabel("Characters")
ax2.set_ylabel("Count")
ax2.legend(fontsize=9)

# Plot 3 — Caps ratio boxplot
ax3 = fig.add_subplot(gs[0, 2])
groups = [df[df["label"] == l]["caps_ratio"].values for l in ["ham", "spam"]]
bp = ax3.boxplot(groups, labels=["Ham", "Spam"], patch_artist=True,
                 medianprops=dict(color="white", linewidth=2))
for patch, color in zip(bp["boxes"], [HAM_COLOR, SPAM_COLOR]):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax3.set_title("Uppercase ratio", fontsize=11)
ax3.set_ylabel("Proportion of caps")

# Plot 4 — Top spam words
ax4 = fig.add_subplot(gs[1, :2])
words_sorted = sorted(top_words[:12], key=lambda x: x[1])
w_labels, w_scores = zip(*words_sorted)
colors = [SPAM_COLOR if s > 2 else "#ba7517" if s > 1 else HAM_COLOR for s in w_scores]
ax4.barh(w_labels, w_scores, color=colors, edgecolor="none")
ax4.set_title("Top 12 spam-indicator words (log-probability ratio)", fontsize=11)
ax4.set_xlabel("Log probability ratio (spam vs ham)")

# Plot 5 — Model comparison
ax5 = fig.add_subplot(gs[1, 2])
model_names = list(results.keys())
accs  = [results[m]["accuracy"] * 100 for m in model_names]
f1s   = [results[m]["f1"] * 100 for m in model_names]
x     = np.arange(len(model_names))
short = [n.split()[0] for n in model_names]
ax5.bar(x - 0.2, accs,  0.35, label="Accuracy", color=HAM_COLOR,  edgecolor="none")
ax5.bar(x + 0.2, f1s,   0.35, label="F1",       color="#1d9e75",  edgecolor="none")
ax5.set_xticks(x); ax5.set_xticklabels(short, rotation=30, ha="right", fontsize=8)
ax5.set_ylim(85, 101); ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax5.set_title("Model comparison", fontsize=11)
ax5.legend(fontsize=8)

# Plot 6 — Confusion matrix heatmap
ax6 = fig.add_subplot(gs[2, 0])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax6,
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
            cbar=False, linewidths=0.5)
ax6.set_title(f"Confusion matrix\n({best_name})", fontsize=11)
ax6.set_ylabel("Actual"); ax6.set_xlabel("Predicted")

# Plot 7 — Cross-validation scores
ax7 = fig.add_subplot(gs[2, 1])
cv_models = {"NB": MultinomialNB(alpha=0.1), "LR": LogisticRegression(max_iter=1000), "SVM": LinearSVC(max_iter=2000)}
cv_scores = {}
for abbr, m in cv_models.items():
    scores = cross_val_score(m, X_train_tfidf, y_train, cv=5, scoring="f1")
    cv_scores[abbr] = scores
bp2 = ax7.boxplot(cv_scores.values(), labels=cv_scores.keys(), patch_artist=True,
                  medianprops=dict(color="white", linewidth=2))
for patch in bp2["boxes"]:
    patch.set_facecolor(HAM_COLOR); patch.set_alpha(0.7)
ax7.set_title("5-fold CV F1 scores", fontsize=11)
ax7.set_ylabel("F1 score")
ax7.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))

# Plot 8 — Exclamation marks
ax8 = fig.add_subplot(gs[2, 2])
for lbl, color in [("ham", HAM_COLOR), ("spam", SPAM_COLOR)]:
    vals = df[df["label"] == lbl]["excl_count"].clip(upper=10)
    ax8.hist(vals, bins=range(12), alpha=0.65, color=color, label=lbl.capitalize(), edgecolor="none")
ax8.set_title("Exclamation marks per message", fontsize=11)
ax8.set_xlabel("Count (capped at 10)")
ax8.set_ylabel("Messages")
ax8.legend(fontsize=9)

plt.savefig("spam_detection_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as spam_detection_results.png")

# ── 10. Predict New Emails ──────────────────────────────────────────────────────

def predict_email(text, model=nb_model, vectorizer=tfidf):
    clean = preprocess(text)
    vec   = vectorizer.transform([clean])
    pred  = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0] if hasattr(model, "predict_proba") else None
    label = "SPAM" if pred == 1 else "HAM"
    conf  = f"{max(proba)*100:.1f}%" if proba is not None else "N/A"
    return label, conf

print("\n" + "=" * 55)
print("   LIVE PREDICTIONS")
print("=" * 55)
test_emails = [
    "CONGRATULATIONS! You've won a FREE iPhone 15! Click NOW to claim your exclusive prize!!!",
    "Hi Sarah, please find the updated proposal attached for your review before Friday.",
    "URGENT: Your bank account has been compromised. Verify immediately at our secure link.",
    "Are we still on for lunch tomorrow? Let me know if the time works for you.",
    "LIMITED TIME OFFER: Get 90% off all products! Guaranteed deals — act fast!",
]
for email in test_emails:
    label, conf = predict_email(email)
    icon = "[SPAM]" if label == "SPAM" else "[HAM ]"
    print(f"{icon}  (conf: {conf:>6})  {email[:70]}...")

print("\nDone.")
