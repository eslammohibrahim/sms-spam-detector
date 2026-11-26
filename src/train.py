"""Compare spam classifiers, pick by validation F1 on spam, test once.

Missing a scam is bad, but flagging your friend's message as spam is also bad, so the
report shows both precision (how many flagged messages were really spam) and recall.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from data import load_clean, split

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"


def words():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[£$!]")


def chars():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


MODELS = {
    "Naive Bayes (words)": (words, lambda a: MultinomialNB(alpha=a), [0.03, 0.1, 0.3, 1.0]),
    "Logistic Regression (words)": (words, lambda c: LogisticRegression(C=c, class_weight="balanced", max_iter=3000), [1, 3, 10, 30]),
    "Linear SVM (words)": (words, lambda c: LinearSVC(C=c, class_weight="balanced"), [0.1, 0.3, 1, 3]),
    "Linear SVM (characters)": (chars, lambda c: LinearSVC(C=c, class_weight="balanced"), [0.1, 0.3, 1, 3]),
}


def score(y, p):
    return {"accuracy": round(float(accuracy_score(y, p)), 4), "f1_spam": round(float(f1_score(y, p)), 4),
            "precision_spam": round(float(precision_score(y, p, zero_division=0)), 4), "recall_spam": round(float(recall_score(y, p)), 4)}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean(verbose=True)
    train, val, test = split(df)
    results = {"sizes": {"train": len(train), "val": len(val), "test": len(test)}, "models": {}}
    results["models"]["Always ham"] = {"val": score(val["label"], np.zeros(len(val), int))}

    best = (None, None, -1)
    for name, (feat, make, values) in MODELS.items():
        vec = feat()
        Xtr, Xva = vec.fit_transform(train["text"]), vec.transform(val["text"])
        tried = {v: score(val["label"], make(v).fit(Xtr, train["label"]).predict(Xva)) for v in values}
        v_best = max(tried, key=lambda v: tried[v]["f1_spam"])
        results["models"][name] = {"best_param": v_best, "val": tried[v_best]}
        print(name, v_best, tried[v_best])
        if tried[v_best]["f1_spam"] > best[2]:
            best = (name, v_best, tried[v_best]["f1_spam"])

    name, v, _ = best
    feat, make, _ = MODELS[name]
    full = pd.concat([train, val])
    model = make_pipeline(feat(), make(v)).fit(full["text"], full["label"])
    p = model.predict(test["text"])
    results["picked"] = {"model": name, "param": v}
    results["test"] = score(test["label"], p)
    results["test_always_ham"] = score(test["label"], np.zeros(len(test), int))
    cm = confusion_matrix(test["label"], p)
    results["test_confusion"] = cm.tolist()

    # which words push a message toward spam (logistic regression on words, easy to read)
    lr = make_pipeline(words(), LogisticRegression(C=10, class_weight="balanced", max_iter=3000)).fit(full["text"], full["label"])
    vocab = lr[0].get_feature_names_out()
    coef = lr[1].coef_[0]
    results["top_spam_words"] = [vocab[i] for i in np.argsort(coef)[::-1][:20]]
    results["top_ham_words"] = [vocab[i] for i in np.argsort(coef)[:20]]

    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["ham", "spam"]); ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Test set ({name})")
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

    joblib.dump(model, MODEL_DIR / "spam_model.joblib")
    (ROOT / "reports" / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ["picked", "test", "test_always_ham", "test_confusion", "top_spam_words"]}, indent=1))


if __name__ == "__main__":
    main()
