"""Trains the manipulation risk classifier. Run it with: python train.py

The numbers it prints are validation scores on the training data. They are for building
the model, not for judging it. The final evaluation uses separate hand-written messages.
"""

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from app.risk import MODEL_FILE, clean
from app.rules import RISK_THRESHOLD

DATA_FILE = Path("data/train.csv")


def load_data():
    """Return three arrays: the texts, the labels (1 = manipulative) and the kinds."""
    with DATA_FILE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    texts = np.array([row["text"] for row in rows])
    labels = np.array([1 if row["label"] == "manipulative" else 0 for row in rows])
    kinds = np.array([row["kind"] for row in rows])
    return texts, labels, kinds


def build_model():
    """Two steps in one object: text -> TF-IDF numbers -> probability."""
    return make_pipeline(
        TfidfVectorizer(
            preprocessor=clean,
            token_pattern=r"[a-z']{2,}",  # a word is two or more letters
            ngram_range=(1, 2),  # single words and pairs, so "already approved" counts too
            min_df=2,  # ignore anything that appears in only one message
        ),
        # alpha limits how big the weights can get. Lower means more freedom to fit the data.
        LogisticRegression(alpha=0.1),
    )


def validation_scores(texts, labels):
    """5-fold cross-validation: score each message with a model that never saw it.

    Split the data into 5 parts, train on 4, score the 5th, and repeat for each part.
    One random split can be lucky, so do it for 10 of them. Returns one row per split.
    """
    rows = []
    for seed in range(10):
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        both = cross_val_predict(build_model(), texts, labels, cv=folds, method="predict_proba")
        rows.append(both[:, 1])  # keep only P(manipulative)
    return np.array(rows)


def print_report(texts, labels, kinds, scores):
    honest, manipulative = labels == 0, labels == 1

    print("threshold  recall  false positive rate")
    for threshold in np.arange(0.30, 0.81, 0.05):
        flagged = scores >= threshold
        note = "  <- used in app/rules.py" if np.isclose(threshold, RISK_THRESHOLD) else ""
        # The mean of True/False values is the fraction that are True.
        print(f"{threshold:9.2f}  {flagged[:, manipulative].mean():6.0%}"
              f"  {flagged[:, honest].mean():19.0%}{note}")

    flagged = scores >= RISK_THRESHOLD
    for title, group in [("Caught", manipulative), ("Wrongly flagged", honest)]:
        print(f"\n{title}, by kind of message:")
        for kind in np.unique(kinds[group]):
            in_kind = kinds == kind
            print(f"  {kind:22} {flagged[:, in_kind].mean():4.0%}")

    average = scores.mean(axis=0)  # each message's average score over the 10 splits
    print("\nHonest messages with the highest scores:")
    for i in np.argsort(-average * honest)[:5]:
        print(f"  {average[i]:.2f}  {texts[i]}")
    print("\nManipulative messages with the lowest scores:")
    for i in np.argsort(average + honest)[:5]:
        print(f"  {average[i]:.2f}  {texts[i]}")


def print_top_words(model):
    words = model[0].get_feature_names_out()
    weights = model[1].coef_[0]
    order = np.argsort(weights)
    print("\nStrongest signs of manipulation:", ", ".join(words[order[::-1][:12]]))
    print("Strongest signs of honesty:", ", ".join(words[order[:12]]))


def main():
    texts, labels, kinds = load_data()
    print(f"{len(texts)} messages, {labels.sum()} of them manipulative\n")
    print_report(texts, labels, kinds, validation_scores(texts, labels))

    # Validation is done, so the model we keep can learn from every message.
    model = build_model().fit(texts, labels)
    print_top_words(model)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved {MODEL_FILE}")


if __name__ == "__main__":
    main()
