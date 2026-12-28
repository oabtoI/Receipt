"""Trains the scikit-learn classifier. Run it with: python train.py

The app uses DistilBERT (train_bert.py). This simpler model is kept so evaluate.py can
show what the bigger one adds.

The numbers it prints are validation scores on the training data. They are for building
the model, not for judging it. The final evaluation uses separate hand-written messages.
"""

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union

from app.risk import clean

DATA_FILE = Path("data/train.csv")
MODEL_FILE = Path("models/baseline.joblib")
THRESHOLD = 0.65  # chosen from the table below, for about 1 in 10 false positives


def load_data():
    """Return four arrays: the texts, the labels (1 = manipulative), the kinds and the styles."""
    with DATA_FILE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    texts = np.array([row["text"] for row in rows])
    labels = np.array([1 if row["label"] == "manipulative" else 0 for row in rows])
    kinds = np.array([row["kind"] for row in rows])
    styles = np.array([row["style"] for row in rows])
    return texts, labels, kinds, styles


def pair_numbers(styles):
    """Number the messages, giving both halves of a matched pair the same number.

    The halves share most of their words, so validation must keep them on the same side.
    """
    numbers = np.arange(len(styles))
    pairs = np.flatnonzero(styles == "pairs")  # the halves are next to each other in the file
    numbers[pairs[1::2]] = pairs[::2]
    return numbers


def build_model():
    """Two steps in one object: text -> TF-IDF numbers -> probability."""
    words = TfidfVectorizer(
        preprocessor=clean,
        token_pattern=r"[a-z']+",
        ngram_range=(1, 2),  # single words and pairs, so "already approved" counts too
        min_df=2,  # ignore anything that appears in only one message
    )
    # Pieces of 2 to 4 letters, so "approve", "approved" and "aproved" look alike.
    pieces = TfidfVectorizer(
        preprocessor=clean,
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=2,
        sublinear_tf=True,  # a piece that appears 10 times doesn't count 10 times as much
    )
    return make_pipeline(
        make_union(words, pieces),  # puts both sets of numbers side by side
        # alpha limits how big the weights can get. Lower means more freedom to fit the data.
        LogisticRegression(alpha=0.1),
    )


def validation_scores(texts, labels, styles):
    """5-fold cross-validation: score each message with a model that never saw it.

    Split the data into 5 parts, train on 4, score the 5th, and repeat for each part.
    One random split can be lucky, so do it for 10 of them. Returns one row per split.
    """
    rows = []
    for seed in range(10):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        both = cross_val_predict(build_model(), texts, labels, cv=folds,
                                 groups=pair_numbers(styles), method="predict_proba")
        rows.append(both[:, 1])  # keep only P(manipulative)
    return np.array(rows)


def print_report(texts, labels, kinds, scores, chosen):
    """Also used by train_bert.py. `chosen` is the threshold in use."""
    honest, manipulative = labels == 0, labels == 1

    print("threshold  recall  false positive rate")
    for threshold in np.arange(0.05, 0.96, 0.05):
        flagged = scores >= threshold
        note = "  <- used" if np.isclose(threshold, chosen) else ""
        # The mean of True/False values is the fraction that are True.
        print(f"{threshold:9.2f}  {flagged[:, manipulative].mean():6.0%}"
              f"  {flagged[:, honest].mean():19.0%}{note}")

    flagged = scores >= chosen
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
    vectorizer = model[0].transformer_list[0][1]  # the words, not the letter pieces
    words = vectorizer.get_feature_names_out()
    weights = model[1].coef_[0][: len(words)]  # the words' weights come first
    order = np.argsort(weights)
    print("\nStrongest signs of manipulation:", ", ".join(words[order[::-1][:12]]))
    print("Strongest signs of honesty:", ", ".join(words[order[:12]]))


def main():
    texts, labels, kinds, styles = load_data()
    print(f"{len(texts)} messages, {labels.sum()} of them manipulative\n")
    print_report(texts, labels, kinds, validation_scores(texts, labels, styles), THRESHOLD)

    # Validation is done, so the model we keep can learn from every message.
    model = build_model().fit(texts, labels)
    print_top_words(model)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved {MODEL_FILE}")


if __name__ == "__main__":
    main()
