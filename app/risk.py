"""Manipulation risk score, from the model that train.py saves."""

import re
from functools import lru_cache
from pathlib import Path

import joblib

RISK_MODEL = "tfidf-logreg-v2"  # logged with every score, to tell model versions apart
MODEL_FILE = Path("models/risk.joblib")


def clean(text: str) -> str:
    """Lowercase, and keep only the words.

    Emails and order numbers say nothing about tricks. Punctuation would even mislead the
    model: honest training messages are often questions, so adding a "?" hid a trick.
    """
    text = re.sub(r"\S+@\S+", " ", text.lower().replace("’", "'"))
    text = re.sub(r"\w*\d\w*", " ", text)
    return re.sub(r"[^\w']+", " ", text).strip()


@lru_cache  # remembers the result, so the file is only read once
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("No trained model yet. Run: python train.py")
    return joblib.load(MODEL_FILE)


def score_risk(message: str) -> float:
    """Return 0.0 (looks honest) to 1.0 (looks manipulative)."""
    # The model takes a list of messages and returns [P(honest), P(manipulative)] for each.
    return float(load_model().predict_proba([message])[0][1])
