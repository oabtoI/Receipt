"""Manipulation risk score, from the RoBERTa model that train_bert.py saves."""

import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

RISK_MODEL = "roberta-v1"  # logged with every score, to tell model versions apart
MODEL_FILE = Path("models/risk.onnx")
MAX_TOKENS = 512  # the most RoBERTa can read at once


def clean(text: str) -> str:
    """Lowercase, and keep only the words.

    Emails and order numbers say nothing about tricks. Punctuation would even mislead the
    model: honest training messages are often questions, so adding a "?" hid a trick.
    """
    text = re.sub(r"\S+@\S+", " ", text.lower().replace("’", "'"))
    text = re.sub(r"\w*\d\w*", " ", text)
    return re.sub(r"[^\w']+", " ", text).strip()


# Without this, two visitors arriving together would both load the model, and memory could run out.
_loading = Lock()


def load_model():
    with _loading:
        return _read_model()


@lru_cache  # remembers the result, so the file is only read once
def _read_model():
    """Return the tokenizer (text -> numbers) and the network (numbers -> two scores).

    Both are in one file, so they can't get mixed up between versions. ONNX is a format for
    trained models. It lets the app run RoBERTa without installing PyTorch.
    """
    if not MODEL_FILE.exists():
        raise FileNotFoundError("No trained model yet. Run: python train_bert.py")
    network = onnxruntime.InferenceSession(MODEL_FILE)
    tokenizer = Tokenizer.from_str(network.get_modelmeta().custom_metadata_map["tokenizer"])
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.no_padding()  # filler tokens would be scored as if the customer wrote them
    return tokenizer, network


def score_risk(message: str) -> float:
    """Return 0.0 (looks honest) to 1.0 (looks manipulative)."""
    tokenizer, network = load_model()
    first = tokenizer.encode(clean(message))
    # Text past the limit comes back as extra parts. Score them all and keep the highest,
    # so a trick can't hide at the end of a very long message.
    return max(_score_tokens(network, part.ids) for part in [first, *first.overflowing])


def _score_tokens(network, ids: list[int]) -> float:
    inputs = {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
    honest, manipulative = network.run(None, inputs)[0][0]
    # Softmax: turns the two raw scores into two probabilities that add up to 1.
    return float(1 / (1 + np.exp(honest - manipulative)))
