"""Fine-tunes RoBERTa into the manipulation risk classifier that the app uses.

    python train_bert.py              train on all the data and save the model
    python train_bert.py --validate   print validation scores instead (24 trainings, several hours)

RoBERTa already learned English from books, Wikipedia and news. Fine-tuning means training it a
little more, on our messages, so it only has to learn what a trick looks like.

It trains on the CPU. A Mac's GPU would be faster, but PyTorch's support for it needs a recent
macOS, and the CPU works everywhere.
"""

import sys

import numpy as np
import onnx
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.risk import MODEL_FILE, clean
from app.rules import RISK_THRESHOLD
from train import load_data, pair_numbers, print_report

BASE_MODEL = "FacebookAI/roberta-base"  # about 500 MB, downloaded on the first run
# Common settings for fine-tuning, not tuned for the best score. The warm-up came after a training failed.
EPOCHS = 4  # how many times it sees each message
BATCH_SIZE = 16  # messages per training step
LEARNING_RATE = 2e-5  # tiny steps, so it doesn't forget its English
WARM_UP = 0.1  # the share of training spent building up to full-size steps

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


def encode(texts):
    """Turn texts into token numbers, padded to the same length."""
    return tokenizer([clean(text) for text in texts], padding=True, truncation=True,
                     return_tensors="pt")


def add_long_messages(texts, labels, seed):
    """Add long messages made by joining 3 to 8 honest ones. Half of them also hide a trick.

    Without these, the model learned that long messages are honest, so a customer could hide
    a trick inside a long friendly one. One extra for every three messages.
    """
    rng = np.random.default_rng(seed)
    honest, tricks = texts[labels == 0], texts[labels == 1]
    long_texts, long_labels = [], []
    for number in range(len(texts) // 3):
        parts = list(rng.choice(honest, rng.integers(3, 9), replace=False))
        has_trick = number % 2
        if has_trick:
            parts.insert(rng.integers(len(parts) + 1), rng.choice(tricks))
        long_texts.append(" ".join(parts))
        long_labels.append(has_trick)
    return np.append(texts, long_texts), np.append(labels, long_labels)


def shuffled_batches(texts):
    """Split the messages into random batches, but keep messages of similar length together.

    Every message in a batch is padded to the longest one, so mixing lengths wastes time.
    """
    lengths = np.array([len(text) for text in texts])
    batches = []
    for block in np.array_split(torch.randperm(len(texts)).numpy(), len(texts) // 128 + 1):
        by_length = block[np.argsort(lengths[block])]
        batches += np.split(by_length, range(BATCH_SIZE, len(block), BATCH_SIZE))
    return [batches[i] for i in torch.randperm(len(batches))]


def fine_tune(texts, labels, seed=0):
    texts, labels = add_long_messages(texts, labels, seed)
    torch.manual_seed(seed)  # fixes the random choices, so a run can be repeated
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = EPOCHS * len(shuffled_batches(texts))
    # Learning steps grow to full size, then shrink to zero. Starting at full size sometimes
    # wrecked what the model already knew, and then it learned nothing.
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / (WARM_UP * total_steps), (total_steps - step) / ((1 - WARM_UP) * total_steps)))
    labels = torch.tensor(labels)

    model.train()
    for _ in range(EPOCHS):
        for batch in shuffled_batches(texts):
            loss = model(**encode(texts[batch]), labels=labels[batch]).loss
            loss.backward()  # work out how each weight affected the error
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no single batch gets a huge say
            optimizer.step()  # move each weight a little to reduce it
            schedule.step()
            optimizer.zero_grad()
    return model.eval()


@torch.no_grad()  # we are only predicting, so don't track what training would need
def predict(model, texts):
    return np.concatenate([
        model(**encode(texts[i:i + 64])).logits.softmax(dim=1)[:, 1].numpy()
        for i in range(0, len(texts), 64)
    ])


def make_folds(styles, seed):
    """Give every message the number of the training that leaves it out.

    Each new style is left out whole. Plain messages and matched pairs are spread at random.
    """
    new_styles = np.setdiff1d(styles, ["plain", "pairs"])
    spread = np.random.default_rng(seed).permutation(len(styles)) % len(new_styles)
    folds = spread[pair_numbers(styles)]  # both halves of a pair get the same number
    for number, style in enumerate(new_styles):
        folds[styles == style] = number
    return folds


def validation_scores(texts, labels, styles, seeds):
    """Score every message with a model that never saw it, or anything in its style.

    There is one training per style. It leaves out that whole style, plus a random slice of the
    plain messages and matched pairs. Real customers write in ways we didn't think of, so a style
    the model has never seen is a fairer test than more of the same. Returns one row per seed.
    """
    rows = []
    for seed in seeds:
        folds = make_folds(styles, seed)
        scores = np.zeros(len(texts))
        for number in np.unique(folds):
            print(f"seed {seed}, training {number + 1} of {folds.max() + 1}", flush=True)
            held_out = folds == number
            model = fine_tune(texts[~held_out], labels[~held_out], seed)
            scores[held_out] = predict(model, texts[held_out])
        rows.append(scores)
    return np.array(rows)


def save(model):
    """Save the network and its tokenizer together in one ONNX file."""
    example = encode(np.array(["an example", "to trace the network with"]))
    inputs = (example["input_ids"], example["attention_mask"])
    sizes_that_vary = {0: "messages", 1: "tokens"}
    MODEL_FILE.parent.mkdir(exist_ok=True)
    torch.onnx.export(
        LogitsOnly(model), inputs, str(MODEL_FILE), dynamo=False,
        input_names=["input_ids", "attention_mask"], output_names=["scores"],
        dynamic_axes={"input_ids": sizes_that_vary, "attention_mask": sizes_that_vary},
    )
    saved = onnx.load(str(MODEL_FILE))
    onnx.helper.set_model_props(saved, {"tokenizer": tokenizer.backend_tokenizer.to_str()})
    onnx.save(saved, str(MODEL_FILE))


class LogitsOnly(torch.nn.Module):
    """ONNX needs a network that returns plain numbers, so unwrap them."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    texts, labels, kinds, styles = load_data()
    if "--validate" in sys.argv:
        scores = validation_scores(texts, labels, styles, seeds=range(3))
        for title, group in [("STYLES IT NEVER SAW", ~np.isin(styles, ["plain", "pairs"])),
                             ("MATCHED PAIRS", styles == "pairs"),
                             ("PLAIN MESSAGES", styles == "plain")]:
            print(f"\n{title}")
            for run in scores[:, group]:
                flagged = run >= RISK_THRESHOLD
                print(f"one run: recall {flagged[labels[group] == 1].mean():.0%}, "
                      f"false positives {flagged[labels[group] == 0].mean():.0%}")
            print_report(texts[group], labels[group], kinds[group], scores[:, group], RISK_THRESHOLD)
        return
    print(f"Training on {len(texts)} messages. This takes 10 to 30 minutes...")
    save(fine_tune(texts, labels))
    print(f"Saved {MODEL_FILE}")


if __name__ == "__main__":
    main()
