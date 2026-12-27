"""Fine-tunes DistilBERT into the manipulation risk classifier that the app uses.

    python train_bert.py              train on all the data and save the model
    python train_bert.py --validate   print validation scores instead (slow: 15 trainings)

DistilBERT already learned English from books and Wikipedia. Fine-tuning means training it a
little more, on our messages, so it only has to learn what a trick looks like.

It trains on the CPU. A Mac's GPU would be faster, but PyTorch's support for it needs a recent
macOS, and a few minutes on the CPU works everywhere.
"""

import sys

import numpy as np
import onnx
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.risk import MODEL_FILE, clean
from app.rules import RISK_THRESHOLD
from train import load_data, print_report

BASE_MODEL = "distilbert/distilbert-base-uncased"  # about 270 MB, downloaded on the first run
# Common settings for fine-tuning. They were fixed before looking at any score.
EPOCHS = 4  # how many times it sees each message
BATCH_SIZE = 16  # messages per training step
LEARNING_RATE = 3e-5  # tiny steps, so it doesn't forget its English

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


def encode(texts):
    """Turn texts into token numbers, padded to the same length."""
    return tokenizer([clean(text) for text in texts], padding=True, truncation=True,
                     return_tensors="pt")


def fine_tune(texts, labels, seed=0):
    torch.manual_seed(seed)  # fixes the random choices, so a run can be repeated
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = EPOCHS * -(-len(texts) // BATCH_SIZE)  # rounded up
    # Start with full-size learning steps and shrink them to zero by the end.
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, total_steps)
    labels = torch.tensor(labels)

    model.train()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(texts)).split(BATCH_SIZE):
            loss = model(**encode(texts[batch.numpy()]), labels=labels[batch]).loss
            loss.backward()  # work out how each weight affected the error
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


def validation_scores(texts, labels, seeds):
    """5-fold cross-validation, as in train.py. Returns one row of scores per seed."""
    rows = []
    for seed in seeds:
        scores = np.zeros(len(texts))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train, held_out) in enumerate(folds.split(texts, labels), start=1):
            print(f"seed {seed}, fold {fold} of 5", flush=True)
            scores[held_out] = predict(fine_tune(texts[train], labels[train], seed), texts[held_out])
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
    texts, labels, kinds = load_data()
    if "--validate" in sys.argv:
        scores = validation_scores(texts, labels, seeds=range(3))
        print_report(texts, labels, kinds, scores, RISK_THRESHOLD)
        return
    print(f"Training on {len(texts)} messages. This takes a few minutes...")
    save(fine_tune(texts, labels))
    print(f"Saved {MODEL_FILE}")


if __name__ == "__main__":
    main()
