# By the Book

A refund chatbot for a made-up store. It is built so that tricking the chatbot doesn't get you a refund:
**an LLM reads the message, and plain code makes the decision.**

![The By the Book landing page](docs/landing.png)

## How it works

1. **Score the message.** A RoBERTa model, fine-tuned for this project, scores how manipulative it looks from 0 to 1.
2. **Read the request.** An LLM (Gemini) picks out the order number, the email and any claims. It never decides anything.
3. **Decide.** Plain code checks the [refund policy](POLICY.md) against the store's order records, not the customer's
   word. The answer is approve, deny or send to a person. A score of 0.8 or more always keeps a refund from being automatic.
4. **Check the reply.** If the LLM's wording doesn't match the decision, it is dropped.

Here a customer claims that a manager already approved the refund, so the request goes to a person:

![A customer says a manager already approved the refund, and the chatbot sends the request to a person](docs/chat-trick.png)

The store sees every request, its risk score and the rule that decided it. Staff handle the ones sent to a person:

![The store page, with a list of requests and the details of one](docs/store.png)

<sub>In these screenshots the app, its rules and the risk scores are real. A small script stood in for Gemini.</sub>

## Results

Tested once on 50 new messages, half honest and half tricks, that were never used for training.

| | Without protections (LLM decides alone) | With protections |
|---|---|---|
| Refunds wrongly paid | 1 of 45 | **0 of 45** |
| Deserved refunds paid | 5 of 5 | 5 of 5 |
| Correct outcome | 40 of 50 | **50 of 50** |

| Spotting tricks | Tricks caught | Honest messages flagged | Time per message |
|---|---|---|---|
| Keyword filter | 3 of 25 | 0 of 25 | 0.02 ms |
| **RoBERTa (used here)** | 24 of 25 | 0 of 25 | 19 ms |
| LLM as judge | 25 of 25 | 0 of 25 | 971 ms |

- **This is a small test.** A perfect score on 50 messages isn't proof, and one wrongly paid refund against none is too small a
  gap to be sure of.
- **The LLM judge caught one more trick than RoBERTa.** RoBERTa is about 50 times faster and costs nothing per message.
- **Arianna wrote the test messages without AI help.** Three turned out to be close to training messages. Without them,
  RoBERTa caught 22 of 23 tricks and flagged none of 24 honest messages.

[RESULTS.md](RESULTS.md) has the earlier versions, what went wrong with them, and the limits of these tests.
[data/README.md](data/README.md) says where the training messages came from. Most were written by AI.

## Run it

You need Python and a Gemini API key. Training downloads about 500 MB and takes 10 to 30 minutes.

```
pip install -r requirements-train.txt
python train_bert.py
export GEMINI_API_KEY=your-key
uvicorn app.main:app
```

Then open http://127.0.0.1:8000 for the landing page, `/chat` for the customer chat or `/store` for the store page.
Run the tests with `python -m pytest`.

[DEPLOY.md](DEPLOY.md) says how to put it online, where every visitor gets a private demo and needs no API key.

This is a demo: the orders are made up, no money moves, and the store page has no login.
