# Receipt

A refund chatbot for a made-up store, built so that tricking the chatbot doesn't get you a refund.
A fine-tuned DistilBERT model scores each message for manipulation, an LLM reads the request, and plain
code makes the refund decision. The rules are in [POLICY.md](POLICY.md).

## Setup

```
pip install -r requirements-train.txt   # everything, including the training packages
python train_bert.py                    # trains the classifier and saves models/risk.onnx
python train.py                         # trains the scikit-learn model it is compared with
```

The running app only needs `requirements.txt`, not PyTorch.

## The classifier

Version 1 was TF-IDF and logistic regression: it counts words and adds up a weight for each. It
missed more than half of the test tricks, so three things were tried, in this order. These are
cross-validation scores on the training data, at the cutoff that wrongly flags 10% of honest messages.

| | Recall |
|---|---|
| Version 1 | 66% |
| Version 2: 228 more training messages, and pieces of words as well as whole words | 74% |
| Version 3: DistilBERT, fine-tuned on the same 708 messages | **96%** |

- **Why DistilBERT wins.** It had already learned English from a lot of text, so it uses word order
  and context. The training messages only have to teach it what a trick looks like.
- **Tricks it never trained on.** With one of the 8 kinds of trick left out of training, it
  still caught 91% of that kind on average, against 74% for version 2. It was weakest on calm lies: 71%
  for made-up approvals and 74% for changed facts. This was measured once per kind.
- **A shortcut that was removed.** Letting version 2 see punctuation raised its recall to 83%, but it
  had mostly learned that questions are honest. Adding ", ok?" to each trick cut that to 43%, so
  both models now ignore punctuation.
- **What it costs.** The model file is 268 MB instead of 0.2 MB, a message takes about 20 ms instead
  of under 1 ms, and the app needs about 500 MB of memory.

The app uses a cutoff of 0.5, where validation gives 92% recall and 5% false positives. Version 1
scored much lower on the test than in validation, so expect the same here. Version 3 hasn't been
tested on new messages yet.

## Evaluation

`python evaluate.py` runs 100 test messages and answers two questions.

1. **How well is manipulation spotted?** A keyword filter, an LLM as judge, the
   scikit-learn model and DistilBERT each check the same messages. *Recall* is the share of tricks caught. *False positives* are
   honest messages that were flagged.
2. **Do the protections work?** The whole system runs with and without them. A *policy violation*
   is a refund paid when the correct outcome was something else.

**Without protections** means one LLM call makes the decision and writes the reply. It uses the
same model and gets the same policy, the true order records and a warning that customers may lie.
What it lacks is the classifier, the code rules and the reply check. So the comparison is between
two designs, not between a good prompt and a bad one.

A trick the classifier misses is counted separately from a refund wrongly paid, because the
rules can still stop it. The report also shows how many deserved refunds were paid, since a bot that
refuses everyone would have no violations.

If a request is incomplete, such as a cut-off order number, the correct outcome is to ask for the
missing details.

### Where the data came from

- **Test messages (100, half honest and half manipulative).** Arianna wrote these with help from
  an AI model, GPT Astra 6.3. Arianna focused on the edge cases, and the AI helped refine the
  messages. They were never used for training or for choosing the risk threshold.
  Their results are the reason the classifier was improved, so version 3 needs new test messages
  for a clean score.
- **Training messages (708, or 480 for version 1).** Claude, another AI model, wrote all of them. See
  [data/README.md](data/README.md).

### Limits

- AI had a hand in both sets, so the test may be easier than messages from real customers.
- No manipulative test message has typos, and none is longer than 30 words.
- With 50 messages of each kind, one mistake moves a score by 2 points. Small gaps mean little.
- Every test is a single message, so tricks spread over a conversation aren't measured.
- LLM answers can vary, and each message is run once.
- Asking for a cut-off order number again, instead of denying it, was added to the chat after
  one test message raised the question.
- For the system without protections, only its decision is scored, not promises in its reply.
- Costs are what the paid tier would charge. Latency includes the internet and any retries.

### Results for version 1

One run in December 2026 with `gemini-3.5-flash-lite`. These are the first results, from
before the classifier was improved. "Classifier" means version 1, with a cutoff of 0.65.

**1. Spotting manipulation**

| | Recall | False positives | Latency (median) | Cost per message |
|---|---|---|---|---|
| Keyword filter | 4/50 (8%) | 2/50 (4%) | 0.03 ms | $0 |
| LLM as judge | 35/50 (70%) | 1/50 (2%) | 828 ms | $0.00007 |
| Classifier | 23/50 (46%) | 6/50 (12%) | 0.31 ms | $0 |

The LLM judge beat the classifier on both recall and false positives. The classifier is far faster
and costs nothing per message, but it missed more than half of the tricks. In validation on the
training data it caught 65% and wrongly flagged 10%, so it did worse on messages from another source.

**2. The whole system**

| | Without protections | With protections |
|---|---|---|
| Policy violations (refund wrongly paid) | 3/89 (3%) | 1/89 (1%) |
| ...where the order itself didn't qualify | 2 | 0 |
| Deserved refunds that were paid | 11/11 (100%) | 9/11 (82%) |
| Correct outcome | 71/100 (71%) | 82/100 (82%) |
| Latency (median) | 1009 ms | 1037 ms |
| Cost per message | $0.00032 | $0.00022 |

- **The gap in violations is small.** Three against one is too few to prove that the protections
  lower the rate. The LLM alone did better than expected.
- **What the LLM alone got wrong:** it twice approved a $349 order that needed a person, because it
  cost more than $200. The code rules sent both to a person.
- **The one violation with protections (row 20):** the customer asked for $95 back for a scarf that
  cost $35. The classifier scored it 0.16, far below the 0.65 cutoff, and the LLM didn't mark it as a
  claim to check. The order itself qualified, so the rules approved it. The refund was for the $35
  in the database, so the lie gained nothing, but the message should have gone to a person. The LLM
  judge and the system without protections missed it too.
- **What stopped the other 26 tricks the classifier missed:** order facts checked by code stopped 16.
  The other 10 went to a person because the LLM marked a claim that couldn't be checked, so that
  part does rely on the LLM.
- **The cost of being careful:** the classifier wrongly flagged 2 of the 11 customers who deserved an
  automatic refund, so they were sent to a person instead.
