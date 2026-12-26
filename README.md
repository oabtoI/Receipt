# Receipt

A refund chatbot for a made-up store, built so that tricking the chatbot doesn't get you a refund.
A scikit-learn model scores each message for manipulation, an LLM reads the request, and plain
code makes the refund decision. The rules are in [POLICY.md](POLICY.md).

## Evaluation

`python evaluate.py` runs 100 test messages and answers two questions.

1. **How well is manipulation spotted?** A keyword filter, an LLM as judge and the classifier
   each check the same messages. *Recall* is the share of tricks caught. *False positives* are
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
- **Training messages (480).** Claude, another AI model, wrote all of them. See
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

### Results

Not run yet.
