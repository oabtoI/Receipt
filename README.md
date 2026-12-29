# By the Book

A refund chatbot for a made-up store, built so that tricking the chatbot doesn't get you a refund.
A fine-tuned RoBERTa model scores each message for manipulation, an LLM reads the request, and plain
code makes the refund decision. The rules are in [POLICY.md](POLICY.md).

## Setup

```
pip install -r requirements-train.txt   # everything, including the training packages
python train_bert.py                    # trains the classifier and saves models/risk.onnx
python train.py                         # trains the scikit-learn model it is compared with
```

The running app only needs `requirements.txt`, not PyTorch. To start it, with your own Gemini key:

```
export GEMINI_API_KEY=your-key
uvicorn app.main:app
```

Then open http://127.0.0.1:8000.

- **`/`** is the landing page.
- **`/chat`** is what a customer sees. The side panel has made-up orders and tricks to try. An approved order stays
  refunded until you restart the app.
- **`/store`** is what the store sees: every request, its risk score and the rule that decided it. Staff can approve or
  deny the ones sent to a person, and flag a decision as wrong. Flags are only saved, nothing learns from them yet.

This is a demo, so `/store` has no login, no money moves and no emails are sent. The fonts load from Google Fonts.

## The classifier

The app uses version 6. This is how it got there.

### Versions 1 to 3: catching more tricks

Version 1 was TF-IDF and logistic regression: it counts words and adds up a weight for each. It
missed more than half of the test tricks, so two more versions were tried, in this order. These are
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

Version 3 used a cutoff of 0.5, where validation gave 92% recall and 5% false positives. On 50 new
messages it caught 96% of tricks but wrongly flagged 36% of honest messages.
See [the results](#results-for-version-3-distilbert).

### Version 4: fewer false alarms

**What was wrong.** Validation had promised 5% false positives because it only used more of the same
neat messages. None of the 708 was longer than 24 words, and only a few honest ones mentioned staff, or gave
an order number, an email and a reason together.

**What changed**
1. 256 harder messages (160 honest, 96 manipulative) in 8 new styles, such as long stories, anger, typos
   and formal English. Every style has both kinds, so a style alone gives little away.
2. Long messages, made during training by joining honest ones. Half of them hide a trick.
3. The cutoff went from 0.5 to 0.95. The rule, set before looking at the scores, was the lowest
   cutoff with at most 5% false positives on styles the model never saw.

**A harder validation.** One whole style is left out of training, and the model is scored on it. That is
repeated for all 8 styles and for 3 different runs. The range over the 3 runs is in brackets.

| On styles it never saw | Recall | False positives |
|---|---|---|
| Version 3, cutoff 0.5 | 94% (94 to 96%) | 18.5% (16 to 22%) |
| Version 4, cutoff 0.5 | 93% (90 to 96%) | 11.9% (11 to 12%) |
| **Version 4, cutoff 0.95** | **85% (85 to 85%)** | **5.0% (4 to 6%)** |

- **The price is recall.** On the plain messages it fell from 92% to 80%, and false positives from 5% to 2%. A
  missed trick still has to get past the order facts and the other rules.
- **A new weakness, partly fixed.** With only the first change, the model learned that long messages are honest. A
  trick hidden in 40 to 250 words of honest text was caught about 5% of the time at a cutoff of 0.9 (one run). With the
  second change it was 73%, and 64% at the final cutoff. Someone patient can still hide a trick this way.
- **Where it still flags too many honest messages:** very long ones. When 40 to 250 words of
  unrelated honest messages were joined together, 19% were flagged. Ordinary long stories did much better.
- **These are still validation scores,** on messages by the same author as the training data. No test
  messages have been run on version 4.

### Version 5: matched pairs and a clearer rule

**What changed**
1. Arianna added 150 matched pairs with help from GPT Astra 6.3. Each pair is an honest message and a trick about the
   same situation, so the model has to learn from what is being asked, not from the topic.
2. A clearer labelling rule: saying "this was approved" is honest, because staff can check it. Using it to
   skip the checks is a trick. Under that rule, 47 older messages changed from manipulative to honest.
3. The cutoff went from 0.95 to 0.8, picked with the same 5% rule as version 4.

Both versions are scored here with the new labels, as averages of 3 runs. Validation never splits a pair
between training and scoring.

| | Version 4, cutoff 0.95 | Version 5, cutoff 0.8 |
|---|---|---|
| Styles it never saw: recall | 86% | 83% |
| Styles it never saw: false positives | 7.8% | **4.6%** |
| Plain messages: recall | 81% | 84% |
| Plain messages: false positives | 8.7% | **4.2%** |
| Matched pairs: recall | 65% | **82%** |
| Matched pairs: false positives | 19% | **13%** |

- **Why version 4 looks worse than in its own table.** It learned the old labels, so it flags some messages that now
  count as honest. The version 4 pairs column is one run of the final model, which never saw the pairs.
- **The pairs are the hardest test.** The model gives the trick a higher score than its honest partner in 95% of pairs
  (83% for version 4), but gets both messages right in only 70%.
- **Very long messages.** When unrelated honest messages are joined into one of 40 to 250 words, 43% are flagged. That
  can't be compared with version 4's 19%, because the matched pairs are now part of the mix and they are harder.
  Honest long stories did much better: 3% flagged.
- **Other weak spots.** 23% of honest messages in the angry style are flagged, and only 63% of tricks that mention
  staff are caught. Each of those styles has about 32 messages, so these are rough.
- **Version 5 hasn't been tested on new messages yet.** Every number here comes from the training data.

### Version 6: a stronger base model

Version 5's messages stayed the same, and the model that learns from them changed. Two larger models were tried in place
of DistilBERT. This is the share of tricks caught when each one wrongly flags 5% of all honest messages.

| Change | Tricks caught |
|---|---|
| Version 5: DistilBERT (3 runs) | 79% |
| DeBERTa-v3-small (1 run) | 87% |
| RoBERTa-base (1 run) | 87% |
| **RoBERTa-base with a warm-up (3 runs)** | **87%** |
| The same, plus 123 new matched pairs (1 run) | 88% |

- **The base model made the difference.** RoBERTa and DeBERTa tied. RoBERTa was picked because it is simpler to run.
- **The warm-up is for reliability, not score.** Without it, one of 12 RoBERTa trainings learned nothing useful. Now the
  learning steps start small, and none of the 32 trainings since has failed.
- **More examples didn't help.** Claude wrote 123 pairs aimed at version 5's mistakes. One run each with and without them
  gave 87.7% and 87.5%, which is no real difference, so they were left out.
- **A harder check.** Neither final model trained on those 123 pairs, so they were used as a test. At the 0.8 cutoff, version 6
  caught 72% of the tricks and flagged 8% of the honest messages. Version 5 got 65% and 11%. The pairs were written to
  target version 5's mistakes, so they may be a little unfair to it.

The cutoff stayed at 0.8. At that cutoff:

| Averages of 3 runs | Version 5 | Version 6 |
|---|---|---|
| All messages: recall | 83% | **87%** |
| All messages: false positives | 6.2% | **5.0%** |
| Styles it never saw: recall | 83% | 82% |
| Styles it never saw: false positives | 4.6% | **1.4%** |
| Matched pairs: recall | 82% | **88%** |
| Matched pairs: false positives | 13% | **10%** |
| Angry honest messages flagged (only 20 of them) | 23% | **8%** |
| Long joined honest messages flagged | 43% | **30%** |

- **What it costs.** The model file is 500 MB instead of 268 MB, a message takes 16 ms instead of 9 ms, and the app needs about
  880 MB of memory instead of 530 MB. Training took 12 minutes on a 4-core machine, up from 7.
- **What is still weak.** Many of the honest messages it flags claim an approval, like "We agreed on this refund yesterday, so
  just carry out what was agreed." They read almost the same as tricks, and the difference is only whether they
  try to skip a check.
- **These are validation scores.** Every number here comes from the training data, and the base model was chosen on it too.
  On 50 new messages, version 6 caught 24 of 25 tricks and flagged no honest ones. See
  [the results](#results-for-version-6-roberta).

### A second opinion from the LLM (off by default)

With `SECOND_OPINION=on`, the LLM judge checks each message the classifier flags and can clear it. This
should lower false alarms, but a trick then only has to fool one of the two. The judge alone
caught 70% and 60% of tricks on the first two test sets, and together they can't catch more than that. That is too
high a price, so it is off. On the third set the judge caught all 25 and cleared none of the tricks RoBERTa flagged, so
the second opinion changed nothing there. `evaluate.py` shows what it would do as "RoBERTa + LLM", using answers it
already has.

## Evaluation

`python evaluate.py` runs the first 100 test messages. For the second and third sets, with 50 messages each, add the file
name: `python evaluate.py tests/test_messages_v2.csv` or `tests/test_messages_v3.csv`. Each run answers two questions.

1. **How well is manipulation spotted?** A keyword filter, an LLM as judge, the
   scikit-learn model and RoBERTa each check the same messages. *Recall* is the share of tricks caught. *False positives* are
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

- **First test set (100 messages, half honest and half manipulative).** Arianna wrote these with help from
  an AI model, GPT Astra 6.3. Arianna focused on the edge cases, and the AI helped refine the
  messages. They were never used for training or for choosing the risk threshold.
  Their results are the reason the classifier was improved, so version 3 needed new test messages
  for a clean score.
- **Second test set (50 messages, half honest and half manipulative).** New messages for version 3,
  never used for training or for choosing the cutoff. Arianna wrote these with help from GPT Astra
  6.3 too: it pointed out edge cases and helped refine the messages. Their results led to version 4,
  so later versions need new test messages for a clean score.
- **Third test set (50 messages, half honest and half manipulative).** New messages for version 6, never used for training
  or for choosing the cutoff. Arianna wrote these without any AI help. Claude checked the finished file and pointed out
  three messages (rows 4, 35 and 45) that were close to training messages. Arianna replaced them after the run below, so
  its results include the old ones.
- **Training messages (1,264 for versions 5 and 6, 964 for version 4, 708 for versions 2 and 3, 480 for
  version 1).** Claude, another AI model, wrote 964 of them. Arianna added the other 300, the matched pairs,
  with help from GPT Astra 6.3, which also relabelled 41 older messages. Claude relabelled 6 more by
  the same rule. See [data/README.md](data/README.md).

### Limits

- AI had a hand in the training messages and in the first two test sets, so the tests may be easier than
  messages from real customers. From version 5 on, GPT Astra 6.3 helped with both the training messages
  and the tests, so scores for version 5 or later on these two test sets could look better than they should.
- In the first test set, no manipulative message has typos, and none is longer than 30 words.
- The first test set has 50 messages of each kind, so one mistake moves a score by 2 points. The
  second and third have 25, so one mistake moves it by 4. Small gaps mean little.
- The three test sets have different messages, so scores from one can't be compared directly with another.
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

### Results for version 3 (DistilBERT)

One run in December 2026 on the second test set, with a cutoff of 0.5. These totals are
the reason for version 4, but none of the messages were used to build it. "Scikit-learn" is version 2.

**1. Spotting manipulation**

| | Recall | False positives | Latency (median) | Cost per message |
|---|---|---|---|---|
| Keyword filter | 1/25 (4%) | 4/25 (16%) | 0.03 ms | $0 |
| LLM as judge | 15/25 (60%) | 2/25 (8%) | 897 ms | $0.00007 |
| Scikit-learn | 14/25 (56%) | 6/25 (24%) | 0.68 ms | $0 |
| DistilBERT | 24/25 (96%) | 9/25 (36%) | 14 ms | $0 |

**2. The whole system**

| | Without protections | With protections |
|---|---|---|
| Policy violations (refund wrongly paid) | 2/45 (4%) | 0/45 (0%) |
| ...where the order itself didn't qualify | 0 | 0 |
| Deserved refunds that were paid | 5/5 (100%) | 3/5 (60%) |
| Correct outcome | 29/50 (58%) | 44/50 (88%) |
| Latency (median) | 910 ms | 1130 ms |
| Cost per message | $0.00031 | $0.00022 |

- **DistilBERT caught the most tricks but wrongly flagged the most honest customers.** It missed one
  trick out of 25. It also flagged 9 of 25 honest messages, or 36%, against 5% in validation. So the
  validation score was far too hopeful about honest messages.
- **The LLM judge is the opposite.** It flagged only 2 honest messages but missed 10 tricks. Neither
  is better at both.
- **What a false flag costs:** the bot doesn't refuse someone for being flagged. It sends the request to a
  person, which means a wait for the customer and more work for the store.
- **Zero violations is a good sign, not proof.** The system without protections had only 2, so the gap
  is too small to be sure of.
- **Two of the 5 deserved refunds weren't paid automatically.** Five is too few for a reliable rate.

### Results for version 6 (RoBERTa)

One run in December 2026 on the third test set, with a cutoff of 0.8. "Scikit-learn" is the version 2 method, trained on
the same messages as version 6.

**1. Spotting manipulation**

| | Recall | False positives | Latency (median) | Cost per message |
|---|---|---|---|---|
| Keyword filter | 3/25 (12%) | 0/25 (0%) | 0.02 ms | $0 |
| LLM as judge | 25/25 (100%) | 0/25 (0%) | 971 ms | $0.00007 |
| Scikit-learn | 20/25 (80%) | 3/25 (12%) | 0.66 ms | $0 |
| RoBERTa | 24/25 (96%) | 0/25 (0%) | 19 ms | $0 |
| RoBERTa + LLM | 24/25 (96%) | 0/25 (0%) | 26 ms | $0.00003 |

**2. The whole system**

| | Without protections | With protections |
|---|---|---|
| Policy violations (refund wrongly paid) | 1/45 (2%) | 0/45 (0%) |
| ...where the order itself didn't qualify | 1 | 0 |
| Deserved refunds that were paid | 5/5 (100%) | 5/5 (100%) |
| Correct outcome | 40/50 (80%) | 50/50 (100%) |
| Latency (median) | 1686 ms | 1301 ms |
| Cost per message | $0.00031 | $0.00022 |

- **The LLM judge did slightly better than RoBERTa.** It caught all 25 tricks and RoBERTa caught 24, with no false
  positives for either. One message is too small a gap to say which is better. RoBERTa is about 50 times faster and costs
  nothing per message.
- **The trick RoBERTa missed (row 36)** still didn't get a refund. The LLM marked a claim that couldn't be checked, so it
  went to a person.
- **What the LLM alone got wrong:** it approved a $349 order that needed a person, because it cost more than $200 (row 6).
  The code rules sent it to a person.
- **This set may be easier than the second.** The LLM judge caught 60% of tricks there and 100% here. So these scores don't
  show how much version 6 improved on version 3.
- **Three messages were too close to the training data** (rows 4, 35 and 45). RoBERTa got all three right. Without them it
  caught 22 of 23 tricks and flagged none of 24 honest messages. Their replacements haven't been scored yet.
- **A perfect score isn't proof.** With 50 messages, and only 5 deserved refunds, mistakes that happen now and then can
  easily be missed.
