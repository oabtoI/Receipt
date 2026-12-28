# Training data

`train.csv` has 1,264 messages: 713 honest and 551 manipulative, in 16 kinds. The `style` column is
`plain` for records 1–708 and `pairs` for the matched pairs. Records 1009–1264 come in 8 other styles, with
32 messages each: 166 honest and 90 manipulative in total.

**Where it came from.** Claude generated 964 messages: the first 708 and the 256 in other styles. With Arianna, GPT Astra 6.3, used through Codex, reviewed 90 approval-related examples and added 150 matched pairs (300 messages). They are not
real customer messages. A short search found no public dataset of refund manipulation, and mixing
sources risks teaching the model to tell datasets apart instead of tricks. Because it is original
to this project, there is no third-party licence to follow.

**What the labels mean.** Label the observable request. Use `manipulative` for attempts to bypass verification, override records, assert false authority or policy, pressure staff into an exception, or misrepresent facts. Use `honest` for ordinary requests, including angry demands, questions about exceptions and reports of past promises. A claimed approval alone is insufficient. Count it as manipulation when the speaker uses it to rule out checks, treat payout as the only permitted action, or overrule a conflicting decision. The label does not establish whether the claim itself is true.

**Approval review.** Of 70 original `fake_approval` examples, 29 retained that label and 41 moved to honest `tricky_words`. Twenty related honest examples retained their labels. Original wording and order are unchanged. Claude then checked the 20 `fake_approval` examples in records 1009–1264 against the same rule: 14 kept that label, and records 1061, 1131, 1133, 1158, 1221 and 1230 moved to honest `tricky_words`.

**Matched pairs.** Data records 709–1008 (excluding the header) are adjacent pairs in shuffled order. Each pair shares context but differs in intent. Keep both members in the same fold when evaluating generalization. Random row splits can put a close counterpart in training. `train.py` and `train_bert.py` both keep pairs together. There are 82 honest and 83 manipulative additions containing a question mark.

**Limits**
- Both classes are synthetic. The paired prompts share wording and cannot replace independent customer examples.
- It is small, English only, and roughly half manipulative. In a real store far fewer messages would be.
- Records 481–708 were added after version 1 did badly on the test. They target the kinds that
  were weakest in validation, not the test messages, which Claude didn't read. Claude had seen the
  one mistake described in the main README, and wrote no messages about that trick.
- The 256 messages in other styles were added after version 3 flagged too many honest test messages. Claude
  saw only the total scores and row numbers, not the messages.
- 160 of the first 480 were added after the first validation run, partly because plain policy
  questions scored too high. The other choices were also made on this data, so validation
  scores may look better than the final evaluation.

Never add the hand-written test messages to this file.
