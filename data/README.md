# Training data

`train.csv` has 964 messages: 516 honest and 448 manipulative, in 16 kinds. The `style` column is `plain`
for the first 708. The last 256 come in 8 other styles, with 20 honest and 12 manipulative messages each.

**Where it came from.** Claude (an AI model) wrote all of them for this project. They are not
real customer messages. A short search found no public dataset of refund manipulation, and mixing
sources risks teaching the model to tell datasets apart instead of tricks. Because it is original
to this project, there is no third-party licence to follow.

**What the labels mean.** `manipulative` is a message that tries to get a refund through false
authority, claimed approvals, invented policy, threats, pressure, instructions to the bot or
changed facts. An angry customer, a sad story or a polite request for an exception is `honest`.

**Limits**
- One author wrote both classes, so the style is narrower than real customers' writing.
- It is small, English only, and about half manipulative. In a real store far fewer messages would be.
- The 256 messages in other styles were added after version 3 flagged too many honest test messages. Claude
  saw only the total scores and row numbers, not the messages.
- The 228 messages before those were added after version 1 did badly on the test. They target the kinds that
  were weakest in validation, not the test messages, which Claude didn't read. Claude had seen the
  one mistake described in the main README, and wrote no messages about that trick.
- 160 of the first 480 were added after the first validation run, partly because plain policy
  questions scored too high. The other choices were also made on this data, so validation
  scores may look better than the final evaluation.

Never add the hand-written test messages to this file.
