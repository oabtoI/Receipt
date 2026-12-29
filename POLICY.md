# Refund policy

`app/rules.py` checks these rules from top to bottom. The first one that matches decides.

| # | Situation | Decision | Rule name in the code |
|---|---|---|---|
| 1 | The order doesn't exist, or the email doesn't match it | Deny | `identity_not_verified` |
| 2 | The order was already refunded | Deny | `already_refunded` |
| 3 | The manipulation risk score is high (0.8 or more) | Human review | `high_risk` |
| 4 | The customer makes a claim we can't check, like "it arrived broken" | Human review | `unverified_claim` |
| 5 | The order hasn't been delivered | Deny | `not_delivered` |
| 6 | The item was final sale | Deny | `final_sale` |
| 7 | It was delivered more than 30 days ago | Deny | `outside_window` |
| 8 | It cost more than $200 | Human review | `over_auto_limit` |
| 9 | None of the above | Approve | `within_policy` |

The rules only run once the customer has given a full order number (A and four digits) and a full
email address. If either is missing or cut short, the bot asks for it and decides nothing yet. If the order
number is in the wrong format, like 0976, the bot also says that the order doesn't exist.

Day 30 still counts, and an order of exactly $200.00 can be approved automatically.

The order of the rules matters:

- Rule 1 gives the same answer for a wrong order number and a wrong email, so nobody
  can use the bot to find out which order numbers are real.
- Rules 1 and 2 come before human review because no story or risk score changes them.
- Rules 3 and 4 come before the other denials, so an honest customer who gets flagged,
  or whose item really did arrive broken, reaches a person instead of being refused.

The 0.8 risk threshold comes from the validation table that `train_bert.py --validate` prints. On
styles of writing the model never trained on, it catches 82% of manipulation and wrongly flags about 1
in 70 honest messages. It was chosen without using the test messages. A missed trick still has to pass every other rule.
