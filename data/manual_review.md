# Manual review of 50 test items

Sample: 50 test items drawn with `python scripts/review_sample.py 50` (fixed seed 50).
Reviewed by reading each message against its gold JSON and the labelling rules in `src/propintent/prompts.py`.

## Findings

| Issue | Items in sample | Action |
|---|---|---|
| A general enquiry that also asks a question was labelled `general_enquiry`. The precedence rule says it must be `ask_question`. | 4 / 50 (test-00064, 00102, 00177, 00254) | **Fixed systematically:** `resolve_intent()` added to the generator and re-applied to existing files with `scripts/apply_label_fixes.py`. This changed 176 train, 27 val and 21 test labels. A unit test now guards the rule. |
| All other fields (budgets incl. `£1070k` / `2.2k pm` / ranges, relative and year-rollover dates such as "start of April" seen in May → next year, cancelled days not counted as viewing windows, `any morning` windows, pets, verbatim questions) | 46 / 50 correct | none |

## Second pass: error analysis on the first A–D evaluation

Reading the failure examples surfaced one more generator bug and one wrong label:

| Issue | Rows | Action |
|---|---|---|
| Weekly-rent **offers** ("offer £700 a week") had only `budget_max`; the rule says an offer amount is `budget_min = budget_max`. The weekly branch of `sample_budget` skipped the offer rule. | train-00771, train-00998, test-00027, test-00207, test-00359 | Generator fixed; rule re-applied by `scripts/apply_label_fixes.py` |
| test-00067 ("£550 per week, no pets btw. is there a balcony?") was labelled `make_offer` but never makes an offer | test-00067 | Hand-fixed to `ask_question` (manual override in `apply_label_fixes.py`) |

The adapter was retrained and all systems re-scored after these fixes, so reported numbers use the corrected labels.

Observations, not fixed:
- Some Llama-written emails are wordy and repetitive, with injected typos. This is realistic enough for the task.
- Intent mix is imbalanced in train (book_viewing 6%, cancel_viewing 28%) because messages with many required phrases are rejected more often by the checks. Test is more balanced (book_viewing 10%).

Earlier, before the full run, a 14-item spot check of a pilot batch led to three generator fixes: a rent/sale type must be signalled in the text, `[Agent's Name]` placeholders are cleaned or rejected, and "schedule a viewing" inside non-booking intents is rejected.
