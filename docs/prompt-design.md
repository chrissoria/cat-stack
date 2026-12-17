# Why the default prompt says what it says

Every line of the default text-classification prompt, the reason for it, and
how well that reason has been tested. When a line changes, update its entry here
and add the evidence, or say that there is none.

The default survey prompt (`prompt_style="survey"`, sent by cat-survey):

```
A respondent was asked: {question}.
Categorize this survey response "{response}" into the following categories that apply:
1. {category 1}
2. {category 2}
3. Other: the response mentions something not covered by the categories above.
None of the categories may apply. If none do, assign category 3 (Other).
{examples, if any}
Provide your work in JSON format where the number belonging to each category is the key and a 1 if the category is present and a 0 if it is not present as key values.
```

`classify()` itself defaults to `prompt_style="current"`, which differs in three
places: `Context: {description}.`, `text response`, and a shorter JSON line.

**Evidence levels**

- **Tested**: compared with the alternative against human coding.
- **Partly tested**: tested only together with other changes, or on a small sample.
- **Design choice**: a reason, but no test.

Unless noted, tests use open-ended answers from one survey (UCNets), so they may
not carry over to other text. "The survey study" is the author's comparison of
eight models with human coders on 3,208 answers to four questions, with six
categories each, run with cat-llm 0.0.97.

## What is in the prompt

| Element | Reason | Evidence |
|---|---|---|
| `A respondent was asked: {question}.` | Short answers are hard to read without the question. Left out when no question is given. | Partly tested. Adding the question, an expert framing and a precision instruction together raised macro F1 for both models tried (GPT-5 and Gemini 2.5 Flash). The question alone was not isolated. |
| `survey response` or `text response` | Names the kind of text. The survey wording is the one behind the survey study's results, and holding it fixed keeps studies comparable. | Design choice. No isolated test of the noun. |
| The response in quotation marks | Separates the text being coded from the instructions. | Design choice. |
| `categories that apply` | Answers often carry more than one theme. `multi_label=False` asks for the single best category. | Design choice. |
| The user's category text, unshortened | Definitions and examples tell the model where a category ends. | Tested. Shorter definitions lowered average macro F1 on both questions tried, across eight models, and raised false positives. |
| Numbered categories, in the user's order | Numbers give short, unambiguous JSON keys. The order is the user's to choose. | Order tested on one model (Gemini 2.5 Flash). Overall F1 hardly moved, but the false-positive rate of the most over-assigned category depended on its position. Numbering itself is a design choice. |
| `Other: the response mentions something not covered by the categories above.` | Gives themes outside the list somewhere to go. Without it, models put them in the nearest category. | Tested. See below. |
| `None of the categories may apply.` | All zeros was always a valid answer, but the prompt never said so. | Tested. See below. |
| `If none do, assign category N (Other).` | With an "Other" in the list, "none may apply" alone leaves two ways to say the same thing. This names one. The number and label come from the list, so it works whatever the user called it. | Partly tested: only together with "Other" and the line before it. |
| The JSON line | Fixes the output format. Models that accept a JSON schema are also sent one. | Design choice. No comparison of the two JSON lines. |

## "Other" and "none may apply"

Human coders can leave an answer uncoded or use a residual code. Models shown only
the substantive categories tend to assign one anyway, so false positives are the
main error: in the survey study, models assigned 1.16 categories per answer and
the human consensus 0.70.

**Test 1 (2026-12-14, each change alone).** Every answer to the family and friend
support questions, about 2,300 in all. Gemini 2.5 Flash and Qwen 3, cat-llm
0.0.97. Change in false positives against the unchanged prompt on the same day:

| Added to the prompt | Gemini 2.5 Flash | Qwen 3 |
|---|---|---|
| `None of the categories may apply.` | -11% to -13% | -16% to -17% |
| The "Other" category | -5% to -6% | -13% to -17% |
| Nothing (rerun) | -1% to +2% | 0% |

**Test 2 (2026-12-16, the combined default).** A random 150 answers per question,
the same answers for every prompt, same two models, temperature 0, no question
line. Baseline is `prompt_style="catllm_0.0.97"` with `add_other=False`. Totals over
both questions and both models, with 95% bootstrap intervals that resample answers:

| Prompt | False positives | Missed codes |
|---|---|---|
| Baseline | 408 | 88 |
| `None of the categories may apply.` only | 337 (-17%; -22% to -13%) | 99 (+11; +3 to +19) |
| Default: "Other" and the line pointing to it | 290 (-29%; -34% to -24%) | 107 (+19; +11 to +28) |

| | Accuracy, baseline to default | Macro F1, baseline to default |
|---|---|---|
| Family support, Gemini | 86.0% to 87.8% | 0.624 to 0.597 |
| Family support, Qwen | 80.1% to 83.9% | 0.525 to 0.538 |
| Friend support, Gemini | 90.7% to 92.4% | 0.672 to 0.688 |
| Friend support, Qwen | 88.1% to 91.8% | 0.525 to 0.613 |

Models used "Other" on 48% to 59% of the answers the coders gave none of the six
categories, and on 3% to 11% of those the coders gave at least one.

**What this does not show**

- The default trades recall for precision. Missed codes rose in all four
  comparisons, and macro F1 fell in one.
- Over-coding remains. On friend support, 56% to 58% of the answers whose
  themes all fell outside the six still got one of them (baseline 72% to 84%).
- Two questions, two models, one survey, and in Test 2 a small sample. The F1
  differences are too uncertain to rank the prompts on their own.
- `prompt_style="current"` carries the same two lines but was not tested.

`add_other=False` drops "Other" and keeps "None of the categories may apply."

## How "Other" is handled

| Decision | Reason |
|---|---|
| Added only if the list has no catch-all | Two overlapping catch-alls split the same answers. |
| Found by fixed rules, not a model | The same list must give the same prompt on every run and with every model. |
| When a label only might be a catch-all ("Other housing reasons"), nothing is added | A duplicate is the worse mistake. A note is printed. |
| The added column is returned only with `add_other=True` (or if accepted under `"prompt"`) | The output matches the categories the user gave. A catch-all the user wrote is always returned. |
| Not added for a single category or a yes/no list | "Other" has no meaning there. |
| The line does not point to "Neutral", "Unclear", "N/A" or "Uncodeable" | Those labels mean something other than "fits nothing in the list". |
| Neither line is in `prompt_style="catllm_0.0.97"` by default | That style reproduces the wording of a released version. |
| Single-label prompts offer "Other" but omit "none may apply" | They must return exactly one category. |

The rules were checked on 814 category labels from the author's own research
code, and the misses found there were fixed. The same labels were used to find
and to fix them, so this is not an independent error rate.

## What is left out by default

Accuracy figures in this table are the ones `classify()` prints as warnings. They
come from the author's comparison of prompting strategies on four survey
questions and four models.

| Option | Why it is off |
|---|---|
| `context_prompt` (expert framing, "prioritize precision over recall") | Raised F1 in the test in the first table, but only as a bundle, and it sets a preference between precision and recall that belongs to the user. |
| Few-shot examples | Lowered accuracy by about 1.1 to 1.2 points and raised false positives. |
| `chain_of_thought` | About 0 points. |
| `chain_of_verification` | Lowered accuracy by about 2 points, at about four times the calls. |
| `step_back_prompt` | About +0.6 points on average, inconsistent, at about twice the calls. |
| `thinking_budget` | Under 1 point, with more time, tokens and failures. See [reasoning-controls.md](reasoning-controls.md). |

Temperature (`creativity`) is not part of the prompt. The default, `None`, uses the
provider's own. Set `creativity=0` for research runs where the model allows it.

## Open questions

- Does `If none do, assign category N (Other).` add anything beyond "Other" itself?
- Do these results hold for `"current"`, for other kinds of text, and for more models?
- Does the question line help on its own?
- The template adds a full stop after the question, so one ending in "?" shows as
  "?.". It is kept to match the 0.0.97 wording. Its effect is untested.
- The survey JSON line asks for 1 and 0, while the JSON schema requires the strings
  "1" and "0". The parser accepts both. Any effect on the models is untested.
