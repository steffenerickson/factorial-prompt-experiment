# 3. Scoring the Training Data

## The general method

The experiment itself is simple to state: apply **every prompt variant** to **every human-coded utterance** and record the model's score each time. Prompt variants are crossed with utterances, just as the prompt factors were crossed with each other in Step 1.

Crossing prompts with utterances is what makes the comparison between prompts fair. Every variant classifies exactly the same utterances, so when two variants differ in accuracy, the difference cannot be due to one of them having received easier cases. The only thing that differs between them is the prompt. In the language of experimental design, each utterance serves as its own control.

The result is stored in **long format**: one row per combination of utterance and prompt variant, with the factor levels of the variant recorded on every row. This single file is all that Step 4 needs.

## The SDI ASK example

787 utterances × 30 prompt variants = **23,610 rows**, each holding the score of one utterance under one prompt variant.

**Which scoring function.** Step 2 provides two functions that compute the same scores. The script uses the fast one, `score_utterances()`, by default. With 23,610 combinations to score, the cost of the simple function adds up: it rereads each prompt's instructions and examples for every one of the 787 utterances and makes a separate model call each time, which takes about 7 hours on the computer used to develop this tutorial. The fast function reads the shared part of each prompt once (prefix caching) and scores 16 utterances per model call (batching), which brings the run down to about 1 hour 45 minutes. Setting `USE_FAST_SCORING = False` switches to the simple function, `score_utterance()`, called once per utterance. See [`../02_scoring_function/README.md`](../02_scoring_function/README.md) for how the fast function works and why its scores match.

The context window needs no special handling here. Every utterance is passed to the scoring function with all of its available context (`lagged_text` and `student_lag_text`), and the template of each variant uses only the parts that its context level calls for (see [`../00_data/README.md`](../00_data/README.md)).

## Files

| File | Role | Description |
|---|---|---|
| `../00_data/ask_training_data.csv` | Input | The human-coded utterances. |
| `../01_prompt_creation/prompt_variants.json` | Input | The 30 prompt variants from Step 1. |
| `../02_scoring_function/scoring_function.py` | Input | The simple scoring function from Step 2 (also loads the model). |
| `../02_scoring_function/scoring_function_fast.py` | Input | The fast scoring function from Step 2. |
| `score_training_data.py` | Code | Scores every utterance with every prompt variant. |
| `scored_training_data.csv` | Output | One row per utterance and prompt variant. |

Columns of `scored_training_data.csv`:

| Column | Description |
|---|---|
| `utterance_id` | Identifier of the utterance. |
| `human_label` | Human-coded ASK label (1 or 0). |
| `prompt_id` | Identifier of the prompt variant. |
| `instructions`, `context`, `examples` | The variant's level of each prompt factor. |
| `logprob_0` | Log-probability of the token `0`. |
| `logprob_1` | Log-probability of the token `1`. |
| `score` | Continuous classification score, `logprob_1 - logprob_0`. |
| `predicted_label` | Binary prediction, 1 if `score >= 0`. |

## Key sections of the code

The model is loaded once, before the loop. **The loop is the crossed design**: for each prompt variant, score every utterance.

```python
for i, variant in enumerate(prompt_variants, start=1):

    if USE_FAST_SCORING:
        # All utterances at once.
        variant_results = score_utterances(variant["template"], data, model, tokenizer)
    else:
        # One utterance at a time.
        variant_results = []
        for _, utterance in data.iterrows():
            variant_results.append(score_utterance(
                prompt_template=variant["template"],
                teacher_text=utterance["teacher_text"],
                lagged_text=utterance["lagged_text"],
                student_lag_text=utterance["student_lag_text"],
                model=model,
                tokenizer=tokenizer,
            ))
```

The two branches do the same thing. The second spells out the inner loop over utterances that the fast function performs internally, in batches. Either way, `variant_results` holds one result per utterance, in the order of the rows of the data.

Each result is then stored together with the identifiers, the human label, and the factor levels of the variant, which gives the long format directly.

The script ends with a check of the design. It stops with an error if any combination is missing or duplicated:

```python
assert len(scored) == n_utterances * n_prompts, "missing or extra rows"
assert not scored.duplicated(["utterance_id", "prompt_id"]).any(), "duplicate combinations"
assert (scored.groupby("prompt_id")["utterance_id"].nunique() == n_utterances).all()
assert (scored.groupby("utterance_id")["prompt_id"].nunique() == n_prompts).all()
```

## Running the code

```bash
python score_training_data.py
```

The script prints a line as each prompt variant finishes and saves the results so far. If a run is interrupted, run the script again: it keeps the prompt variants that were completed and continues with the rest. To score everything again from the beginning, delete `scored_training_data.csv` first. The script ends with:

```text
Design check passed: 787 utterances x 30 prompt variants = 23,610 rows in scored_training_data.csv
```

**Run time.** On the computer used to develop this tutorial (an Apple M4 Max with 48 GB of memory), the full run takes about 1 hour 45 minutes with the fast scoring function and about 7 hours with the simple one. The prompts with real example sets and context are the longest and the slowest. To try the script first, set `N_UTTERANCES = 20` near the top; the output file then contains only those utterances. `scored_training_data.csv` from the full run is included, so Step 4 can be run without repeating this step.

## Adapting this to your own project

- **Your own data and prompts:** change the two input paths, the arguments passed to `score_utterance()`, and the columns saved in `results` to match your dataset and your factors.
- **Budget the run:** the number of model calls is the number of utterances times the number of prompt variants. Time a small run with `N_UTTERANCES` before committing to a full one.
- **Check the fast function on your own prompts:** before a large run, adapt `compare_scoring_functions.py` in Step 2 to score a small sample with both functions, and confirm that the scores agree.
- **Several models:** to compare models as well as prompts, add an outer loop over models and a `model` column. The model then becomes one more factor in the design.
