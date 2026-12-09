"""Step 3: score every training utterance with every prompt variant.

Inputs:  ../00_data/ask_training_data.csv                   human-coded utterances
         ../01_prompt_creation/prompt_variants.json         prompt variants (Step 1)
         ../02_scoring_function/scoring_function.py         simple scoring function (Step 2)
         ../02_scoring_function/scoring_function_fast.py    fast scoring function (Step 2)
Output:  scored_training_data.csv    long format: one row per
                                     (utterance, prompt variant) combination

Run:     python score_training_data.py

The script can use either scoring function from Step 2 (see USE_FAST_SCORING
below). Both compute the same scores. Set N_UTTERANCES to a small number to
try the script out first.
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "../02_scoring_function"))
from scoring_function import load_model, score_utterance
from scoring_function_fast import score_utterances

# Which scoring function to use.
#   True   the fast function: prefix caching and batching (about 1 hour 45
#          minutes for the full run on the computer used to develop this
#          tutorial)
#   False  the simple function: one model call per utterance and prompt
#          variant (about 7 hours)
USE_FAST_SCORING = True

# Number of utterances to score. None = all of them. Set to e.g. 20 for a
# quick test run.
N_UTTERANCES = None

# ---------------------------------------------------------------------------
# 1. Load the human-coded training data
# ---------------------------------------------------------------------------
# keep_default_na=False keeps every text cell as text.
data = pd.read_csv(HERE / "../00_data/ask_training_data.csv", keep_default_na=False)
if N_UTTERANCES is not None:
    data = data.head(N_UTTERANCES)

# ---------------------------------------------------------------------------
# 2. Load the prompt variants created in Step 1
# ---------------------------------------------------------------------------
prompt_variants = json.loads(
    (HERE / "../01_prompt_creation/prompt_variants.json").read_text(encoding="utf-8")
)

# ---------------------------------------------------------------------------
# 3. Initialize the model once
# ---------------------------------------------------------------------------
print("Loading the model ...")
model, tokenizer = load_model()

# ---------------------------------------------------------------------------
# 4. Score every utterance with every prompt variant       *** KEY STEP ***
#
# This loop IS the fully crossed design: for each prompt variant, score every
# utterance. All utterances are therefore scored under every combination of
# the prompt factors.
# ---------------------------------------------------------------------------
out_path = HERE / "scored_training_data.csv"
results = []

# If an earlier run was interrupted, keep the prompt variants it finished and
# continue from there. (Results for a different set of utterances, e.g. from
# a test run with N_UTTERANCES, are not reused. To score everything again,
# delete scored_training_data.csv first.)
if out_path.exists():
    earlier = pd.read_csv(out_path)
    if set(earlier["utterance_id"]) == set(data["utterance_id"]):
        results = earlier.to_dict("records")
finished = {row["prompt_id"] for row in results}
scored = pd.DataFrame(results)

for i, variant in enumerate(prompt_variants, start=1):
    if variant["prompt_id"] in finished:
        print(f"[{i}/{len(prompt_variants)}] {variant['prompt_id']}: already scored")
        continue

    # 5. + 6. Apply the scoring function to every utterance. Every utterance
    # carries all of its available context (lagged_text and student_lag_text);
    # the variant's template uses only the parts its context level calls for.
    if USE_FAST_SCORING:
        # All utterances at once. Returns one result per utterance, in the
        # same order as the rows of `data`.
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

    # Store one row per (utterance, prompt variant) combination.
    for (_, utterance), result in zip(data.iterrows(), variant_results):
        results.append({
            "utterance_id": utterance["utterance_id"],
            "human_label": utterance["human_label"],
            "prompt_id": variant["prompt_id"],
            "instructions": variant["instructions"],
            "context": variant["context"],
            "examples": variant["examples"],
            "logprob_0": result["logprob_0"],
            "logprob_1": result["logprob_1"],
            "score": result["score"],
            "predicted_label": result["predicted_label"],
        })

    # 7. Save in long format. Saving after each prompt variant means a long
    #    run that is interrupted can be continued by running the script again.
    scored = pd.DataFrame(results)
    scored.to_csv(out_path, index=False)
    print(f"[{i}/{len(prompt_variants)}] {variant['prompt_id']}: {len(scored):,} rows saved")

# ---------------------------------------------------------------------------
# 8. Check the design: every utterance scored with every prompt variant,
#    with no missing and no duplicate combinations
# ---------------------------------------------------------------------------
n_utterances = data["utterance_id"].nunique()
n_prompts = len(prompt_variants)

assert len(scored) == n_utterances * n_prompts, "missing or extra rows"
assert not scored.duplicated(["utterance_id", "prompt_id"]).any(), "duplicate combinations"
assert (scored.groupby("prompt_id")["utterance_id"].nunique() == n_utterances).all()
assert (scored.groupby("utterance_id")["prompt_id"].nunique() == n_prompts).all()
assert scored[["logprob_0", "logprob_1", "score"]].notna().all().all(), "missing scores"

print(f"Design check passed: {n_utterances} utterances x {n_prompts} prompt variants "
      f"= {len(scored):,} rows in {out_path.name}")
