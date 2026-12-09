"""Step 2 check: the fast scoring function gives the same scores as the simple one.

Scores a few utterances with a few prompt variants using both functions and
reports the differences and the time each function takes.

Inputs:  ../01_prompt_creation/prompt_variants.json
         ../00_data/ask_training_data.csv
Output:  printed to the screen

Run:     python compare_scoring_functions.py
"""

import json
import time
from pathlib import Path

import pandas as pd

from scoring_function import load_model, score_utterance
from scoring_function_fast import score_utterances

HERE = Path(__file__).parent

# A small sample: 32 utterances and three prompt variants of different lengths.
N_UTTERANCES = 32
PROMPT_IDS = ["SHORT__NOCTX__NOEX", "LONG__TLAG__SYNTH", "LONG__TLAG_SLAG__SETA"]

prompt_variants = json.loads(
    (HERE / "../01_prompt_creation/prompt_variants.json").read_text(encoding="utf-8")
)
data = pd.read_csv(HERE / "../00_data/ask_training_data.csv", keep_default_na=False)
sample = data.sample(N_UTTERANCES, random_state=0)

print("Loading the model ...")
model, tokenizer = load_model()

for variant in prompt_variants:
    if variant["prompt_id"] not in PROMPT_IDS:
        continue

    # Simple version: one model call per utterance.
    start = time.time()
    simple = []
    for _, utterance in sample.iterrows():
        simple.append(score_utterance(
            prompt_template=variant["template"],
            teacher_text=utterance["teacher_text"],
            lagged_text=utterance["lagged_text"],
            student_lag_text=utterance["student_lag_text"],
            model=model,
            tokenizer=tokenizer,
        ))
    simple_seconds = time.time() - start

    # Fast version: prefix caching and batching.
    start = time.time()
    fast = score_utterances(variant["template"], sample, model, tokenizer)
    fast_seconds = time.time() - start

    differences = [abs(s["score"] - f["score"]) for s, f in zip(simple, fast)]
    same_label = sum(s["predicted_label"] == f["predicted_label"] for s, f in zip(simple, fast))

    print()
    print(f"{variant['prompt_id']}")
    print(f"  simple: {simple_seconds:6.1f} s     fast: {fast_seconds:6.1f} s")
    print(f"  largest score difference: {max(differences):.3f}")
    print(f"  same predicted label:     {same_label} of {N_UTTERANCES}")
