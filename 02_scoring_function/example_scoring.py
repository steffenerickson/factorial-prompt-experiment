"""Step 2 example: score one utterance with one prompt variant.

Inputs:  ../01_prompt_creation/prompt_variants.json
         ../00_data/ask_training_data.csv
Output:  printed to the screen

Run:     python example_scoring.py
"""

import json
import math
from pathlib import Path

import pandas as pd

from scoring_function import THRESHOLD, load_model, score_utterance

HERE = Path(__file__).parent

# Choose one prompt variant and one utterance.
PROMPT_ID = "LONG__TLAG_SLAG__NOEX"
UTTERANCE_ID = 3814

prompt_variants = json.loads(
    (HERE / "../01_prompt_creation/prompt_variants.json").read_text(encoding="utf-8")
)
variant = next(v for v in prompt_variants if v["prompt_id"] == PROMPT_ID)

# keep_default_na=False keeps every text cell as text.
data = pd.read_csv(HERE / "../00_data/ask_training_data.csv", keep_default_na=False)
utterance = data[data["utterance_id"] == UTTERANCE_ID].iloc[0]

print("Loading the model (this can take a minute) ...")
model, tokenizer = load_model()

# ---------------------------------------------------------------------------
# Score the utterance                                      *** KEY STEP ***
# ---------------------------------------------------------------------------
result = score_utterance(
    prompt_template=variant["template"],
    teacher_text=utterance["teacher_text"],
    lagged_text=utterance["lagged_text"],
    student_lag_text=utterance["student_lag_text"],
    model=model,
    tokenizer=tokenizer,
)

print()
print(f"Prompt variant:      {PROMPT_ID}")
print(f"Previous teacher:    {utterance['lagged_text']}")
print(f"Student turn(s):     {utterance['student_lag_text']}")
print(f"Teacher utterance:   {utterance['teacher_text']}")
print(f"Human label:         {utterance['human_label']}")
print()
print(f"log P('0'):          {result['logprob_0']:.4f}")
print(f"log P('1'):          {result['logprob_1']:.4f}")
print(f"score (log-odds):    {result['score']:.4f}   = log P('1') - log P('0')")
print(f"probability of 1:    {result['probability']:.4f}")
print(f"predicted label:     {result['predicted_label']}   (score >= {THRESHOLD})")

# A useful check: how much of the model's next-token probability falls on the
# two labels? A value near 1 means the model really is answering "0" or "1"
# at the position we are reading.
mass = math.exp(result["logprob_0"]) + math.exp(result["logprob_1"])
print(f"P('0') + P('1'):     {mass:.4f}")
