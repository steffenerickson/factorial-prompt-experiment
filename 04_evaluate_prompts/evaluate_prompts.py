"""Step 4: evaluate every prompt variant against the human labels.

Input:   ../03_score_training_data/scored_training_data.csv   (Step 3)
Outputs: prompt_performance.csv       performance of every prompt variant
         best_prompt_by_metric.csv    the best variant under each metric
         factor_performance.csv       average performance by factor level

Run:     python evaluate_prompts.py
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).parent

# Classification threshold on the continuous score (a log-odds):
# predicted label = 1 when score >= THRESHOLD. 0.0 corresponds to P(1) = 0.5.
THRESHOLD = 0.0

FACTORS = ["instructions", "context", "examples"]

# ---------------------------------------------------------------------------
# 1. Load the scored training data and apply the threshold
# ---------------------------------------------------------------------------
scored = pd.read_csv(HERE / "../03_score_training_data/scored_training_data.csv")
scored["predicted_label"] = (scored["score"] >= THRESHOLD).astype(int)

# ---------------------------------------------------------------------------
# 2. Calculate the performance of each prompt variant      *** KEY STEP ***
# ---------------------------------------------------------------------------
rows = []
for (prompt_id, *levels), cell in scored.groupby(["prompt_id"] + FACTORS, sort=False):
    human = cell["human_label"]          # the reference
    predicted = cell["predicted_label"]  # binary prediction (uses THRESHOLD)
    score = cell["score"]                # continuous score (no threshold)

    rows.append({
        "prompt_id": prompt_id,
        **dict(zip(FACTORS, levels)),
        # Threshold-dependent statistics: calculated from the binary predictions.
        "accuracy": accuracy_score(human, predicted),
        "balanced_accuracy": balanced_accuracy_score(human, predicted),
        "precision": precision_score(human, predicted, zero_division=0),
        "recall": recall_score(human, predicted),
        "specificity": recall_score(human, predicted, pos_label=0),
        "f1": f1_score(human, predicted),
        "cohen_kappa": cohen_kappa_score(human, predicted),
        # Threshold-independent statistics: calculated from the continuous score.
        "roc_auc": roc_auc_score(human, score),
        "pr_auc": average_precision_score(human, score),
    })

performance = pd.DataFrame(rows)
METRICS = [c for c in performance.columns if c not in ["prompt_id"] + FACTORS]
performance.to_csv(HERE / "prompt_performance.csv", index=False)

# ---------------------------------------------------------------------------
# 3. The best prompt variant depends on the metric         *** KEY STEP ***
# ---------------------------------------------------------------------------
best = performance.set_index("prompt_id")[METRICS]
best_by_metric = pd.DataFrame({
    "metric": METRICS,
    "best_prompt": best.idxmax().values,
    "value": best.max().values,
})
best_by_metric.to_csv(HERE / "best_prompt_by_metric.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Average performance by level of each prompt factor (main effects)
# ---------------------------------------------------------------------------
factor_performance = pd.concat([
    performance.groupby(factor, sort=False)[METRICS].mean()
    .rename_axis("level").reset_index().assign(factor=factor)
    for factor in FACTORS
])[["factor", "level"] + METRICS]
factor_performance.to_csv(HERE / "factor_performance.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Print a summary
# ---------------------------------------------------------------------------
pd.set_option("display.width", 200)
print(f"Threshold = {THRESHOLD}\n")
print("Best prompt variant under each metric:\n")
print(best_by_metric.round(3).to_string(index=False))
print("\nAverage performance by factor level:\n")
print(factor_performance.round(3).to_string(index=False))
