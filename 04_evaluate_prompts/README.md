# 4. Evaluating Prompt Variants

## The general method

Step 3 produced a score and a predicted label for every utterance under every prompt variant. This step treats the human labels as the reference and asks how well each variant reproduces them. It does three things:

1. Calculates a set of performance statistics for each prompt variant.
2. Finds the best variant under each statistic, which shows that **the best prompt depends on the evaluation criterion**.
3. Averages performance over the levels of each prompt factor, to see which prompt characteristics matter.

### The statistics

Each statistic compares the predicted labels with the human labels, counting true and false positives (TP, FP) and true and false negatives (TN, FN).

| Statistic | The question it answers |
|---|---|
| Accuracy | How often does the model's label match the human label? |
| Recall | Of the utterances humans labeled 1, what share did the model find? TP / (TP + FN) |
| Specificity | Of the utterances humans labeled 0, what share did the model label 0? TN / (TN + FP) |
| Balanced accuracy | The average of recall and specificity, so each class counts equally. |
| Precision | Of the utterances the model labeled 1, what share did humans label 1? TP / (TP + FP) |
| F1 | The harmonic mean of precision and recall. It is high only when both are high. |
| Cohen's kappa | Agreement beyond chance: 0 is chance-level and 1 is perfect. |
| ROC AUC | How often a random utterance labeled 1 has a higher score than one labeled 0. Chance is 0.5. |
| PR AUC | How well precision holds up as the threshold is lowered. Chance is the share of 1s. |

The first seven statistics are calculated from the **binary predictions**, so they describe a prompt at one particular threshold. ROC AUC and PR AUC are calculated from the **continuous scores** and describe how well a prompt *ranks* utterances, over all thresholds. A prompt can rank well and still classify poorly at a given threshold if its scores run too high or too low overall.

When the positive class is rare, accuracy is misleading: labeling every utterance 0 is "accurate" whenever most utterances are 0. Balanced accuracy, F1, kappa and PR AUC do not reward that strategy.

### The best prompt depends on the criterion

Each statistic weighs the two kinds of error differently. Recall ignores false positives and precision ignores false negatives. Accuracy is dominated by the larger class, and the AUCs ignore the threshold altogether. A prompt that leans toward answering `1` does well on recall and poorly on precision. A cautious prompt shows the reverse. So no prompt is best in general: which one is best depends on the statistic and the threshold, and the right statistic depends on how the classifications will be used. For example, is it worse to miss an instance of the construct or to report one that is not there?

The criterion is therefore a substantive decision, and it should be stated before the results are seen, so that the choice of statistic is not influenced by which prompt it favors.

### What the factorial design adds

Because the design is fully crossed, the average over all prompts that share a level of a factor estimates that factor's **main effect**: the difference that prompt characteristic makes on average, over everything else that was varied. Main effects can also depend on the criterion. An average can hide an interaction, which the per-prompt table reveals.

### Selection is not validation

Whatever criterion is used, the best variant is the best of many on this sample, and its performance here overstates its performance on new data. An unbiased estimate requires fixing the prompt and threshold first, then applying them once to held-out human-coded data. This pipeline does not do that.

## The SDI ASK example

At a threshold of 0, nine statistics pick **six different prompt variants** as the best:

| Metric | Best prompt variant | Value |
|---|---|---|
| Accuracy | `LONG__NOCTX__SYNTH` | 0.827 |
| Balanced accuracy | `SHORT__NOCTX__SYNTH` | 0.763 |
| Precision | `LONG__NOCTX__SYNTH` | 0.566 |
| Recall | `SHORT__TLAG_SLAG__NOEX` | 0.993 |
| Specificity | `LONG__NOCTX__SYNTH` | 0.917 |
| F1 | `LONG__NOCTX__SETA` | 0.553 |
| Cohen's kappa | `LONG__TLAG_SLAG__SYNTH` | 0.431 |
| ROC AUC | `SHORT__TLAG__SYNTH` | 0.864 |
| PR AUC | `SHORT__TLAG__SYNTH` | 0.565 |

The factor averages show why. At a threshold of 0, SHORT instructions label most utterances 1, so the SHORT and LONG prompts make different kinds of errors:

| Instructions | Recall | Specificity | Kappa | ROC AUC |
|---|---|---|---|---|
| SHORT | 0.960 | 0.385 | 0.184 | 0.822 |
| LONG | 0.590 | 0.844 | 0.397 | 0.832 |

SHORT wins on recall, LONG wins on specificity and kappa, and the two are nearly tied on ROC AUC. The threshold matters as well. Under kappa, `LONG__TLAG_SLAG__SYNTH` is best at a threshold of 0, but `LONG__NOCTX__SETA` is best at a threshold of 1.39 (a probability of 0.8).

## Files

| File | Role | Description |
|---|---|---|
| `../03_score_training_data/scored_training_data.csv` | Input | Scores for every utterance under every prompt variant (Step 3). |
| `evaluate_prompts.py` | Code | Calculates the statistics and summarizes them. |
| `prompt_performance.csv` | Output | One row per prompt variant: its factor levels and the nine statistics. |
| `best_prompt_by_metric.csv` | Output | The best prompt variant under each statistic. |
| `factor_performance.csv` | Output | The average of each statistic by factor level. |

## Key sections of the code

The threshold is applied to the saved scores, so it can be changed without running the model again:

```python
scored["predicted_label"] = (scored["score"] >= THRESHOLD).astype(int)
```

The best prompt under each statistic is the one with the highest value in that column:

```python
best.idxmax()
```

## Running the code

```bash
python evaluate_prompts.py
```

The script runs in a few seconds and prints the best variant under each statistic and the factor averages.

## Adapting this to your own project

- **State your criterion:** decide which statistic and threshold match how the classifications will be used, then read the corresponding row of `best_prompt_by_metric.csv`. A probability cutoff *p* corresponds to a threshold of log(*p* / (1 − *p*)).
- **Your own factors:** list them in `FACTORS`.
- **Quantify uncertainty:** small differences between prompts may be noise. Bootstrap resamples of whole transcripts show how stable the rankings are.
- **Validate** the chosen prompt and threshold on held-out human-coded data.
