# A Factorial Prompt Experiment for LLM Classification: A Worked Tutorial

This folder is a small, self-contained pipeline that teaches a method for choosing an LLM prompt on empirical grounds. It is meant to be read as much as run: each step has a short script and a README that explains the general method first and then walks through one worked example.

> **Data availability.** The human-coded dataset (`00_data/ask_training_data.csv`) is not yet included in this repository and will be available soon. Until then, Steps 1 and 4 can be run with the files provided, and the outputs of Steps 2 and 3 (`03_score_training_data/scored_training_data.csv`) are included so the evaluation can be reproduced.

## The method

When an LLM is used to classify text, such as coding classroom transcripts for a teaching practice, the wording of the prompt affects the classifications, and there is usually no way to know in advance which wording will agree best with human coders. The approach taught here replaces trial-and-error prompt revision with an experiment:

1. **Create prompt variants systematically.** Identify the characteristics of the prompt that might matter (factors), write alternative versions of each (levels), and build a prompt for every combination: a fully crossed factorial design.
2. **Score with log-probabilities.** Use the LLM as a binary classifier by reading the probabilities it assigns to the tokens `0` and `1`, which gives a continuous score as well as a label. The step presents the method in a simple function for study and in a faster function for large runs.
3. **Cross prompts with data.** Score every utterance in a human-coded dataset with every prompt variant.
4. **Evaluate.** Compare each variant's classifications with the human labels on several statistics. Which variant is best depends on the statistic and threshold, so the criterion has to be chosen to fit how the classifications will be used.

The method lets a prompt be chosen on evidence, under a criterion stated in advance. Because the design is factorial, it also shows which characteristics of a prompt affect performance, which is more useful for the next project than knowing only which prompt won.

## The example: SDI ASK

The worked example classifies teacher utterances from 4th- and 5th-grade science lessons for **ASK**, a discourse move defined by the Science Discourse Instrument (SDI; Fishman et al., 2017): the teacher poses a productive, open-ended question intended to elicit diverse student ideas about the science content. The data are 787 teacher utterances from 20 lesson transcripts, each labeled by human coders as ASK (1) or not (0). About 19% are ASK.

Thirty prompt variants are compared, formed by crossing three factors:

| Factor | Levels |
|---|---|
| Task instructions | short, long |
| Context window | target utterance only; plus the previous teacher utterance; plus the previous teacher utterance and the student turns in between |
| Example set | none, generic question stems, and three different sets of real labeled utterances |

The model is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), an open-weight model that runs locally.

## How the steps fit together

```text
 00_data/                              01_prompt_creation/
 ask_training_data.csv                 prompt_components.json
 787 human-coded utterances            text for each factor level
        |                                        |
        |                                create_prompts.py          STEP 1
        |                                cross the factor levels
        |                                        |
        |                                prompt_variants.json
        |                                30 prompt templates
        |                                        |
        +-------------------+--------------------+
                            |
                            |        02_scoring_function/           STEP 2
                            |        scoring_function.py (simple)
                            |        scoring_function_fast.py
                            |        score = log P(1) - log P(0)
                            |                    |
               03_score_training_data/           |
               score_training_data.py  <---------+                  STEP 3
               every utterance x every prompt variant
                            |
               scored_training_data.csv
               787 x 30 = 23,610 rows
                            |
               04_evaluate_prompts/
               evaluate_prompts.py                                  STEP 4
               compare with the human labels
                            |
        +-------------------+-------------------+
        |                   |                   |
 prompt_performance.csv   best_prompt_by_metric.csv   factor_performance.csv
 every variant            best variant under          averages by factor
                          each statistic              level
```

## The steps

| Folder | What it covers |
|---|---|
| [`00_data/`](00_data/README.md) | The human-coded dataset, and how storing lagged context in separate columns makes it possible to vary the context window. |
| [`01_prompt_creation/`](01_prompt_creation/README.md) | Building a fully crossed set of prompt variants from prompt components. |
| [`02_scoring_function/`](02_scoring_function/README.md) | Scoring one utterance with one prompt using token log-probabilities, and a faster version of the same function that uses prefix caching and batching. |
| [`03_score_training_data/`](03_score_training_data/README.md) | Applying every prompt variant to every utterance. |
| [`04_evaluate_prompts/`](04_evaluate_prompts/README.md) | Performance statistics, how the best prompt depends on the criterion, and the effect of each factor. |

## Setup

**Software.** Python 3.10 or later. Install the packages with:

```bash
pip install -r requirements.txt
```

**Model.** The scripts download Qwen3-8B from Hugging Face the first time they load it (about 16 GB of disk space). No account or access request is needed.

**Hardware.** The model needs about 16 GB of memory in the precision used here. A GPU with at least 24 GB of memory, or an Apple Silicon Mac with at least 32 GB, is recommended. The code selects a CUDA GPU, Apple Silicon (MPS), or the CPU automatically; on a CPU it runs but is too slow to be practical for Step 3.

Steps 1 and 4 need neither the model nor a GPU. Because the outputs of every step are included, you can read and run those two steps on any computer. Steps 2 and 3 read `00_data/ask_training_data.csv`, which will be available soon (see the note at the top).

## Running the pipeline

Run the scripts in order. Each one finds its inputs relative to its own location, so it can be run from any directory, and the whole folder can be moved or shared without editing paths.

```bash
python 01_prompt_creation/create_prompts.py            # a few seconds
python 02_scoring_function/example_scoring.py          # under a minute once the model is downloaded
python 02_scoring_function/compare_scoring_functions.py   # optional check, a few minutes
python 03_score_training_data/score_training_data.py   # the long step: see the note below
python 04_evaluate_prompts/evaluate_prompts.py         # a few seconds
```

Step 3 scores 23,610 combinations of utterance and prompt variant. On the computer used to develop this tutorial (an Apple M4 Max with 48 GB of memory) it takes about 1 hour 45 minutes with the fast scoring function, which is the default, and about 7 hours with the simple one. Its output is included, so you can skip it or try it on a few utterances first (see its README).

## Adapting the pipeline to another classification task

The code is general. What is specific to the example is the data and the prompt text.

1. **Data.** Create a CSV with one row per unit to classify, a unique identifier, a human label coded 0/1, and a text column for each piece of context you may want to show the model.
2. **Prompt components.** Decide which characteristics of the prompt to vary, write the alternative versions, and put them in `prompt_components.json`. Use placeholders that match your text columns.
3. **Scoring function.** Change the model if you wish, and match the placeholders to your columns.
4. **Scoring run.** Point the script at your data and save your identifiers and factor levels.
5. **Evaluation.** List your factors, and choose the statistic and threshold that suit how the classifications will be used.

Each step's README ends with more specific guidance. The method applies to any binary text classification for which human-coded data exist. For a task with more than two categories, the same scoring approach extends to one label token per category.

## Citation and license

**Tutorial.** Erickson, S. (2026). *A factorial prompt experiment for LLM classification: A worked tutorial.*

**Data.** The classroom transcripts were collected through the Special Education Research Accelerator (SERA) as part of the project *Science Education Instruction for Elementary Students with Learning Disabilities*, funded by the National Science Foundation under Grant No. 2201464 (Principal Investigator: William J. Therrien; Co-Principal Investigators: Jennifer L. Chiu, Vivian C. Wong, Christian T. Doabler, and Bryan G. Cook).

**Instrument.** Fishman, E. J., Borko, H., Osborne, J., Gomez, F., Rafanelli, S., Reigh, E., Tseng, A., Million, S., & Berson, E. (2017). A practice-based professional development program to support scientific argumentation from evidence in the elementary classroom. *Journal of Science Teacher Education*, *28*(3), 222–249. https://doi.org/10.1080/1046560X.2017.1302727

**License.** The code is released under the MIT License and the documentation under CC BY 4.0. The data are not covered by either license. See [`LICENSE`](LICENSE).
