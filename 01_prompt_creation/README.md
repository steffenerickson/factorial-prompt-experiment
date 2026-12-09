# 1. Creating Prompt Variants

## The general method

An LLM's classifications depend on how the prompt is written, and it is rarely obvious in advance which wording will agree best with human coders. Instead of revising a single prompt by trial and error, a factorial prompt experiment treats the prompt as something to be designed and tested:

1. Break the prompt into **components** (for example the task instructions, the examples, and the text to be classified).
2. Treat each component as a **factor** and write two or more alternative versions of it, the factor's **levels**.
3. Build one prompt for **every combination** of levels. This is a fully crossed factorial design.

The result is a set of prompt variants that differ from each other in known, controlled ways. Two things follow. A variant can be chosen on evidence (Step 4), and because every level of one factor appears with every level of the others, the contribution of each prompt characteristic can be examined separately.

## The SDI ASK example

The ASK prompts vary three factors.

| Factor | Levels | What varies | Why vary it |
|---|---|---|---|
| `instructions` | `SHORT`, `LONG` | `SHORT` is a two-line statement of the task. `LONG` adds a description of the rater's role, the rubric's definition of a productive question, and what should not be labeled ASK. | A longer definition may help the model apply the rubric as intended, or the extra text may be unnecessary. |
| `context` | `NOCTX`, `TLAG`, `TLAG_SLAG` | How much of the preceding conversation is shown with the target utterance: none, the previous teacher utterance, or the previous teacher utterance plus the student turn(s) in between. See [`../00_data/README.md`](../00_data/README.md). | Whether a question is a new question or a follow-up may depend on what came before, but added context also adds text that is not being classified. |
| `examples` | `NOEX`, `SYNTH`, `SETA`, `SETB`, `SETC` | Which labeled examples the prompt includes: none; six generic question stems written for the task (positive examples only); or one of three sets of real classroom utterances (five or six labeled 1 and three labeled 0). | Examples often improve classification, but results can depend on which examples are chosen. Three different real sets show how sensitive performance is to that choice. |

**2 × 3 × 5 = 30 prompt variants.**

One detail connects two of the factors. The real example sets (`SETA`, `SETB`, `SETC`) are displayed with the same amount of context as the utterance being scored: under `TLAG`, each example also shows its previous teacher utterance, and under `TLAG_SLAG` it also shows the student turns. The example utterances are the same in every context window; only their presentation changes. For this reason the example text in `prompt_components.json` is stored once per context level. `NOEX` and `SYNTH` are the same in every context window.

### A fully rendered prompt

Every prompt has the same structure: instructions, examples (if any), a reply rule, and the context block containing the utterance. The variant `SHORT__TLAG_SLAG__SYNTH` is stored as this template:

```text
Task: Decide whether the teacher utterance invites students to share ideas, observations, or predictions about content.
Label 1 if ANY part invites student thinking, noticing, predicting, or comparing; else 0.
Examples that should be labeled 1:
"What do you think is happening here?"
"What do you notice?"
"How could you show or model that?"
"Why do you think that might be?"
"How are these two things similar or different?"
"What do you predict will happen if [something]?"
Reply with 0 or 1 only.
PREVIOUS TEACHER UTTERANCE: {lagged_text}
STUDENT TURN(S) BETWEEN:
{student_lag_text}
CURRENT TEACHER UTTERANCE: {teacher_text}
```

The placeholders in braces are filled in at scoring time. With utterance 3814 from the training data, the model receives:

```text
Task: Decide whether the teacher utterance invites students to share ideas, observations, or predictions about content.
Label 1 if ANY part invites student thinking, noticing, predicting, or comparing; else 0.
Examples that should be labeled 1:
"What do you think is happening here?"
"What do you notice?"
"How could you show or model that?"
"Why do you think that might be?"
"How are these two things similar or different?"
"What do you predict will happen if [something]?"
Reply with 0 or 1 only.
PREVIOUS TEACHER UTTERANCE: Why did we put water in it? What was the purpose of the water in our experiment? Corbin, what was the purpose of the water in the experiment?
STUDENT TURN(S) BETWEEN:
[Student D]: For sedimentation.
CURRENT TEACHER UTTERANCE: For sedimentation? Okay, and what happened to your particles? What happened?
```

## Files

| File | Role | Description |
|---|---|---|
| `prompt_components.json` | Input | The text for each level of each factor, plus the reply rule shared by all prompts. Text is stored as lists of lines so it is easy to read and edit. |
| `create_prompts.py` | Code | Crosses the factor levels and assembles one prompt template per combination. |
| `prompt_variants.json` | Output | A list of 30 entries. Each has a `prompt_id`, the level of each factor (`instructions`, `context`, `examples`), and the `template`. |

The `prompt_id` is the three factor levels joined by double underscores, for example `LONG__TLAG__SETA`.

## Key sections of the code

The factor levels are read from the keys of the components file:

```python
instruction_levels = list(components["instructions"])   # SHORT, LONG
context_levels = list(components["context"])            # NOCTX, TLAG, TLAG_SLAG
example_levels = list(components["examples"])           # NOEX, SYNTH, SETA, SETB, SETC
```

The fully crossed design is the Cartesian product of the three lists. **This one line is the factorial design**:

```python
design = list(itertools.product(instruction_levels, context_levels, example_levels))
```

Each cell of the design is then rendered by looking up its text and joining the parts in a fixed order:

```python
parts = [instructions_text]
if examples_text:
    parts.append(examples_text)
parts.append(components["reply_rule"])
parts.append(context_text)
```

The script ends by checking that the number of variants equals the product of the numbers of levels and that every `prompt_id` is unique.

## Running the code

```bash
python create_prompts.py
```

Expected output:

```text
instructions (2): ['SHORT', 'LONG']
context      (3): ['NOCTX', 'TLAG', 'TLAG_SLAG']
examples     (5): ['NOEX', 'SYNTH', 'SETA', 'SETB', 'SETC']
2 x 3 x 5 = 30 prompt variants written to prompt_variants.json
```

## Adapting this to your own project

- **Change the text or add levels:** edit `prompt_components.json`. A new key under `instructions`, `context`, or `examples` becomes a new level and the design grows automatically. A new example level needs an entry for each context level.
- **Change the placeholders:** the context blocks may use any placeholders, as long as each one matches a column in your dataset and is filled in by the scoring function (Step 2).
- **Add or remove a factor:** add its levels to the components file, add it to the `itertools.product(...)` call and the loop, and decide where its text goes in `parts`.
- **Keep the design manageable:** the number of variants is the product of the numbers of levels, and every variant is applied to every utterance in Step 3. Four factors with four levels each is already 256 prompts.
- **Change one thing at a time:** keep everything that is not a factor (here, the reply rule and the order of the parts) identical across variants, so that differences in performance can be attributed to the factors.
