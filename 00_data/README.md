# 0. Raw Data

> **Data availability.** `ask_training_data.csv` is not yet included in this repository and will be available soon. This README documents its structure so the rest of the pipeline can be read in the meantime.

`ask_training_data.csv` is the human-coded dataset used throughout the pipeline. Every prompt variant is asked to classify these same utterances, and the human labels are the reference against which the prompt variants are compared.

## Source

The classroom transcripts were collected through the Special Education Research Accelerator (SERA) as part of the project *Science Education Instruction for Elementary Students with Learning Disabilities*, funded by the National Science Foundation under Grant No. 2201464 (Principal Investigator: William J. Therrien; Co-Principal Investigators: Jennifer L. Chiu, Vivian C. Wong, Christian T. Doabler, and Bryan G. Cook).

The data come from transcripts of whole-class science lessons in 4th- and 5th-grade classrooms. Human coders applied the Science Discourse Instrument (SDI; Fishman et al., 2017) to one segment of roughly 15 minutes from each of 20 lesson transcripts. The file contains the teacher utterances from those coded segments: 787 utterances in total, between 15 and 57 per transcript.

## The construct: ASK

ASK is one of the teacher discourse moves defined by the SDI rubric. A teacher utterance is an ASK when it poses a productive, open-ended question intended to elicit diverse student responses about the scientific ideas in the lesson. Such questions are often "why" or "how" questions whose answer is not obvious to students. Closed or factual questions with a single expected answer, procedural and classroom-management questions, and yes/no questions that do not invite reasoning are not ASK.

## Unit of analysis

Each row is **one teacher utterance**: everything the teacher says in one turn, before another speaker takes over. The row also carries the conversational context that immediately precedes the utterance, so each row is self-contained and can be scored on its own.

## Human labels

`human_label` is 1 when the human coders applied the ASK code to any part of the utterance, and 0 otherwise.

| `human_label` | Meaning | Utterances | Share |
|---|---|---|---|
| 1 | ASK | 152 | 19.3% |
| 0 | not ASK | 635 | 80.7% |

About one utterance in five is an ASK. This class imbalance matters when interpreting the performance statistics in Step 4.

## Variables

| Variable | Description |
|---|---|
| `utterance_id` | Unique identifier of the utterance (the row). |
| `transcript_id` | Lesson transcript the utterance comes from (`T01` to `T20`). |
| `turn_number` | Position of the utterance among the teacher's turns in its transcript (1 = the teacher's first turn). |
| `timestamp` | Time in the lesson recording at which the utterance begins (minutes:seconds). |
| `lagged_text` | The teacher's **previous** utterance. |
| `student_lag_text` | The **student turn(s)** spoken between the previous teacher utterance and this one. |
| `teacher_text` | The **target utterance**: the text to be classified. |
| `human_label` | Human-coded ASK label (1 = ASK, 0 = not ASK). |

Rows are sorted by `transcript_id` and `turn_number`, so reading down the file follows each lesson in order.

## How the lagged context is structured

A lesson is a sequence of turns that alternates, loosely, between the teacher and the students. The dataset keeps one row per teacher turn and stores the turns that came just before it in two extra columns:

- `lagged_text` holds the teacher's previous turn. It is the same text that appears as `teacher_text` in the row for that earlier turn.
- `student_lag_text` holds every student turn that occurred between the previous teacher turn and the target utterance. Each student turn is on its own line, in the form `[Speaker]: text`.

The three text columns therefore read in conversational order from left to right:

```text
lagged_text    ->    student_lag_text    ->    teacher_text
(previous            (student turns            (target
 teacher turn)        in between)               utterance)
```

Special values mark context that does not exist:

| Column | Value | Meaning | Rows |
|---|---|---|---|
| `lagged_text` | `[none — start of lesson]` | The target is the teacher's first turn. | 13 |
| `student_lag_text` | `[start of lesson]` | The target is the teacher's first turn and no student spoke before it. | 12 |
| `student_lag_text` | `[no student turns]` | No student spoke between the two teacher turns. | 83 |

Two details are worth knowing:

- The context always comes from the full transcript. Very short teacher turns (fewer than 3 words), very long ones (more than 250 words), and turns outside the coded segment do not have rows of their own, but they still appear as `lagged_text` when they immediately precede a target utterance. This is why `turn_number` has gaps.
- Utterances that are used as labeled examples inside the prompts (Step 1) have no row of their own, so no prompt is asked to score an utterance it already contains as an example.

### Worked example

Three consecutive rows from transcript `T07`, in which a class is recalling an experiment on sedimentation:

| `utterance_id` | `turn_number` | `lagged_text` | `student_lag_text` | `teacher_text` | `human_label` |
|---|---|---|---|---|---|
| 3813 | 11 | Okay, why'd we put water in it? | [Unidentified Student]: Uh, to see what the rocks _________ | Why did we put water in it? What was the purpose of the water in our experiment? Corbin, what was the purpose of the water in the experiment? | 1 |
| 3814 | 12 | Why did we put water in it? What was the purpose of the water in our experiment? Corbin, what was the purpose of the water in the experiment? | [Student D]: For sedimentation. | For sedimentation? Okay, and what happened to your particles? What happened? | 1 |
| 3815 | 13 | For sedimentation? Okay, and what happened to your particles? What happened? | [Unidentified Student]: Um, well,  on the smaller particles went on the bottom, and the bigger ones went on top. | Smaller particles., what were the smaller particles? | 0 |

Notice the staircase: the `teacher_text` of turn 11 is the `lagged_text` of turn 12, and the `teacher_text` of turn 12 is the `lagged_text` of turn 13. Reading across row 3814 reconstructs this stretch of the lesson:

```text
Teacher (turn 11):  Why did we put water in it? What was the purpose of the water in
                    our experiment? Corbin, what was the purpose of the water in the
                    experiment?                                                        <- lagged_text
Student D:          For sedimentation.                                                 <- student_lag_text
Teacher (turn 12):  For sedimentation? Okay, and what happened to your particles?
                    What happened?                                                     <- teacher_text
```

## How context windows are constructed

Because each row stores its context in separate columns, the amount of context shown to the LLM can be varied simply by choosing **which columns to include in the prompt**. The pipeline uses three context windows:

| Context window | Columns used | What the model sees |
|---|---|---|
| `NOCTX` | `teacher_text` | The target utterance alone. |
| `TLAG` | `lagged_text`, `teacher_text` | The previous teacher utterance, then the target. |
| `TLAG_SLAG` | `lagged_text`, `student_lag_text`, `teacher_text` | The previous teacher utterance, the student turn(s) in between, then the target. |

For utterance 3814, the three windows put the following text at the end of the prompt.

`NOCTX`

```text
TEACHER UTTERANCE: For sedimentation? Okay, and what happened to your particles? What happened?
```

`TLAG`

```text
PREVIOUS TEACHER UTTERANCE: Why did we put water in it? What was the purpose of the water in our experiment? Corbin, what was the purpose of the water in the experiment?
CURRENT TEACHER UTTERANCE: For sedimentation? Okay, and what happened to your particles? What happened?
```

`TLAG_SLAG`

```text
PREVIOUS TEACHER UTTERANCE: Why did we put water in it? What was the purpose of the water in our experiment? Corbin, what was the purpose of the water in the experiment?
STUDENT TURN(S) BETWEEN:
[Student D]: For sedimentation.
CURRENT TEACHER UTTERANCE: For sedimentation? Okay, and what happened to your particles? What happened?
```

The target utterance is identical in all three. Only the surrounding context changes, which is what allows the amount of context to be treated as an experimental factor. In the code this takes no special logic: each prompt template contains only the placeholders for its context window (`{teacher_text}`, `{lagged_text}`, `{student_lag_text}`), and the placeholders have the same names as the columns.

## How the dataset is used in the experiment

- **Step 1** defines the three context windows above as one of the prompt factors.
- **Step 2** shows how one row and one prompt variant are combined into a prompt and scored.
- **Step 3** scores all 787 rows with every prompt variant.
- **Step 4** compares each variant's classifications with `human_label`.

## Notes on this copy of the data

- Transcript identifiers were replaced with `T01` to `T20`, and the site, teacher, grade, and lesson identifier columns were removed.
- The utterance text is the de-identified transcript text released by the project that collected the lessons. Student and teacher names are pseudonyms, and local places appear as `[town]` or `[place]`. Blanks (`____`) mark places where the recording was inaudible.
- De-identification of free text cannot be guaranteed complete. Do not attempt to identify any person or school from the text.
- When released, the data will be included so that the tutorial can be run. They are not covered by the project's license (see [`../LICENSE`](../LICENSE)).

## Adapting this to your own data

To use the pipeline with another dataset, build a CSV with one row per unit to be classified, a unique identifier, a human label coded 0/1, and one text column for each piece of context you may want to show the model. Storing the context in separate columns, rather than as one pre-assembled block of text, is what makes it possible to vary the context window later.
