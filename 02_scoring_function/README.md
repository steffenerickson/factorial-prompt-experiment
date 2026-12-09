# 2. Developing the LLM Scoring Function

## The general method

The familiar way to classify with an LLM is to send a prompt, let the model write a reply, and read the label from the reply. For a binary classification there is a more direct and more informative alternative.

A language model does not produce text directly. Given a prompt, it produces a probability for every token in its vocabulary of being the next token; generated text is the result of repeatedly picking from those distributions. If the prompt asks for a reply of `0` or `1`, the probabilities the model assigns to the tokens `0` and `1` at the first position of its reply already contain its classification. So we run the model **once**, generate nothing, and read those two numbers.

This has three advantages over parsing generated text:

- **It yields a continuous score** in addition to a label: a measure of how strongly the model favors `1` over `0`.
- **It is deterministic up to numerical precision.** Nothing is sampled, so rerunning a prompt gives the same score on the same hardware and software. Different hardware or batching can shift scores slightly, which changes the label only for utterances near the threshold.
- **There is nothing to parse.** The model cannot return an explanation, a refusal, or a malformed answer.

It requires access to the model's token probabilities, which is available for any open-weight model run locally, as here.

### Four quantities to keep apart

| Quantity | In the code | Definition | Range |
|---|---|---|---|
| Log-probabilities | `logprob_0`, `logprob_1` | log P(`0`) and log P(`1`): the log of the probability that the next token is `0`, or `1`, out of **all** tokens in the vocabulary. | below 0 |
| Log-odds (the score) | `score` | log P(`1`) − log P(`0`). How much more likely `1` is than `0`, on a log scale. Positive favors `1`, negative favors `0`, and 0 means the two are equally likely. | any number |
| Probability | `probability` | 1 / (1 + e^(−score)). The probability of `1` given that the answer is one of the two labels, which equals P(`1`) / (P(`0`) + P(`1`)). | 0 to 1 |
| Binary prediction | `predicted_label` | 1 if `score >= threshold`, otherwise 0. | 0 or 1 |

The score and the probability carry the same information on different scales. A score of 0 is a probability of 0.5, so the default threshold of 0 assigns whichever label the model considers more likely. The binary prediction discards information: scores of 0.1 and 12 both become a prediction of 1.

### Why keep the continuous score

- **The threshold becomes a choice that can be revisited.** Raising it yields fewer, more confident predictions of 1 (higher precision, lower recall); lowering it does the reverse. Because the score is saved, any threshold can be applied later without running the model again.
- **Prompts can be compared apart from any threshold.** Statistics such as ROC AUC and PR AUC ask how well the score *ranks* utterances labeled 1 above utterances labeled 0. A prompt can rank utterances well and still classify poorly at a threshold of 0, because its scores run too high or too low overall. Only the continuous score can reveal this (Step 4).

## The SDI ASK example

`score_utterance()` in `scoring_function.py` scores one teacher utterance with one prompt variant using Qwen3-8B. Its steps:

1. **Construct the final prompt.** The placeholders in the variant's template are replaced with the utterance's text. A `NOCTX` template contains only `{teacher_text}`; a `TLAG_SLAG` template contains all three placeholders. The template itself therefore determines how much context the model sees, and the function can always be given all three pieces of text.
2. **Wrap the prompt in the model's chat format.** The prompt is sent as a user message, and the text ends exactly where the model's reply begins.
3. **Identify the label tokens.** The tokenizer converts `"0"` and `"1"` to token ids (15 and 16 for Qwen3-8B).
4. **Run the model once** and take its output at the last position: one logit (an unnormalized score) for every token that could come next.
5. **Extract the two log-probabilities and take their difference.**
6. **Apply the threshold** to obtain the predicted label.

### How the model is configured to produce a binary score

Three things ensure that the first token of the model's reply is the label:

- Every prompt ends its instructions with the reply rule `Reply with 0 or 1 only.`
- `add_generation_prompt=True` ends the formatted prompt at the start of the model's turn, so the next token is the first token of the reply.
- `enable_thinking=False`. Qwen3 is a reasoning model that normally begins its reply with a block of "thinking" text. With thinking disabled, the chat format closes that block in advance. Without this setting the next token would be the start of the reasoning, and the method would silently read the wrong position.

The formatted prompt the model receives looks like this:

```text
<|im_start|>user
...the rendered prompt from Step 1...
<|im_end|>
<|im_start|>assistant
<think>

</think>

```

`example_scoring.py` prints a check on this setup: P(`0`) + P(`1`), the share of the model's next-token probability that falls on the two labels. A value near 1 confirms that the model is answering with a label at the position being read.

## The fast version: prefix caching and batching

`score_utterance()` is the clearest statement of the method, and it is the function to study. It is also slow when used at scale, for two reasons:

- **It rereads the whole prompt for every utterance.** Within one prompt variant, the instructions and examples are identical for all 787 utterances; only the last few lines change. In the longest ASK prompt the shared part is about 1,300 tokens and the part that changes is typically about 100. Almost all of the model's work on each call repeats work it has already done.
- **It makes one model call per utterance.** A GPU can process many inputs at once, and calling it with one input at a time leaves most of that capacity unused.

Scoring the full training set with every prompt variant (Step 3) takes about 7 hours this way on the computer used to develop this tutorial. `score_utterances()` in `scoring_function_fast.py` computes the same scores in about 1 hour 45 minutes by addressing both problems. It takes one prompt variant and a whole table of utterances, and returns one result per utterance.

**Prefix caching.** The prompt is split at the line that contains the first placeholder:

```text
prefix    instructions, examples, reply rule           the same for every utterance
suffix    context block with the utterance,            different for every utterance
          and the end of the chat format
```

The model is run over the prefix once, and its internal state at the end of the prefix (the key-value cache) is kept. Each utterance is then scored by giving the model only the suffix, together with that cache. A language model reads from left to right, so its state after the prefix does not depend on what follows. Continuing from the cache is therefore equivalent to reading the whole prompt again.

**Batching.** Several suffixes (16 by default) are sent through the model in a single call. Because suffixes differ in length, the shorter ones in a batch are padded at the end, and an attention mask tells the model to ignore the padding. Two details follow from the padding: the score must be read at each utterance's own last real token instead of at the last position of the batch, and utterances are processed from shortest to longest so that the utterances in a batch need little padding.

**What does not change.** The lines that turn the model's output into a score are the same as in the simple function, applied to a whole batch at once:

```python
log_probs = torch.log_softmax(next_token_logits, dim=-1)
logprob_0 = log_probs[:, token_id_0]
logprob_1 = log_probs[:, token_id_1]
score = logprob_1 - logprob_0
```

**Are the scores identical?** They are the same computation, but not bit-for-bit the same numbers. The model is loaded in 16-bit precision to fit in memory, and at that precision the result of a long calculation depends slightly on how it is organized. In the comparison below, the two functions' scores for the same utterance differ by at most 1.25, on a scale where scores run from about -20 to +24, and 95 of the 96 predicted labels agree. Differences of this size change the predicted label only for utterances whose score is already close to the threshold. `compare_scoring_functions.py` runs both functions on the same utterances so you can see this for yourself. Whenever an optimization like this is added, it should be checked against a simple implementation in this way.

The price of the speed is code that is longer and has more places for mistakes that would produce no error message, such as reading the score at a padded position. That is the reason for keeping both versions: the simple function shows the method and serves as the reference, and the fast function does the large run.

## Files

| File | Description |
|---|---|
| `scoring_function.py` | The simple version. Defines `load_model()` and `score_utterance()`, which scores one utterance with one prompt variant. Also sets `MODEL_ID` and the default `THRESHOLD`. |
| `example_scoring.py` | Minimal runnable example: scores one utterance with one prompt variant and prints the results. |
| `scoring_function_fast.py` | The fast version. Defines `score_utterances()`, which scores many utterances with one prompt variant using prefix caching and batching. Also sets the default `BATCH_SIZE`. |
| `compare_scoring_functions.py` | Scores a sample of utterances with both functions and reports the differences in scores and in run time. |

**Inputs** of `score_utterance()`: a prompt template (the `template` of one variant from Step 1), the three pieces of text for one utterance (`teacher_text`, `lagged_text`, `student_lag_text`, the columns of the dataset), the model and tokenizer, and optionally a threshold.

**Output**: a dictionary with `logprob_0`, `logprob_1`, `score`, `probability`, and `predicted_label`.

`score_utterances()` takes the same prompt template, a table of utterances with the columns `teacher_text`, `lagged_text`, and `student_lag_text`, the model and tokenizer, and optionally a threshold and a batch size. It returns a list of such dictionaries, one per utterance, in the order of the table's rows.

## Key sections of the code

Reading the model's output for the next token:

```python
with torch.no_grad():
    logits = model(input_ids).logits        # [1, prompt length, vocabulary size]
next_token_logits = logits[0, -1].float()   # scores for the next token
```

**The lines that implement the method**:

```python
log_probs = torch.log_softmax(next_token_logits, dim=-1)
logprob_0 = log_probs[token_id_0].item()
logprob_1 = log_probs[token_id_1].item()
score = logprob_1 - logprob_0
```

`log_softmax` converts the logits into log-probabilities over the whole vocabulary. Two entries are read off and subtracted. The remaining two lines derive the other quantities:

```python
probability = 1 / (1 + math.exp(-score))
predicted_label = int(score >= threshold)
```

## Running the code

```bash
python example_scoring.py
```

The first run downloads Qwen3-8B (about 16 GB). Expected output:

```text
Prompt variant:      LONG__TLAG_SLAG__NOEX
Previous teacher:    Why did we put water in it? What was the purpose of the water in our experiment? Corbin, what was the purpose of the water in the experiment?
Student turn(s):     [Student D]: For sedimentation.
Teacher utterance:   For sedimentation? Okay, and what happened to your particles? What happened?
Human label:         1

log P('0'):          -7.5006
log P('1'):          -0.0006
score (log-odds):    7.5000   = log P('1') - log P('0')
probability of 1:    0.9994
predicted label:     1   (score >= 0.0)
P('0') + P('1'):     1.0000
```

The model puts nearly all of its probability on `1` (log P(`1`) is close to 0, so P(`1`) is close to 1). The score of 7.5 means `1` is e^7.5, roughly 1,800, times more likely than `0`. Values differ somewhat across hardware and software versions, for the reason given under "Are the scores identical?" above. To try another case, change `PROMPT_ID` and `UTTERANCE_ID` at the top of the script.

To compare the simple and fast functions:

```bash
python compare_scoring_functions.py
```

Expected output (the times depend on the computer and vary from run to run):

```text
SHORT__NOCTX__NOEX
  simple:    8.1 s     fast:    6.7 s
  largest score difference: 0.875
  same predicted label:     32 of 32

LONG__TLAG__SYNTH
  simple:   27.3 s     fast:   14.6 s
  largest score difference: 1.000
  same predicted label:     32 of 32

LONG__TLAG_SLAG__SETA
  simple:   81.7 s     fast:   42.3 s
  largest score difference: 1.250
  same predicted label:     31 of 32
```

The shortest prompt has almost no shared prefix, so the fast function gains little there. The gain grows with the length of the shared instructions and examples.

## Adapting this to your own project

- **Another model:** change `MODEL_ID`. The model's chat format is applied automatically. `enable_thinking=False` matters only for reasoning models and is ignored by chat formats that do not use it. Rerun the example and confirm that P(`0`) + P(`1`) is close to 1.
- **Other labels:** any pair of labels works if each is a single token for the model's tokenizer (the function checks this). Single digits or letters are the safest choice. The reply rule in the prompt must ask for the same labels.
- **Other placeholders:** add one argument and one `replace` line for each placeholder your templates use. In the fast version, also add the placeholder to `PLACEHOLDERS`.
- **Prompt layout and caching:** prefix caching saves the most when the part of the prompt that changes comes last, after everything that is shared. If your templates put the text to be classified before the instructions or examples, there is little shared prefix to cache.
- **Apple Silicon:** `load_model()` selects the "eager" attention routine on Apple Silicon. With PyTorch's default routine, memory use on these computers grew throughout a long run until the run failed. The two routines compute the same quantity.
- **Memory:** if the fast version runs out of memory, lower `BATCH_SIZE`. If a long run stops for any reason, Step 3 can be restarted and continues where it stopped.
- **Another threshold:** pass `threshold=` or change `THRESHOLD`. Step 4 shows how to apply a different threshold to scores that have already been saved.
- **API-based models:** some APIs return log-probabilities for the most likely next tokens. The same score can be computed from those when both labels are among the tokens returned.
