"""Step 2 (fast version): score MANY utterances with one prompt variant.

score_utterances() computes exactly the same quantities as score_utterance()
in scoring_function.py, but much faster, by combining two techniques:

    Prefix caching   The beginning of the prompt (instructions and examples)
                     is the same for every utterance. The model processes it
                     once, and the result is reused for all utterances.

    Batching         Several utterances are scored in one model call instead
                     of one call each.

Read scoring_function.py first: it shows the method itself in its simplest
form. This file only changes how the work is organized. The lines that turn
the model's output into a score are the same in both files.
"""

import copy
import gc

import torch

from scoring_function import THRESHOLD

# Number of utterances scored per model call. Lower it if you run out of memory.
BATCH_SIZE = 16

PLACEHOLDERS = ["{teacher_text}", "{lagged_text}", "{student_lag_text}"]


def free_memory(device):
    """Release memory that is no longer in use back to the GPU."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def score_utterances(prompt_template, utterances, model, tokenizer,
                     threshold=THRESHOLD, batch_size=BATCH_SIZE):
    """Score every utterance in `utterances` with one prompt variant.

    prompt_template    the "template" of one prompt variant from Step 1
    utterances         DataFrame with the columns teacher_text, lagged_text,
                       and student_lag_text (one row per utterance)
    model, tokenizer   from load_model() in scoring_function.py
    threshold          score at or above which the predicted label is 1
    batch_size         number of utterances per model call

    Returns a list with one dict per utterance, in the same order as the rows
    of `utterances`. Each dict has logprob_0, logprob_1, score, probability,
    and predicted_label.
    """
    device = model.device

    # ------------------------------------------------------------------
    # 1. Wrap the template in the model's chat format, with the
    #    placeholders still in place (same settings as the simple version).
    # ------------------------------------------------------------------
    chat_template = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_template}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    # ------------------------------------------------------------------
    # 2. Split the prompt into a PREFIX and a SUFFIX.
    #
    #    prefix   everything before the line with the first placeholder:
    #             the instructions and examples. Identical for every
    #             utterance.
    #    suffix   the rest: the context block with the placeholders, and
    #             the end of the chat format. Different for every utterance.
    # ------------------------------------------------------------------
    first_placeholder = min(
        chat_template.find(p) for p in PLACEHOLDERS if p in chat_template
    )
    split_at = chat_template.rfind("\n", 0, first_placeholder) + 1   # start of that line
    prefix = chat_template[:split_at]
    suffix_template = chat_template[split_at:]

    # ==================================================================
    # 3. PREFIX CACHING: run the model over the prefix ONCE.
    #
    #    use_cache=True makes the model return its internal state for the
    #    prefix tokens (the "key-value cache"). Given this cache, the model
    #    can continue from the end of the prefix without reading it again.
    # ==================================================================
    prefix_ids = tokenizer(
        prefix, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)
    prefix_length = prefix_ids.shape[1]

    with torch.no_grad():
        prefix_cache = model(prefix_ids, use_cache=True).past_key_values

    # ------------------------------------------------------------------
    # 4. Fill in the suffix for every utterance.
    # ------------------------------------------------------------------
    suffixes = []
    for _, utterance in utterances.iterrows():
        suffix = suffix_template.replace("{teacher_text}", utterance["teacher_text"])
        suffix = suffix.replace("{lagged_text}", utterance["lagged_text"])
        suffix = suffix.replace("{student_lag_text}", utterance["student_lag_text"])
        suffixes.append(suffix)

    # Token ids of the two labels (same as the simple version).
    ids_0 = tokenizer.encode("0", add_special_tokens=False)
    ids_1 = tokenizer.encode("1", add_special_tokens=False)
    assert len(ids_0) == 1 and len(ids_1) == 1, "labels must be single tokens"
    token_id_0, token_id_1 = ids_0[0], ids_1[0]

    # Batches are most efficient when the utterances in them have similar
    # lengths, so we process the utterances from shortest to longest. Each
    # result is stored at the utterance's original position.
    order = sorted(range(len(suffixes)), key=lambda i: len(suffixes[i]))
    results = [None] * len(suffixes)

    # ==================================================================
    # 5. BATCHING: score batch_size utterances per model call.
    # ==================================================================
    tokenizer.padding_side = "right"

    for start in range(0, len(order), batch_size):
        batch_positions = order[start:start + batch_size]
        n = len(batch_positions)

        # Suffixes in a batch have different lengths. The tokenizer pads the
        # shorter ones at the end so they form a rectangle, and returns an
        # attention mask (1 = real token, 0 = padding) so that the model
        # ignores the padding.
        batch = tokenizer(
            [suffixes[i] for i in batch_positions],
            return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(device)

        # Give every utterance in the batch its own copy of the prefix cache.
        batch_cache = copy.deepcopy(prefix_cache)
        batch_cache.batch_repeat_interleave(n)

        # The model must attend to the prefix (all real tokens) and to the
        # real tokens of each suffix.
        attention_mask = torch.cat(
            [torch.ones(n, prefix_length, dtype=torch.long, device=device),
             batch.attention_mask],
            dim=1,
        )

        # Run the model on the suffixes only, continuing from the cached prefix.
        # use_cache=False: we do not need a new cache back from this call.
        with torch.no_grad():
            logits = model(
                input_ids=batch.input_ids,
                attention_mask=attention_mask,
                past_key_values=batch_cache,
                use_cache=False,
            ).logits                                  # [n, suffix length, vocabulary size]

        # Because of the padding, the last real token is at a different
        # position for each utterance. Read each utterance's logits there.
        last_token = batch.attention_mask.sum(dim=1) - 1
        next_token_logits = logits[torch.arange(n, device=device), last_token].float()

        # ==============================================================
        # KEY STEP: log-probability scoring (same as the simple version,
        # applied to n utterances at once)
        #
        #     score = log P("1") - log P("0")
        # ==============================================================
        log_probs = torch.log_softmax(next_token_logits, dim=-1)
        logprob_0 = log_probs[:, token_id_0]
        logprob_1 = log_probs[:, token_id_1]
        score = logprob_1 - logprob_0
        probability = torch.sigmoid(score)   # 1 / (1 + exp(-score))

        for j, i in enumerate(batch_positions):
            results[i] = {
                "logprob_0": logprob_0[j].item(),
                "logprob_1": logprob_1[j].item(),
                "score": score[j].item(),
                "probability": probability[j].item(),
                "predicted_label": int(score[j].item() >= threshold),
            }

        # Free this batch's memory before starting the next batch.
        del batch_cache, logits, log_probs
        free_memory(device)

    del prefix_cache
    free_memory(device)

    return results
