"""Step 2: use an LLM as a binary classifier by reading token log-probabilities.

This file defines two functions:

    load_model()        load Qwen3-8B and its tokenizer (do this once)
    score_utterance()   score ONE utterance with ONE prompt variant

Instead of letting the model generate text and parsing its reply, we run the
model once, look at its probability distribution over the next token, and
compare the log-probability of the token "1" with that of the token "0".

See example_scoring.py for a minimal runnable example.
"""

import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"

# Classification threshold on the continuous score (a log-odds).
# A score of 0 means P(1) = P(0), i.e. a probability of 0.5.
THRESHOLD = 0.0


def load_model(model_id=MODEL_ID):
    """Load the model and tokenizer. Returns (model, tokenizer)."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():   # Apple Silicon
        device = "mps"
    else:
        device = "cpu"

    # On Apple Silicon, PyTorch's default attention routine holds on to memory
    # for every new input size, and a long run eventually runs out of memory.
    # The "eager" attention routine computes the same thing without that
    # problem. On other devices we keep the default (None).
    attention = "eager" if device == "mps" else None

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation=attention
    )
    model = model.to(device)
    model.eval()   # inference mode: we never train the model
    return model, tokenizer


def score_utterance(prompt_template, teacher_text, lagged_text, student_lag_text,
                    model, tokenizer, threshold=THRESHOLD):
    """Score one utterance with one prompt variant.

    prompt_template    the "template" of one prompt variant from Step 1
    teacher_text       the utterance to classify
    lagged_text        the previous teacher utterance
    student_lag_text   the student turn(s) between the two teacher utterances
    model, tokenizer   from load_model()
    threshold          score at or above which the predicted label is 1

    Returns a dict with logprob_0, logprob_1, score, probability, and
    predicted_label.
    """

    # 1. Construct the final prompt by filling in the placeholders. A template
    #    only contains the placeholders its context level uses, so the
    #    template itself determines how much context the model sees. Replacing
    #    a placeholder that is not in the template does nothing.
    prompt = prompt_template.replace("{teacher_text}", teacher_text)
    prompt = prompt.replace("{lagged_text}", lagged_text)
    prompt = prompt.replace("{student_lag_text}", student_lag_text)

    # 2. Wrap the prompt in the model's chat format, ending at the point where
    #    the model's reply begins (add_generation_prompt=True). Qwen3 is a
    #    "thinking" model: enable_thinking=False makes the very next token the
    #    answer itself rather than the start of a reasoning block.
    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = tokenizer(
        chat_prompt, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(model.device)

    # 3. Identify the token ids of the two labels. Each label must be a single
    #    token in the model's vocabulary.
    ids_0 = tokenizer.encode("0", add_special_tokens=False)
    ids_1 = tokenizer.encode("1", add_special_tokens=False)
    assert len(ids_0) == 1 and len(ids_1) == 1, "labels must be single tokens"
    token_id_0, token_id_1 = ids_0[0], ids_1[0]

    # 4. Run the model once. No text is generated: we only need the model's
    #    scores (logits) for the token that would come next.
    with torch.no_grad():
        logits = model(input_ids).logits        # [1, prompt length, vocabulary size]
    next_token_logits = logits[0, -1].float()   # scores for the next token

    # ======================================================================
    # KEY STEP: log-probability scoring
    #
    # log_softmax turns the logits into log-probabilities over the whole
    # vocabulary. We read off the two entries for the label tokens and take
    # their difference:
    #
    #     score = log P("1") - log P("0")
    # ======================================================================
    log_probs = torch.log_softmax(next_token_logits, dim=-1)
    logprob_0 = log_probs[token_id_0].item()
    logprob_1 = log_probs[token_id_1].item()
    score = logprob_1 - logprob_0

    # 5. The score is a log-odds. The logistic function converts it into the
    #    probability of "1" given that the answer is either "0" or "1".
    probability = 1 / (1 + math.exp(-score))

    # 6. Convert the continuous score into a binary prediction.
    predicted_label = int(score >= threshold)

    return {
        "logprob_0": logprob_0,
        "logprob_1": logprob_1,
        "score": score,
        "probability": probability,
        "predicted_label": predicted_label,
    }
