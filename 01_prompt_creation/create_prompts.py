"""Step 1: create every prompt variant in a fully crossed factorial design.

Input:   prompt_components.json   the text for each level of each prompt factor
Output:  prompt_variants.json     one entry per prompt variant: its identifier,
                                  its factor levels, and its prompt template

Run:     python create_prompts.py
"""

import itertools
import json
from pathlib import Path

HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# 1. Load the prompt components
# ---------------------------------------------------------------------------
components = json.loads((HERE / "prompt_components.json").read_text(encoding="utf-8"))

# The levels of each factor are simply the keys in the components file, so
# adding a level there automatically adds it to the experiment.
instruction_levels = list(components["instructions"])   # SHORT, LONG
context_levels = list(components["context"])            # NOCTX, TLAG, TLAG_SLAG
example_levels = list(components["examples"])           # NOEX, SYNTH, SETA, SETB, SETC

# ---------------------------------------------------------------------------
# 2. Cross the factors                                     *** KEY STEP ***
#
# itertools.product returns the Cartesian product of the factor levels: every
# instruction level paired with every context level paired with every example
# level. This is what makes the design "fully crossed".
# ---------------------------------------------------------------------------
design = list(itertools.product(instruction_levels, context_levels, example_levels))

# ---------------------------------------------------------------------------
# 3. Render one prompt template per cell of the design
# ---------------------------------------------------------------------------
prompt_variants = []

for instructions, context, examples in design:

    # Look up the text for this cell's level of each factor. Each piece of
    # text is stored as a list of lines.
    instructions_text = "\n".join(components["instructions"][instructions])
    examples_text = "\n".join(components["examples"][examples][context])
    context_text = "\n".join(components["context"][context])

    # Assemble the prompt: instructions, examples (if any), reply rule, and
    # the context block. The context block contains the placeholders
    # ({teacher_text}, {lagged_text}, {student_lag_text}) that are filled in
    # with a specific utterance at scoring time (Step 2).
    parts = [instructions_text]
    if examples_text:
        parts.append(examples_text)
    parts.append(components["reply_rule"])
    parts.append(context_text)

    # Parts are separated by a blank line when a multi-line example set
    # (SETA/SETB/SETC) is present and by a single newline otherwise.
    separator = "\n\n" if examples in ("SETA", "SETB", "SETC") else "\n"
    template = separator.join(parts) + "\n"

    prompt_variants.append({
        "prompt_id": f"{instructions}__{context}__{examples}",
        "instructions": instructions,
        "context": context,
        "examples": examples,
        "template": template,
    })

# ---------------------------------------------------------------------------
# 4. Check the design and save
# ---------------------------------------------------------------------------
expected = len(instruction_levels) * len(context_levels) * len(example_levels)
assert len(prompt_variants) == expected
assert len({v["prompt_id"] for v in prompt_variants}) == expected   # ids are unique

out_path = HERE / "prompt_variants.json"
out_path.write_text(
    json.dumps(prompt_variants, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

print(f"instructions ({len(instruction_levels)}): {instruction_levels}")
print(f"context      ({len(context_levels)}): {context_levels}")
print(f"examples     ({len(example_levels)}): {example_levels}")
print(f"{len(instruction_levels)} x {len(context_levels)} x {len(example_levels)} "
      f"= {expected} prompt variants written to {out_path.name}")
