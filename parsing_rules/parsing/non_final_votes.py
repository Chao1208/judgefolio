"""Criterion for votes that are not the final verdict of the model, for the four tasks collected
with the earlier collectors (see early_parsers.py).

Such a vote was parsed without a failure, but the label was not read from the final answer. Three
causes:

  reasoning_content_only  the answer text is empty and only the reasoning field has content, so
                          the vote was read from a reasoning draft;
  verdict_only_in_think   there is a reasoning block and the verdict is only inside it (the block
                          is unclosed and cut off, or the label read after the block is removed
                          differs from the recorded one);
  truncated               finish_reason=length and neither of the above (the answer was not
                          finished after the verdict).

The cells registered under this criterion are kept in the released votes (see the README). This
module only holds the criterion; it reads no files and sends no requests.
"""
from __future__ import annotations

KINDS = ("reasoning_content_only", "verdict_only_in_think", "truncated")


def classify(label, content, *, from_reasoning, finish_reason, verdict_outside_think,
             had_think, unclosed_think):
    """Is the vote of this cell a final verdict? -> None (yes) or the kind (no).

    The caller computes, with the parser of the task:
      from_reasoning          label_parser.answer_from_reasoning(response);
      verdict_outside_think   the label parsed after reasoning blocks are removed (None when there
                              is none);
      had_think, unclosed_think  the last two return values of early_parsers.strip_think(content).
    The order matters: the fallback to a reasoning draft comes first (that cell has no answer text
    at all), then the reasoning block, and truncation last. The other way round, a vote read inside
    a reasoning block would be recorded as truncated.
    """
    if from_reasoning:
        return "reasoning_content_only"
    if had_think and (unclosed_think or verdict_outside_think != label):
        return "verdict_only_in_think"
    if finish_reason == "length":
        return "truncated"
    return None
