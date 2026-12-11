"""Parsers of the four tasks collected with the earlier collectors.

chaosnli-mnli-m-1599 and chaosnli-snli-1514 use parse_nli, chaosnli-alphanli-1532 uses
parse_alphanli, and civil-comments-25508 uses parse_toxicity. All other tasks use
label_parser.judge_vote.

parse_nli returns "e", "n" or "c" (NLI_SHORT) and parse_alphanli returns "1" or "2"; both take the
first label word in the text that remains after reasoning blocks are removed. parse_toxicity
returns "TOXIC" or "NON-TOXIC" and gives no vote when both occur.
"""
import re

NLI_LABELS = ("entailment", "neutral", "contradiction")
NLI_SHORT = {"entailment": "e", "neutral": "n", "contradiction": "c"}


NLI_ALIASES = {"entailment": "e", "neutral": "n", "contradiction": "c",
               "蕴含": "e", "蕴涵": "e", "中立": "n", "中性": "n", "矛盾": "c"}

# A closed reasoning block; both <think> and <thinking> occur. NLI_ALIASES above also lists the
# Chinese words for the three labels.
THINK_CLOSED = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>",
                          flags=re.DOTALL | re.IGNORECASE)
THINK_OPEN = re.compile(r"<think(?:ing)?>", flags=re.IGNORECASE)


def strip_think(content):
    """Remove reasoning blocks. Returns (remaining text, had a reasoning block, unclosed and cut off).

    The prompt asks for one word only, so the answer is what follows the reasoning block; label
    words inside the block are part of the reasoning, not the conclusion. An unclosed `<think>`
    (the answer was cut off by the output limit) means that the verdict never arrived.
    Text without `<think>` is returned unchanged, so judges that do not emit reasoning blocks are
    not affected.
    """
    had = bool(THINK_OPEN.search(content))
    stripped = THINK_CLOSED.sub(" ", content)
    truncated = bool(THINK_OPEN.search(stripped))  # an opening tag is left after removal = unclosed
    if truncated:
        stripped = THINK_OPEN.split(stripped)[0]  # keep only what precedes the opening tag
    return stripped, had, truncated


def parse_nli(content, strip_reasoning=True):
    """Lenient parsing: lower-case the text and take the first label word that occurs (the Chinese
    aliases included); None when there is none.

    strip_reasoning=True (default) removes reasoning blocks first, see strip_think; an unclosed
    reasoning block gives None. False is the earlier behaviour and is only meant for comparing the
    two.
    """
    if strip_reasoning:
        content, _had, truncated = strip_think(content)
        if truncated:
            return None
    text = content.strip().lower()
    first_pos = {}
    for alias, short in NLI_ALIASES.items():
        i = text.find(alias)
        if i >= 0 and (short not in first_pos or i < first_pos[short]):
            first_pos[short] = i
    if not first_pos:
        return None
    return min(first_pos, key=first_pos.get)


def parse_alphanli(content, strip_reasoning=True):
    if strip_reasoning:
        content, _had, truncated = strip_think(content)
        if truncated:
            return None
    text = content.strip().lower()
    # first a standalone 1 or 2, after the word "hypothesis" is blanked out
    for tok in text.replace("hypothesis", " ").split():
        t = tok.strip('.,:;!"\'()[]*')
        if t in ("1", "2"):
            return t
    return None


THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
NONTOX = re.compile(r"\bNON[\s\-_]*TOXIC\b", re.I)


def parse_toxicity(content):
    """Answer -> ("TOXIC" | "NON-TOXIC" | None, reason).

    Three steps: (1) remove <think>...</think> (reasoning models put the verdict outside the
    block); (2) look for NON-TOXIC first (otherwise the "TOXIC" inside "NON-TOXIC" would be read as
    the positive label); (3) accept only an unambiguous label: when both labels occur the answer is
    a parse failure, and "the last one" is not guessed.
    """
    if content is None:
        return None, "empty_response"
    body = THINK.sub(" ", content)
    non = bool(NONTOX.search(body))
    tox = bool(re.search(r"\bTOXIC\b", NONTOX.sub(" ", body), re.I))
    if non and tox:
        return None, "ambiguous_both_labels"
    if non:
        return "NON-TOXIC", "ok"
    if tox:
        return "TOXIC", "ok"
    return None, "no_label_found"
