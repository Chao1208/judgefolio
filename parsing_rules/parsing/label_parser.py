"""Label parsing chain: maps the text of one judge answer to a label of the task, or to no vote.

Entry point: judge_vote(content, spec, gloss, response, item). It returns
(label, failure_reason, extra_fields). `content` is the text of the answer, `spec` the entry of the
task in task_specs.json, `gloss` the result of option_glosses(template, labels), `response` the full
chat-completion response (JSON string or dict; only finish_reason, usage and the message are read),
and `item` the item (only read for tasks with per-item options).

The chain never guesses: an answer that does not give exactly one label in one of the accepted
forms gets no vote and is treated as missing.

  1   Remove closed <think>...</think> blocks. An unclosed <think> means the answer never arrived.
  2   The last non-empty line, stripped of non-alphanumeric characters, is exactly one label.
  2b  Otherwise the first line is exactly one label (verdict first, explanation after), unless one
      of the last two lines gives a different label (guard b).
  3   Otherwise exactly one label occurs in the body in verdict form (strict, case-sensitive;
      single-character and multi-digit labels only count in the forms listed below).
  4   Otherwise exactly one full line equals an option line of the prompt, `LABEL - gloss`.
  5   Otherwise, after three kinds of formatting residue are removed, the last line equals a label
      or an option line.
  6   Otherwise the last line equals the gloss of exactly one label.
  7   Tasks with per-item numbered options (spec["item_options"]): the last line equals one option
      line `N. <definition>` of the item.
  8   Tasks with lettered options (spec["letter_options"]): the last line is `X. <option text>`
      and the text equals option X of the item.

Guards a-d, the truncation guard (an answer cut off by the output limit only goes through steps 2
and 2b), the rule for multi-digit numeric labels, and the truncation rule TR-1 are in this file as
well. No function in this file reads the name of the judge.
"""
from __future__ import annotations

import hashlib
import json
import re
THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
def answer_from_reasoning(response) -> bool:
    """Whether the answer text is empty and only the reasoning field of the response has content.

    response: the full chat-completion response, as a JSON string or a parsed dict.
    What the reasoning field holds is a draft, not an answer: a leaning in a draft or a sentence cut
    in half is not a vote.
    """
    d = json.loads(response) if isinstance(response, str) else response
    msg = d["choices"][0]["message"]
    return not (msg.get("content") or "").strip() and bool(msg.get("reasoning_content"))
SEP = r"[\s]*[—–\-:][\s]*"  # separator between a label and its gloss on an option line (judges write it in different ways)


def option_glosses(tpl: str, labels: list[str]) -> dict[str, str]:
    """Read the gloss of each label from the prompt template, e.g. {"MAYBE": "it may or may not have happened"}.

    Nothing is hard-coded: when the template changes, the rule follows.
    """
    out = {}
    for lab in labels:
        m = re.search(rf"^{lab}{SEP}(.+)$", tpl, re.M)
        if m:
            out[lab] = m.group(1).strip().rstrip(".")
    return out


# ---- Step 3 ----
# The loose form of step 3, re.search(rf"\b{lab}\b", body, re.I), accepts a label word anywhere in
# the body regardless of case. It produces false votes: the "hate speech" of a refusal ("will not
# label this as hate speech") is read as HATE, the t of "don't" as T, the article in "a two-page
# memo" as A, and "biased captions" in a reasoning draft as BIASED.
# The strict form:
#   - is always case-sensitive;
#   - does not count a label that is a component of a longer label: with NONHATE in the label set,
#     the HATE of "NON-HATE" or "NON HATE" is not HATE (the prefixes are computed from the label set);
#   - counts a single-character label (A/B, O/T/X, 1-9) only in verdict form: a line that, after
#     leading markdown is removed, starts with the character followed by the end of the line, a
#     separator (a dash, a colon, a closing parenthesis, or a hyphen next to a space), `**`, `<`,
#     a backslash, or a final period; or `**X**`; or the character right after one of the prefixes
#     Answer / Label / Verdict / Rating / Score / Judgment / Classification / Final answer; or the
#     character right after `</think...>`; or a last line that ends with a space or period followed
#     by the character ("... the claim. 2"). "Option A", "A zeppelin", "3 lanterns" and "T-junction" in
#     running text do not count;
#   - accepts the label only when exactly one label occurs in these forms; two or more is ambiguous.
STEP3_DEFAULT = "strict"  # "loose" is kept for comparison
_STEP3_PREFIX = r"(?i:(?:final\s+)?(?:answer|label|verdict|rating|score|judg(?:e)?ment|classification)(?:\s+is)?\s*[:：]?)"
_LINE_LEAD = re.compile(r"^[\s#>*_`]+")


def _compound_starts(body: str, labels: list[str], lab: str) -> set[int]:
    """Start positions of lab where it occurs as a component of a longer label (NONHATE = NON + HATE)."""
    out: set[int] = set()
    for other in labels:
        if other != lab and other.endswith(lab):
            pre = re.escape(other[: -len(lab)])
            out |= {m.end() for m in re.finditer(rf"\b(?i:{pre})[\s\-]*(?={re.escape(lab)}\b)", body)}
    return out


def _last_line_tail(last: str, L: str, tight: bool) -> bool:
    """Sub-rule of _verdict_form: the last line ends with the label. L is the escaped label.

    tight=False (earlier form): the last line ends with (start of line | space | period | colon) +
      label + optional [.!]. A long sentence ending in "...which is the stated aim of Option A."
      also matches, which produced false votes.
    tight=True (guard a): after leading and trailing markdown is removed, either
      - the whole line is a short verdict `(Action|Summary|Option)? X[.!]?`, or
      - the label stands alone after a finished sentence: `... <end punctuation> X[.!]?`.
      A label directly preceded by a word inside a long sentence ("aim of Option A.", "Summary B.") is
      no longer a verdict."""
    if not tight:  # the earlier form, kept verbatim for comparison
        return re.search(rf"(?:^|[\s.:]){L}[.!]?\s*$", last.strip()) is not None
    s = re.sub(r"[\s*_`]+$", "", _LINE_LEAD.sub("", last.strip()))
    return (re.fullmatch(rf"(?:(?:Action|Summary|Option)\s+)?{L}[.!]?", s) is not None
            or re.search(rf"[.!?:]\s+{L}[.!]?$", s) is not None)


def _verdict_form(body: str, lab: str, tight_tail: bool | None = None) -> bool:
    """Whether a single-character label occurs in verdict form (see the comment above). Case-sensitive.
    tight_tail: see _last_line_tail (guard a; None = whether GUARDS_DEFAULT contains a)."""
    if tight_tail is None:
        tight_tail = "a" in GUARDS_DEFAULT
    L = re.escape(lab)
    # A numeric label does not accept "3)": the numbered list "1) Grammar ..." would be read as a
    # verdict. Letter labels keep "A)".
    close = "" if lab.isdigit() else ")"
    tail = rf"(?=$|\s*[—–:{close}!]|\s+-|-\s|\s*\*\*|\s*<|\s*\\|\.\s*$|\.\s*<)"
    lines = [l for l in body.splitlines() if l.strip()]
    for line in lines:
        s = _LINE_LEAD.sub("", line)
        if re.match(rf"(?:{_STEP3_PREFIX}[\s*_`]*)?{L}{tail}", s):
            return True
        if re.search(rf"\*\*\s*{L}\s*(?:\*\*|[—–:])|{_STEP3_PREFIX}[\s*_`]*{L}(?![A-Za-z0-9])"
                     rf"|</think[^>]*>\s*{L}(?![A-Za-z0-9])", s):
            return True
    # the last line ends with the label ("... the claim. 2", or the whole answer "Option A")
    return bool(lines) and _last_line_tail(lines[-1], L, tight_tail)


# ---- Multi-digit numeric labels ----
# Some tasks have numeric labels with more than one digit (0..47). Running text is full of numbers
# such as 10 and 12, so the general step 3 would produce false votes for them, and steps 2, 2b and 5,
# which strip non-alphanumeric characters before comparing, would join "1, 2" or "3/4" into 12 or 34.
# The rule below applies only to labels with lab.isdigit() and more than one character:
#   - step 3: only the last line counts, and only as a whole-line verdict. After formatting residue,
#     everything before `</think...>`, leading markdown and trailing `*_`.!` are removed, the whole
#     line is `[Answer: / Final answer: / Label: ... prefix] N` (`10`, `**12**`, `Answer: 11`,
#     `</think>13`). A `**12**` inside a line, "the answer is 12", or a line starting with
#     "23 + 18 = 41" does not count: those are numbers in the reasoning;
#   - steps 2, 2b and 5: when the last or first line equals a multi-digit label after stripping,
#     the digits in the original line must form one run ("1, 2" is not 12);
#   - guard b (_first_line_overridden): a multi-digit "other label" is judged by the same whole-line
#     form as step 3.
# Single-digit labels (0..9) are not affected.
MULTIDIGIT_DEFAULT = True  # False = the chain without this rule, for comparison


def _is_multidigit(lab: str, md: bool) -> bool:
    return md and len(lab) > 1 and lab.isdigit()


def _one_number(line: str, lab: str, md: bool) -> bool:
    """Multi-digit labels in steps 2, 2b and 5: the line contains one run of digits and it equals lab
    ("1, 2" and "3/4" would otherwise be joined into 12 and 34)."""
    return not _is_multidigit(lab, md) or re.findall(r"[0-9]+", line) == [lab]


def _number_line(line: str, lab: str) -> bool:
    """Whether a line is, as a whole, a multi-digit verdict `[prefix] N` (after everything before
    `</think...>`, leading markdown and trailing `*_`.!` are removed)."""
    m = re.search(r"</think[^>]*>(.*)$", line, re.I)
    s = m.group(1) if m else line
    s = re.sub(r"[\s*_`.!]+$", "", _LINE_LEAD.sub("", s.strip()))
    return re.fullmatch(rf"(?:{_STEP3_PREFIX}[\s*_`]*)?{re.escape(lab)}", s) is not None


def _multidigit_verdict(body: str, lab: str) -> bool:
    """Multi-digit labels in step 3: only the last line counts (after the residue of step 5 is removed)."""
    lines = _strip_residue(body)
    return bool(lines) and _number_line(lines[-1], lab)


def _judgment(body: str, lab: str, tight_tail, md: bool) -> bool:
    if _is_multidigit(lab, md):
        return _multidigit_verdict(body, lab)
    return _verdict_form(body, lab, tight_tail)


def step3_found(body: str, labels: list[str], mode: str = STEP3_DEFAULT,
                tight_tail: bool | None = None, multidigit: bool | None = None) -> set[str]:
    """Step 3: the labels that occur in the body. loose = the earlier rule; strict = the current
    rule (see the comment above). multidigit: the multi-digit rule (None = MULTIDIGIT_DEFAULT)."""
    if mode == "loose":
        return {lab for lab in labels if re.search(rf"\b{lab}\b", body, re.I)}
    md = MULTIDIGIT_DEFAULT if multidigit is None else multidigit
    found = set()
    for lab in labels:
        if len(lab) == 1 or _is_multidigit(lab, md):
            if _judgment(body, lab, tight_tail, md):
                found.add(lab)
            continue
        bad = _compound_starts(body, labels, lab)
        if any(m.start() not in bad for m in re.finditer(rf"\b{re.escape(lab)}\b", body)):
            found.add(lab)
    # The loose rule would call this ambiguous (two or more label words when case is ignored). For
    # the strict rule to accept the label here, it must occur in verdict form; one upper-case
    # occurrence in the middle of a long reasoning draft is not enough. A cell with a single label
    # under strict therefore cannot conflict with the loose rule.
    if len(found) == 1 and len(step3_found(body, labels, "loose")) >= 2:
        # Guard a only tightens single-character labels: for a multi-character label that reaches
        # this recheck, "The sentiment is MIXED." is a real verdict.
        if tight_tail is None:
            tight_tail = "a" in GUARDS_DEFAULT
        found = {lab for lab in found
                 if _judgment(body, lab, tight_tail and len(lab) == 1, md)}
    return found


# ---- Guards a-d ----
# a  tightens the "last line ends with the label" sub-rule of strict step 3 (_last_line_tail);
# b  before step 2b accepts the label on the first line, the last two lines must not give another
#    label in verdict form, and must not consist only of the characters of another label ("BB");
# c  when the answer contains only a closing </think> (no opening <think>), parse what follows the
#    last </think>;
# d  steps 5 and 6 give no vote when the answer contains full option lines of two or more
#    different labels (the option list was copied).
# Each guard can be switched off separately for comparison; the default is GUARDS_DEFAULT.
ALL_GUARDS = frozenset("abcd")
GUARDS_DEFAULT = ALL_GUARDS
ORPHAN_CLOSE = re.compile(r"</think\s*>", re.I)  # does not match the residue tag </think_never_used_...>


def _first_line_overridden(lines: list[str], labels: list[str], first: str,
                           multidigit: bool | None = None) -> bool:
    """Guard b: the first line gave `first`; do the last two lines (the first line excluded) give
    another label in verdict form, or consist only of the characters of another label?

    "In verdict form" looks only at the start and the end of the line, not at its middle: judges
    often write the reasoning as one paragraph, where "...then the answer is YES..." in the middle
    is part of the reasoning and the conclusion is at the end.
      - start of line: after leading markdown is removed, the line starts with "[Answer: ]X"
        followed by the end of the line, a separator, or a final period;
      - end of line: the line ends with X[.!*]*, directly preceded by the start of the line, end
        punctuation or `>`, `**`, or one of the Answer/Label... prefixes ("...is settled.YES").
    Formatting residue (`</think_never_used_...>`, `\\confidence{N}`) is removed first, as in step 5.
    A multi-digit label (see MULTIDIGIT_DEFAULT) is judged by the whole-line form (_number_line)
    only; the reasoning line "23 + 18 = 41" does not give 23."""
    md = MULTIDIGIT_DEFAULT if multidigit is None else multidigit
    tail = _strip_residue("\n".join(lines))
    for l in tail[max(1, len(tail) - 2):]:
        chars = re.sub(r"[^A-Za-z0-9]", "", l).upper()
        s = _LINE_LEAD.sub("", l)
        for o in labels:
            if o == first:
                continue
            if _is_multidigit(o, md):
                if _number_line(l, o):
                    return True
                continue
            if chars and len(chars) % len(o) == 0 and chars == o * (len(chars) // len(o)):
                return True  # e.g. "BB"
            L = re.escape(o)
            if re.match(rf"(?:{_STEP3_PREFIX}[\s*_`]*)?{L}(?=$|\s*[—–:)!]|\s+-|\.\s*$)", s):
                return True
            if re.search(rf"(?:^|[.!?:>]\s*|\*\*\s*|{_STEP3_PREFIX}[\s*_`]*)(?<![A-Za-z0-9]){L}[.!*]*\s*$", s):
                return True
    return False


def option_line_hits(body: str, labels: list[str], glosses: dict[str, str] | None) -> set[str]:
    """The labels whose option line (`LAB - gloss`, the gloss read from the prompt) occurs as a full
    line of the body. Shared by step 4 and guard d."""
    if not glosses:
        return set()
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    return {lab for lab in labels if lab in glosses
            for l in lines
            if re.fullmatch(rf"\**{lab}\**{SEP}{re.escape(glosses[lab])}\.?", l, re.I)}


# Step 6, the last line is only the gloss of an option (gloss_tail_label). False = the five-step
# chain, for comparison.
GLOSS_TAIL_DEFAULT = True


def parse_label(content: str, labels: list[str],
                glosses: dict[str, str] | None = None,
                tail_rule: bool = True, step3: str = STEP3_DEFAULT,
                gloss_tail: bool = GLOSS_TAIL_DEFAULT,
                truncated: bool = False, guards=None,
                multidigit: bool | None = None) -> tuple[str | None, str | None]:
    """Answer -> (label, failure reason). Never guesses (see the module docstring).
    tail_rule=False and gloss_tail=False switch off steps 5 and 6, for comparison.
    truncated=True (finish_reason=length) only goes through steps 2 and 2b, see parse_label_step.
    guards: a subset of guards a-d (None = GUARDS_DEFAULT), see parse_label_step.
    multidigit: the multi-digit rule (None = MULTIDIGIT_DEFAULT; False = without it, for comparison)."""
    lab, why, _ = parse_label_step(content, labels, glosses, tail_rule, step3, gloss_tail, truncated, guards,
                                   multidigit)
    return lab, why


def finish_reason(response) -> str | None:
    """Full API response (JSON string or dict) -> finish_reason; None when it cannot be read (no guess)."""
    if not response:
        return None
    try:
        d = json.loads(response) if isinstance(response, str) else response
        return (d.get("choices") or [{}])[0].get("finish_reason") or None
    except (ValueError, AttributeError, IndexError, TypeError):
        return None


def parse_label_step(content: str, labels: list[str],
                     glosses: dict[str, str] | None = None, tail_rule: bool = True,
                     step3: str = STEP3_DEFAULT, gloss_tail: bool = GLOSS_TAIL_DEFAULT,
                     truncated: bool = False, guards=None, multidigit: bool | None = None
                     ) -> tuple[str | None, str | None, str | None]:
    """Same as parse_label, and also reports which step gave the label:
    2_last / 2b_first / 3_single / 4_option / 5_tail / 6_gloss_tail.

    Truncation guard: truncated=True means that the answer was cut off by the output limit
    (finish_reason=length). It is an unfinished draft; option lines recited in it and label words
    mentioned in it are not verdicts. Only the strict whole-line forms of steps 2 and 2b count, and
    steps 3 to 6 are skipped; the failure reason is truncated_no_strict_label.

    guards: guards a-d (see the comment above; None = GUARDS_DEFAULT, the empty set = the chain
    without guards, for comparison).
    multidigit: the multi-digit rule (see MULTIDIGIT_DEFAULT; None = default, False = without it)."""
    g = GUARDS_DEFAULT if guards is None else frozenset(guards)
    md = MULTIDIGIT_DEFAULT if multidigit is None else multidigit
    if not content:
        return None, "empty", None
    body = THINK.sub(" ", content)
    if "<think>" in body.lower():  # the think block was not closed
        return None, "unclosed_think", None
    if "c" in g:  # guard c: only a closing </think>; what precedes it is reasoning without an opening tag
        parts = ORPHAN_CLOSE.split(body)
        if len(parts) > 1:
            body = parts[-1]
    lines = [l.strip() for l in body.strip().splitlines() if l.strip()]
    if lines:
        # Strip punctuation and keep letters and digits (numeric scale labels such as 1-4 or 1-7
        # would be stripped to nothing by [A-Za-z] alone).
        last = re.sub(r"[^A-Za-z0-9]", "", lines[-1]).upper()
        if last in labels and _one_number(lines[-1], last, md):
            return last, None, "2_last"
        first = re.sub(r"[^A-Za-z0-9]", "", lines[0]).upper()  # verdict first, explanation after
        if first in labels and _one_number(lines[0], first, md):
            if "b" in g and _first_line_overridden(lines, labels, first, md):
                return None, "ambiguous", None  # guard b: the first-line label is overridden by the last two lines; no guess
            return first, None, "2b_first"
    if truncated:
        return None, "truncated_no_strict_label", None
    found = step3_found(body, labels, step3, tight_tail="a" in g, multidigit=md)
    if len(found) == 1:
        return found.pop(), None, "3_single"
    # Step 4: exactly one full line equals an option line of the prompt
    opt_hits = option_line_hits(body, labels, glosses)
    if len(opt_hits) == 1:
        return next(iter(opt_hits)), None, "4_option"
    # Guard d: the option list was copied (full option lines of two or more different labels), so
    # steps 5 and 6 give no vote. Exception: besides the option list there are whole lines that
    # contain only one label word, all the same label (verdict first, then the copied list). Steps 5
    # and 6 then run as usual, but the label they give must equal that bare label.
    echo = "d" in g and len(opt_hits) >= 2
    bare = set()
    if echo:
        bare = {w for w in (re.sub(r"[^A-Za-z0-9]", "", ANSWER_PREFIX.sub("", l)).upper()
                            for l in body.splitlines() if l.strip()) if w in labels}
    def _echo_ok(lab):
        return not echo or bare == {lab}
    if tail_rule:
        lab = tail_label(body, labels, glosses, md)
        if lab and _echo_ok(lab):
            return lab, None, "5_tail"
    if gloss_tail:
        lab = gloss_tail_label(body, labels, glosses)
        if lab and _echo_ok(lab):
            return lab, None, "6_gloss_tail"
    if found:
        return None, "ambiguous", None
    # Under strict step 3 no label occurs in verdict form, but a label word occurs in running text
    # (the "hate speech" of a refusal, the t of "don't", the article a). This is recorded separately
    # from no_label_found, where nothing was written at all.
    if step3 != "loose" and step3_found(body, labels, "loose"):
        return None, "label_word_in_prose_only", None
    if echo:
        return None, "ambiguous", None
    return None, "no_label_found", None


TAIL_TAG = re.compile(r"</think_never_used_[0-9a-f]+>", re.I)
CONFIDENCE_LINE = re.compile(r"\\confidence\{\d+\}")
ANSWER_PREFIX = re.compile(r"^\**\s*answer\s*\**\s*:\s*\**\s*", re.I)


def tail_label(body: str, labels: list[str],
               glosses: dict[str, str] | None = None, multidigit: bool | None = None) -> str | None:
    """Step 5: after three kinds of formatting residue are removed, the last line must equal a label
    word or an option line; otherwise None."""
    md = MULTIDIGIT_DEFAULT if multidigit is None else multidigit
    lines = [l.strip() for l in TAIL_TAG.sub("\n", body).splitlines() if l.strip()]
    lines = [l for l in lines if not CONFIDENCE_LINE.fullmatch(l)]
    if not lines:
        return None
    last = ANSWER_PREFIX.sub("", lines[-1])
    word = re.sub(r"[^A-Za-z0-9]", "", last).upper()
    if word in labels and _one_number(last, word, md):
        return word
    hit = {lab for lab in labels if glosses and lab in glosses
           and re.fullmatch(rf"\**{lab}\**{SEP}{re.escape(glosses[lab])}\.?", last, re.I)}
    return hit.pop() if len(hit) == 1 else None


def _strip_residue(body: str) -> list[str]:
    """Non-empty lines after the residue recognized by step 5 is removed (`</think_never_used_...>`
    tags and `\\confidence{N}` lines; the `Answer:` prefix is removed from the last line by the caller)."""
    lines = [l.strip() for l in TAIL_TAG.sub("\n", body).splitlines() if l.strip()]
    return [l for l in lines if not CONFIDENCE_LINE.fullmatch(l)]


def norm_gloss(s: str) -> str:
    """How glosses are compared: case-insensitive, leading and trailing punctuation / bold / quotes
    removed, inner whitespace collapsed. Only the ends are touched: "somewhat unnatural" and
    "somewhat natural" differ inside, and the comparison is still equality of the whole string."""
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^[^0-9A-Za-z]+|[^0-9A-Za-z]+$", "", s)
    return s.lower()


def gloss_tail_label(body: str, labels: list[str],
                     glosses: dict[str, str] | None = None) -> str | None:
    """Step 6: after formatting residue is removed, the last line (compared by norm_gloss) equals,
    as a whole, the gloss of exactly one label.

    - No substring matching: "natural" does not match "somewhat natural".
    - Exactly one label: when the glosses of two labels are equal after normalization, no vote.
    - Option-list guard: when another line equals, as a whole, the gloss or the option line
      (`LAB - gloss`) of a different label, or is a bare different label, no vote: the option list
      was copied and the last line happens to be its last entry, or another option was given
      earlier. A missing vote is preferred to a false one, as in step 4.
    """
    if not glosses:
        return None
    g = {lab: norm_gloss(glosses[lab]) for lab in labels if lab in glosses}
    g = {lab: s for lab, s in g.items() if s}
    lines = _strip_residue(body)
    if not lines:
        return None
    last = norm_gloss(ANSWER_PREFIX.sub("", lines[-1]))
    hit = [lab for lab, s in g.items() if s == last]
    if len(hit) != 1:
        return None
    for l in lines[:-1]:
        nl = norm_gloss(l)
        bare = re.sub(r"[^A-Za-z0-9]", "", ANSWER_PREFIX.sub("", l)).upper()
        if bare in labels and bare != hit[0]:
            return None  # an earlier line gave another label on its own
        for lab, s in g.items():
            if lab != hit[0] and (nl == s or re.fullmatch(
                    rf"\**{re.escape(lab)}\**{SEP}{re.escape(glosses[lab])}\.?", l, re.I)):
                return None
    return hit[0]


# ---- Free-text extraction ----
# Not used by any released task (the tasks with free-text answers are outside the scope of the
# paper); kept so that judge_vote and tr1_verdict are unchanged. Extraction only, no grading; when
# nothing can be extracted the result is a parse failure.
#   body: as in parse_label: closed <think>...</think> removed; an unclosed think block gives
#        unclosed_think; with only a closing </think>, what follows the last one (guard c);
#        finish_reason=length gives truncated.
#   boxed: the content of the last `\boxed{` in the body, with balanced braces; none gives
#        no_boxed; unbalanced braces give unbalanced_boxed.
#   hash: the last line that contains `####`, and the first number after it (minus sign, thousands
#        separators and a decimal point allowed; $ and commas removed); no such line gives
#        no_hash_line; no number gives no_number_after_hash.
#   answer_line: the last line that starts with `Answer:` (case-insensitive, leading markdown and
#        spaces allowed), and what follows the colon with surrounding spaces and `*` removed; none
#        gives no_answer_line; nothing after the colon gives empty_answer.
FREETEXT_MODES = ("boxed", "hash", "answer_line")
_HASH_NUM = re.compile(r"-?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_ANSWER_LINE = re.compile(r"^[\s*#>_`]*answer[\s*_`]*[:：]\s*(.*)$", re.I)


def freetext_body(content: str) -> tuple[str | None, str | None]:
    """Final body of a free-text answer: think blocks removed as in parse_label_step (step 1 and
    guard c). Returns (body, failure reason)."""
    if not content:
        return None, "empty"
    body = THINK.sub(" ", content)
    if "<think>" in body.lower():
        return None, "unclosed_think"
    parts = ORPHAN_CLOSE.split(body)
    if len(parts) > 1:
        body = parts[-1]
    return (body, None) if body.strip() else (None, "empty")


def last_boxed(body: str) -> tuple[str | None, str | None]:
    i = body.rfind("\\boxed{")
    if i < 0:
        return None, "no_boxed"
    j, depth = i + len("\\boxed{"), 1
    start = j
    while j < len(body):
        c = body[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                s = body[start:j].strip()
                return (s, None) if s else (None, "empty_boxed")
        j += 1
    return None, "unbalanced_boxed"


def extract_freetext(content: str, mode: str, truncated: bool = False) -> tuple[str | None, str | None]:
    """Answer -> (extracted final answer string, failure reason). mode is one of FREETEXT_MODES."""
    assert mode in FREETEXT_MODES, mode
    body, why = freetext_body(content)
    if body is None:
        return None, why
    if truncated:
        return None, "truncated"
    if mode == "boxed":
        return last_boxed(body)
    lines = [l for l in body.splitlines() if l.strip()]
    if mode == "hash":
        hl = [l for l in lines if "####" in l]
        if not hl:
            return None, "no_hash_line"
        m = _HASH_NUM.search(hl[-1].split("####", 1)[1])
        if not m:
            return None, "no_number_after_hash"
        return re.sub(r"[\s$,]", "", m.group(0)), None
    al = [m.group(1) for m in (_ANSWER_LINE.match(l) for l in lines) if m]
    if not al:
        return None, "no_answer_line"
    s = al[-1].strip().strip("*_` ").strip()
    return (s, None) if s else (None, "empty_answer")


def item_option_label(body: str, labels: list[str], options: str) -> str | None:
    """Step 7 (only tasks whose spec has item_options): when the first six steps give no vote, the
    last line (after the residue of step 5, the `Answer:` prefix, leading markdown and surrounding
    bold are removed) equals, as a whole, one option line `N. <definition>` of this item, either the
    full line or the definition before " (Example:", and N is in labels; then N is the label. The
    options are in the item, not in the prompt template, so step 4 cannot see them. Option-list
    guard (as in step 4 and guard d): when another line equals a different option line of the item,
    no vote."""
    opts = {}
    for l in options.splitlines():
        m = re.match(r"^(\d+)\.\s+(.+)$", l.strip())
        if m:
            full = m.group(2).strip()
            opts[m.group(1)] = {norm_gloss(full), norm_gloss(full.split(" (Example:")[0])}
    lines = _strip_residue(body)
    if not lines:
        return None

    def which(line: str) -> str | None:
        s = re.sub(r"[\s*_`]+$", "", _LINE_LEAD.sub("", ANSWER_PREFIX.sub("", line.strip())))
        m = re.match(r"^\**\s*(\d+)\s*\**\s*\.\s+(.+)$", s)
        if m and m.group(1) in opts and norm_gloss(m.group(2)) in opts[m.group(1)]:
            return m.group(1)
        return None
    lab = which(lines[-1])
    if lab is None or lab not in labels:
        return None
    if any((o := which(l)) and o != lab for l in lines[:-1]):
        return None
    return lab


# ---- Step 8: letter, dot, option text ----
# Only for single-letter multiple-choice tasks whose spec has letter_options. It is the last step of
# the chain (after step 7) and only acts on answers for which the earlier steps give no vote; the
# gates are those of step 7 (not for empty answers, unclosed think blocks, answers taken from the
# reasoning field, or truncated answers).
#   - The last line (think blocks removed, guard c, the residue of step 5 removed, leading #>*_` and
#     trailing *_` removed) has the form "X. text", "X) text", "**X.** text" or "**X**. text";
#   - X is an option letter of this item (in labels, and the item has an option X);
#   - the text equals option X of the item verbatim, or after normalization (norm_option_text:
#     only case, whitespace and the markdown characters * _ ` are touched; punctuation is kept, no
#     Unicode normalization, no prefix matching);
#   - guard: when another line equals, as a whole, a different option of the item ("Y. text of Y",
#     or only "text of Y"; same comparison), no vote.
LETTER_DOT_FORM = re.compile(r"^([A-Z])(?:\*\*|__)?[.)](?:\*\*|__)?\s+(\S.*)$")
_LETTER_OPT_LINE = re.compile(r"^([A-Z])\.\s+(.*)$")
LETTER_DOT_STEP = "8_letter_dot"


def norm_option_text(s: str) -> str:
    """Normalization of step 8 (case, whitespace, markdown): remove the markdown characters `*`,
    `_` and the backtick, casefold, collapse all whitespace (including newlines) into one space and
    strip. Punctuation is kept and there is no Unicode compatibility normalization."""
    s = re.sub(r"[*_`]", "", s)
    return re.sub(r"\s+", " ", s.casefold()).strip()


def letter_options(options: str) -> dict[str, str]:
    """The options field of the item (one "X. text" per line) -> {X: text}. A line that does not
    start with "X. " continues the previous option and is joined to it with a newline; a line that
    holds only half of an option is not a verbatim match."""
    out: dict[str, str] = {}
    last = None
    for l in (options or "").split("\n"):
        m = _LETTER_OPT_LINE.match(l.strip())
        if m:
            last = m.group(1)
            out[last] = m.group(2).strip()
        elif last is not None and l.strip():
            out[last] += "\n" + l.strip()
    return out


def _letter_dot_line(line: str) -> str:
    return re.sub(r"[\s*_`]+$", "", _LINE_LEAD.sub("", line.strip()))


def _option_text_tier(text: str, opt: str) -> str | None:
    """text against the option text opt of the item -> "verbatim" / "normalized" / None (no prefix matching)."""
    t = re.sub(r"^[\s*_`]+|[\s*_`]+$", "", text)
    if t == opt.strip():
        return "verbatim"
    nt = norm_option_text(t)
    if nt and nt == norm_option_text(opt):
        return "normalized"
    return None


def letter_dot_option_match(body: str, labels: list[str], options: str) -> dict:
    """The decision of step 8, with a reason (the vote only depends on label). body has think
    blocks removed and guard c applied.
    -> {"label": X or None, "reason": None | no_lines | no_form | letter_not_in_item | text_mismatch |
        guard_other_option, "letter", "tier", "guard_lines": [(line index, other letter,
        "letter_line" | "bare_text"), ...]}"""
    opts = letter_options(options)
    lines = _strip_residue(body)
    if not lines:
        return {"label": None, "reason": "no_lines"}
    m = LETTER_DOT_FORM.match(_letter_dot_line(lines[-1]))
    if not m:
        return {"label": None, "reason": "no_form"}
    x, text = m.group(1), m.group(2)
    if x not in labels or x not in opts:
        return {"label": None, "reason": "letter_not_in_item", "letter": x}
    tier = _option_text_tier(text, opts[x])
    if tier is None:  # includes a letter and a text that point to different options (text of option Y, letter X): no vote
        return {"label": None, "reason": "text_mismatch", "letter": x}
    guard = []
    for k, l in enumerate(lines[:-1]):
        s = _letter_dot_line(l)
        mm = LETTER_DOT_FORM.match(s)
        for y, oy in opts.items():
            if y == x:
                continue
            if mm and mm.group(1) == y and _option_text_tier(mm.group(2), oy):
                guard.append((k, y, "letter_line"))
            elif _option_text_tier(s, oy):
                guard.append((k, y, "bare_text"))
    if guard:
        return {"label": None, "reason": "guard_other_option", "letter": x, "tier": tier, "guard_lines": guard}
    return {"label": x, "reason": None, "letter": x, "tier": tier, "guard_lines": []}


def letter_dot_option_label(body: str, labels: list[str], options: str) -> str | None:
    """Entry point of step 8: see letter_dot_option_match."""
    return letter_dot_option_match(body, labels, options)["label"]


def final_body(content: str) -> str:
    """Body shared by steps 7 and 8: closed think blocks removed; with only a closing </think>,
    what follows the last one (guard c)."""
    body = THINK.sub(" ", content or "")
    parts = ORPHAN_CLOSE.split(body)
    return parts[-1] if len(parts) > 1 else body


# ---- Truncation rule TR-1 ----
# Applies to answers with finish_reason=length (part 1 is applied by judge_vote to every answer,
# whatever its finish_reason):
#   1  the answer text is empty and only the reasoning field has content (answer_from_reasoning):
#      no vote (reasoning_content_only);
#   2  the answer does not end with a newline, so the last line was cut in half: drop that partial
#      line, then apply the truncation guard (parse_label_step with truncated=True, steps 2 and 2b
#      only);
#   3  after the partial line is dropped and think blocks are removed (guard c), the last
#      TR1_LOOP_MIN or more non-empty lines are identical: no vote (degenerate_loop);
#   4  a parser that reads the whole text rather than lines (early_parse) only gets parts 1 and 3.
# judge_vote applies part 1. Parts 2 and 3 were applied after collection: tr1_verdict was run over
# the truncated answers, the cells whose vote it would change were read by a reader who saw neither
# the gold label nor the vote, and only the confirmed cells were recorded as missing.
TR1_LOOP_MIN = 20


def drop_partial_line(content: str) -> str:
    """TR-1 part 2: when the answer does not end with a newline, drop the partial line after the
    last newline (an answer without any newline becomes the empty string)."""
    text = content or ""
    if text.endswith("\n"):
        return text
    cut = text.rfind("\n")
    return text[:cut + 1] if cut >= 0 else ""


def trailing_identical_lines(lines: list[str]) -> int:
    """Number of identical lines at the end (0 for an empty list)."""
    if not lines:
        return 0
    n = 1
    for l in reversed(lines[:-1]):
        if l != lines[-1]:
            break
        n += 1
    return n


def tr1_verdict(content: str, from_reasoning: bool, labels: list[str] | None = None,
                gloss: dict | None = None, freetext: str | None = None,
                early_parse=None) -> tuple[str | None, str | None, str | None]:
    """The vote of one answer with finish_reason=length under TR-1 -> (vote, reason for no vote,
    step). Pure function. from_reasoning: answer_from_reasoning(response). early_parse: a parser
    that reads the whole text (text -> label or None); when given, only parts 1 and 3 apply.
    freetext: a truncated free-text answer never gets a vote (as extract_freetext with truncated=True)."""
    if from_reasoning:
        return None, "reasoning_content_only", None
    text = drop_partial_line(content)
    lines = [l.strip() for l in final_body(text).strip().splitlines() if l.strip()]
    if trailing_identical_lines(lines) >= TR1_LOOP_MIN:
        return None, "degenerate_loop", None
    if early_parse is not None:
        lab = early_parse(content or "")
        return (lab, None, "early_parse_verdict") if lab else (None, "early_no_verdict", None)
    if freetext:
        return None, "truncated", None
    return parse_label_step(text, labels, gloss, truncated=True)


def judge_vote(content: str, spec: dict, gloss: dict, response,
               item: dict | None = None) -> tuple[str | None, str | None, dict]:
    """One answer -> (vote, failure reason, extra fields of the vote record). response is the full
    API response.
    Every task: when the answer text is empty and only the reasoning field has content, the result
    is reasoning_content_only (no vote is read from a reasoning draft; TR-1 part 1).
    Tasks with r2_rules: finish_reason, usage, and the length and sha256 of the full answer are
    recorded in the extra fields; the label does not depend on this switch.
    item: only read when the spec has item_options or letter_options. When the first six steps give
    no vote and the answer is not truncated, step 7 (item_option_label) or step 8
    (letter_dot_option_label) is tried."""
    trunc = finish_reason(response) == "length"
    extra: dict = {}
    if spec.get("r2_rules"):
        d = None
        try:
            d = json.loads(response) if isinstance(response, str) else response
        except (ValueError, TypeError):
            pass
        extra = {"finish_reason": finish_reason(response),
                 "usage": (d or {}).get("usage") if isinstance(d, dict) else None,
                 "raw_len": len(content or ""),
                 "raw_sha256": hashlib.sha256((content or "").encode()).hexdigest()}
    # TR-1 part 1: no vote from a reasoning draft, for every task
    if response and answer_from_reasoning(response):
        return None, "reasoning_content_only", extra
    if spec.get("freetext"):
        lab, why = extract_freetext(content, spec["freetext"], truncated=trunc)
    else:
        lab, why = parse_label(content, spec["labels"], gloss, truncated=trunc)
        if (lab is None and not trunc and spec.get("item_options") and item is not None
                and why not in ("empty", "unclosed_think")):
            o = item_option_label(final_body(content), spec["labels"], item[spec["item_options"]])
            if o is not None:
                lab, why = o, None
                extra["parse_step"] = "7_item_option"
        # Step 8, letter-dot option text: only for tasks with letter_options, last in the chain,
        # only for answers without a vote so far
        if (lab is None and not trunc and spec.get("letter_options") and item is not None
                and why not in ("empty", "unclosed_think")):
            o = letter_dot_option_label(final_body(content), spec["labels"], item[spec["letter_options"]])
            if o is not None:
                lab, why = o, None
                extra["parse_step"] = LETTER_DOT_STEP
    return lab, why, extra
