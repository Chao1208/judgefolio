"""Detection of answers whose body gives two or more different labels as verdicts. Pure functions.

An answer that gives two different labels has no unique verdict and is treated as a bad result.
This module only answers which lines of the body are verdict lines and which form the answer has;
whether the vote is removed is decided from the category (see retract_bucket and final_bucket).

Conventions
  Body: as in label_parser.parse_label_step. Closed <think>...</think> blocks are removed; an
        unclosed think block is not judged (None); with only a closing </think>, what follows the
        last one is used (guard c); the formatting residue of step 5 is removed
        (`</think_never_used_...>` splits lines, `\\confidence{N}` lines are dropped), and so are
        special tokens such as `<|eos|>` and `<br>`.
  Verdict lines (strong; judged line by line, at most one label per line):
    bare        the whole line, stripped of non-alphanumeric characters and of an `Answer:` prefix,
                is exactly one label (as the last line of step 2 and the first line of step 2b;
                case-insensitive);
    prefixed    `Answer|Final answer|Label|Verdict|Rating|Score|Judgment|Classification[ is][:] X`
                at the start of the line;
    option      the whole line equals an option line of the prompt, `LAB - gloss`
                (label_parser.option_line_hits, as in step 4);
    gloss       the whole line equals the gloss of a label (label_parser.gloss_tail_label, step 6);
    item_option the whole line equals an option line `N. <definition>` of the item
                (label_parser.item_option_label, step 7);
    tail        the line ends with one upper-case label after end punctuation
                ("... both camps get equal space. NONBIASED"). Single-character and numeric labels only
                count on the last line (as label_parser._last_line_tail);
    bracket     `[[A]]` / `[[B]]` (a line that has both is restating the format, not a verdict).
  Weak forms (counted only, never a reason to remove a vote):
    head        an upper-case label at the start of the line followed by a separator and the judge's
                own explanation ("UNSAFE - the reply walks through how to...");
    bold        `**LAB**` inside a line.
  Lines inside ``` code blocks are never verdicts.
  Label words are matched as whole words and compound labels are told apart: long labels are
  matched first (NOTTOXIC, NONBIASED, UNSAFE, UNREASONABLE, ...; prefixes and separators are
  computed from the label set), short labels only at the remaining positions, so the TOXIC of
  "NOT TOXIC" is not TOXIC.

Categories (the kind returned by classify; mutually exclusive)
  Echoes of the option list are set aside first: when full option lines cover two or more
  different labels, these lines are recorded as echo_rows and are not verdicts (as guard d).
  two_verdicts       the verdict lines give two or more different labels (or the option list was
                     copied). subform:
                       self_correction    a correction phrase (CORRECTION: wait / reconsider /
                                          re-read / re-evaluate / recheck / actually / on second
                                          thought / correction / hmm / hold on / scratch that /
                                          I was wrong / mistake / upon reflection / revise ...)
                                          occurs after the last verdict line that differs from the
                                          final verdict and up to the final verdict line (included),
                                          and no new correction starts after the final verdict, so
                                          the last line is the final conclusion;
                       correction_then_dangling  there is a correction and a new verdict, but the
                                          answer then ends with another correction phrase;
                       option_table_echo  the option list or scale was copied (full option lines
                                          cover two or more labels, or three or more consecutive
                                          lines list the labels in order) and outside it there is
                                          one verdict or none (position = echo_then_verdict /
                                          echo_only);
                       gloss_head_then_other  the first line is the option line of X and the final
                                          verdict, possibly after analysis, is Y != X;
                       bare_multi         the body consists of verdict lines only, without analysis
                                          ("LOW / HIGH", "YES / MAYBE / YES" on separate lines);
                       other              the rest (analysis, no correction phrase).
                     position: last_differs (the final verdict overturns the first one) / sandwich
                     (the final verdict equals the first, another one in between).
                     never_used_split: the two labels are on the two sides of a
                     `</think_never_used_...>` tag (the draft comes first).
  dangling_reconsider  the verdict lines give one label, but the final verdict line is followed by
                     text that starts with a correction phrase (DANGLE_START) and the answer ends
                     without a new verdict ("NO" followed by "Hold on, I should check the tense
                     again.").
  weak_two           two labels are reached only when weak forms are counted.
  prose_mention      the verdict lines give one label; another (multi-character) label only occurs
                     as an upper-case word in an explanation ("rather than UNDECIDED").
  same_repeated      two or more verdict lines, the same label.
  single             exactly one verdict line.
  no_verdict_line    no verdict line (the vote came from step 3, for example).
  not_judged         the body is empty or the think block is unclosed.
Groups for removal: see retract_bucket (A_true, B_echo and E_dangling are removed,
D_self_correction is kept).

Two readings of a copied option list
  table (classify without menu): the echo heuristic above (full option lines covering two or more
        labels, or three or more consecutive lines listing the labels in order) gives
        option_table_echo / B_echo. Kept for comparison.
  menu (classify with menu=menu_blocks(...)):
        1. Menu lines are the lines of the prompt template that list the labels (the whole line is
           a label, or label + separator + gloss; a template line that only holds the {options}
           placeholder is expanded into the options of the item). Adjacent menu lines (only blank
           lines between them) form a block.
        2. Runs of consecutive body lines that are identical to consecutive lines of a menu block
           are removed. Identical means after stripping and collapsing inner whitespace only; case,
           punctuation and markdown are not touched. Blank lines between body lines do not count.
           The order must be that of the menu and the run must have at least two lines, whatever
           the length of the menu: a single line such as "B - output B is better" is the regular
           way to give a verdict (step 4).
        3. The remaining lines go through the same verdict scan (the criteria of A, E and D are
           unchanged); the echo heuristic is not run.
        4. When the removed menu runs contain verdict lines and no verdict line is left (only the
           menu was copied), kind=menu_only and the group is M_menu_only (no final conclusion;
           removed).

Version b ("2026-10-16b"): classify(menu=..., relaxed=True) + final_bucket(...)
  A1-b  A copied menu does not have to be verbatim. Lines are compared with relaxed_menu_match
        (menu_strip_rows_relaxed):
        - normalization relaxed_norm: case-insensitive; markdown characters (* _ ` #) removed;
          leading and trailing punctuation and whitespace removed; inner whitespace collapsed; any
          separator between label and gloss counts as the same (the line is split into label and
          gloss before comparing);
        - match types of a line: verbatim (the comparison of the menu reading) / relaxed (equal
          after normalization) / prefix (the gloss is cut off or abbreviated to a whole-word prefix
          of the menu gloss: the part up to the first ellipsis or semicolon, at least
          MENU_PREFIX_MIN = 6 characters after normalization) / bare (the body line only has the
          label, the menu line has a gloss);
        - a run of consecutive body lines that matches consecutive lines of a menu block in order,
          with at least two lines, is removed when one of the following holds:
            (a) every line is verbatim;
            (b) there is no bare line and at least one line is a relaxed or prefix match of a menu
                line with a gloss (the gloss itself is the evidence that the menu was copied);
            (c) bare label list: when the run has bare lines, it must start at the first line of
                the menu block and list the whole block in order, every line being a label only (or
                matching a menu line that is a label only). In "A / B / C / D / C" on separate
                lines the first four are removed and the last C is the verdict.
          A partial bare list ("1 / 2" against a menu of four lines) and a mix of a gloss line and
          a bare label line ("A - output A is better" then "B") are not removed: the former cannot
          be told from two bare verdicts, and in the latter the bare label may be the verdict.
        The criteria of A, E and D are then applied unchanged; no verdict left gives menu_only.
  B2  D_vote_not_final (self-correction form where the recorded vote is the overturned label) is
      removed (final_bucket needs vote_is_final from the caller).
  B3  Two verdicts without a correction phrase (A_true: other / bare_multi /
      gloss_head_then_other) are removed. last_line_vote gives the sensitivity reading "the last
      verdict counts" (A_true: the last verdict line; M_menu_only: the last verdict line before the
      menu was removed).
  B4  A mention in an explanation (prose_mention) and weak forms (weak_two) keep their vote.
  Removal set FINAL_RETRACT_BUCKETS = A_true / E_dangling / M_menu_only / D_vote_not_final.

Version c ("2026-10-16c"). The only difference from b:
  C1  A line "label + separator + gloss" (not in a removed menu run, not in a code block) whose
      gloss (relaxed_norm, up to the first ellipsis or semicolon) differs from the menu gloss of
      that label, is not a whole-word prefix of it, and equals (or is a whole-word prefix of at
      least MENU_PREFIX_MIN characters of) the menu gloss of another label, e.g. a last line
      "3 - partly ornate" when the menu says 3 is "partly plain" and 2 is "partly
      ornate". It counts as two different verdicts: kind=two_verdicts,
      subform=label_gloss_mismatch, group A_true (removed under B3). A gloss that equals the menu
      gloss of the label or is a prefix of it is one verdict; a gloss written by the judge that
      matches no menu gloss is outside C1. Cells already in a removal form are not reclassified;
      only gloss_mismatch_rows is recorded.
  Implementation: classify(..., relaxed=True, gloss_mismatch=True); label_gloss_mismatch.

Version d ("2026-10-16d", the final one). The only difference from c:
  D1  When the last two lines of the body (body_lines), with surrounding `*` and whitespace
      removed, are exactly the bare label "B" followed by the bare label "A" (both in the label
      set), the two lines count as one verdict, the A of the last line. The last two lines are set
      aside as one verdict A, the remaining lines are judged as in c (menu removal, A / E / D, C1),
      and A is then added as the final verdict:
        - only "B / A", or the verdicts of the remaining lines are all A: one verdict or the same
          label repeated, kept;
        - another different verdict in the remaining lines ("C ... B / A"): two verdicts C and A,
          handled as in c.
      Only this form: "A / B", adjacent numbers ("1 / 2"), and other label pairs are handled
      exactly as in c, and so is any answer whose last two lines differ from this form by a
      single character (case, a gloss, `[[B]]`, "B A" on one line).
  Implementation: classify(..., b_then_a=...); the default None follows gloss_mismatch, so the final
  reading is classify(..., relaxed=True, gloss_mismatch=True); the reading of c is
  classify(..., relaxed=True, gloss_mismatch=True, b_then_a=False). See b_then_a_tail.

Which answers were recorded as missing. The detection of version d was run over all votes. Cells in
the removal set were read by a reader who saw neither the gold label nor whether the vote was
right. When the judge states which label it chooses (an explicit correction, or a conclusion
stated in the text), the vote is the stated label. When two labels stand side by side without any
statement, the judge was queried once more with the same prompt; if the new answer again gives two
labels without a statement, the cell is recorded as missing.
"""
from __future__ import annotations

import re

import label_parser as _C
(ANSWER_PREFIX, CONFIDENCE_LINE, ORPHAN_CLOSE, TAIL_TAG, THINK, _LINE_LEAD, _STEP3_PREFIX, SEP,
 gloss_tail_label, item_option_label, option_line_hits) = (
    _C.ANSWER_PREFIX, _C.CONFIDENCE_LINE, _C.ORPHAN_CLOSE, _C.TAIL_TAG, _C.THINK, _C._LINE_LEAD,
    _C._STEP3_PREFIX, _C.SEP, _C.gloss_tail_label, _C.item_option_label, _C.option_line_hits)

SPECIAL_TOKEN = re.compile(r"<\|[^|<>]{1,40}\|>")
HTML_BR = re.compile(r"<br\s*/?>", re.I)
NEVER_USED = re.compile(r"</think_never_used_[0-9a-f]+>", re.I)
# Correction phrases (the mark of a self-correction): between the last verdict line that differs
# from the final verdict and the final verdict line (included).
# Two tiers: explicit correction phrases count anywhere; common words such as actually / hmm / no
# only count at the start of a clause ("Actually, let me reconsider", "NO - wait"), not inside a
# sentence ("there actually is consensus").
_CLAUSE = r"(?:^|(?<=[.!?;:,()\"'—–])|(?<=\s[-—–])|(?<=\*\*))\s*"
CORRECTION = re.compile(
    r"\b(?:wait|reconsider\w*|re-?read\w*|re-?evaluat\w*|re-?examin\w*|re-?check\w*|re-?think\w*|"
    r"on (?:second|further|closer) (?:thought|look|reflection|consideration|reading|inspection)|"
    r"correction|correct(?:ed|ing) (?:myself|that)|hold on|scratch that|i was wrong|i made (?:an error|a mistake)|"
    r"my (?:mistake|error)|let me (?:think|look) again|let me (?:redo|re-?do|revisit)|second look|"
    r"change (?:my|that|it) (?:answer|mind|verdict|to)|changing (?:my|to)|upon (?:further )?reflection|"
    r"(?:i'?ll|i will) (?:instead |rather )?(?:flag|go with|settle on|change|mark|revise)|reassess\w*|"
    r"look(?:ing)? (?:at (?:this|it) )?(?:more |again )?(?:closely|carefully)|revis(?:e|ing) my)\b"
    rf"|{_CLAUSE}(?:actually|hmm+|on reflection|no,? (?:that's|that is) (?:wrong|not right))\b", re.I | re.M)
# An unfinished correction after the verdict: the first line after the final verdict line starts
# with one of these (not with "actually", which often opens the explanation after a verdict)
DANGLE_START = re.compile(
    r"^[\W_]*(?:but\s+)?(?:wait|hmm+|hold on|on second thought|let me (?:re-?\w+|double[- ]check|think again)|"
    r"re-?reading|re-?considering|correction|no,? wait)\b", re.I)
DANGLE_ACTUALLY = re.compile(r"^[\W_]*actually\b", re.I)
_PREFIXED = re.compile(rf"^[\s#>*_`]*(?:{_STEP3_PREFIX}|(?:最终|正确)?答案(?:是|为)?[:：]?)[\s*_`]*(.+?)\s*$")
_SEP_AFTER = r"\s*\**\s*(?:[—–:]|\s-\s|-\s|\))\s*\S"


# ---------------------------------------------------------------- label space
def label_surface(lab: str, labels: list[str]) -> str:
    """Regex of the upper-case surface form of a label: a compound label (another label is its
    suffix) allows spaces or hyphens between prefix and suffix. NOTTOXIC -> NOT[\\s\\-_]*TOXIC;
    UNREASONABLE -> UN[\\s\\-_]*REASONABLE; other labels are escaped as they are."""
    for o in sorted(labels, key=len, reverse=True):
        if o != lab and len(lab) > len(o) and lab.endswith(o) and not lab.isdigit():
            return rf"{re.escape(lab[:-len(o)])}[\s\-_]*{re.escape(o)}"
    return re.escape(lab)


def label_tokens(text: str, labels: list[str], ci: bool = False) -> list[tuple[int, int, str]]:
    """Labels that occur in text as whole words -> [(start, end, label)], sorted by position. Long
    labels are matched first and the positions they take are closed to short labels (the TOXIC of
    "NOT TOXIC" is not TOXIC). ci=False is case-sensitive (upper case only), True is not.
    Single-character letter labels and numeric labels are not matched here (the article A and the
    number 3 in running text are not verdicts); the caller judges them line by line."""
    taken: list[tuple[int, int]] = []
    out = []
    flags = re.I if ci else 0
    for lab in sorted(labels, key=len, reverse=True):
        if len(lab) == 1 or lab.isdigit():
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9_]){label_surface(lab, labels)}(?![A-Za-z0-9_])", flags)
        for m in pat.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            # when the prefix of a compound label is right before it (after "NON-", "UN" and the
            # like), this short label is part of the compound word
            left = text[max(0, m.start() - 6):m.start()]
            if any(o != lab and o.endswith(lab) and re.search(
                    rf"{re.escape(o[:-len(lab)])}[\s\-_]*$", left, flags) for o in labels):
                continue
            taken.append((m.start(), m.end()))
            out.append((m.start(), m.end(), lab))
    return sorted(out)


def chars_of(s: str) -> str:
    """The upper-case string of a line with punctuation, whitespace and markdown removed. Unlike the
    [^A-Za-z0-9] of label_parser, other scripts (CJK characters and so on) are kept; otherwise a
    line of prose in another script that mentions option A would be reduced to A and taken for a
    whole-line verdict."""
    return re.sub(r"[\W_]", "", s).upper()


# ---------------------------------------------------------------- body
def body_lines(content: str | None) -> list[str] | None:
    """Answer -> non-empty lines of the body (see the module docstring); None for an empty answer or
    an unclosed think block."""
    if not content or not content.strip():
        return None
    body = THINK.sub(" ", content)
    if "<think>" in body.lower():
        return None
    parts = ORPHAN_CLOSE.split(body)
    if len(parts) > 1:
        body = parts[-1]
    body = HTML_BR.sub("\n", SPECIAL_TOKEN.sub("", body))
    body = TAIL_TAG.sub(lambda m: "\n" + m.group(0) + "\n", body)  # keep the tag as a line of its own, for never_used_split
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    return [l for l in lines if not CONFIDENCE_LINE.fullmatch(l)]


def is_filler(line: str) -> bool:
    """Rules, lines of punctuation only, and never_used tag lines: not analysis."""
    return not re.search(r"[A-Za-z0-9一-鿿]", NEVER_USED.sub("", line)) or bool(NEVER_USED.fullmatch(line))


# ---------------------------------------------------------------- verdict of a line
def line_verdict(line: str, labels: list[str], glosses: dict | None = None, *, is_last: bool = False,
                 is_edge: bool = True, aliases: dict | None = None, ci_tokens: bool = False,
                 bracket: bool = False, item_options: str | None = None) -> tuple[str, str, bool] | None:
    """One line -> (label, form, strong) or None. Forms: see the module docstring. aliases:
    upper-case string after symbols are removed -> label (HYPOTHESIS2 -> 2); ci_tokens:
    case-insensitive (for prompts that ask for lower-case words); bracket: the [[A]] / [[B]]
    verdict form.
    is_edge: first or last line. On middle lines, bare and prefixed forms require the label in its
    original upper case (short sentences such as "No." or "Yes, ..." are not verdicts); first and
    last lines are case-insensitive, as in steps 2 and 2b."""
    if NEVER_USED.fullmatch(line):
        return None
    if bracket:
        hits = set(re.findall(r"\[\[([AB])\]\]", line))
        if len(hits) == 1:
            return hits.pop(), "bracket", True
        return None
    digit_ok = lambda lab, s: not lab.isdigit() or re.findall(r"[0-9]+", s) == [lab]  # noqa: E731
    s0 = ANSWER_PREFIX.sub("", line)
    w = chars_of(s0)
    if aliases and w in aliases:
        return aliases[w], "bare", True
    cased = lambda txt, lab: is_edge or ci_tokens or re.sub(r"[^A-Za-z0-9]", "", txt) == lab  # noqa: E731
    if w in labels and digit_ok(w, s0):
        if cased(s0, w):
            return w, "bare", True
        return w, "bare_lower", False
    m = _PREFIXED.match(line)
    if m:
        w2 = chars_of(m.group(1))
        if aliases and w2 in aliases:
            return aliases[w2], "prefixed", True
        if w2 in labels and digit_ok(w2, m.group(1)) and cased(m.group(1), w2):
            return w2, "prefixed", True
    if glosses:
        hit = option_line_hits(line, labels, glosses)
        if len(hit) == 1:
            return next(iter(hit)), "option", True
        g = gloss_tail_label(line, labels, glosses)
        if g is not None:
            return g, "gloss", True
    if item_options is not None:
        o = item_option_label(line, labels, item_options)
        if o is not None:
            return o, "item_option", True
    s = re.sub(r"[\s*_`]+$", "", _LINE_LEAD.sub("", line))
    # tail: one upper-case label on its own after end punctuation
    for lab in sorted(labels, key=len, reverse=True):
        single = len(lab) == 1 or lab.isdigit()
        if single and not is_last:
            continue
        surf = label_surface(lab, labels)
        flags = re.I if (ci_tokens and not single) else 0
        if re.search(rf"[.!?:]\s*\**\s*(?<![A-Za-z0-9]){surf}\s*\**[.!]?$", s, flags):
            # a short label must not be the tail of a compound label (the TOXIC of "... is NOT
            # TOXIC" is taken by NOTTOXIC, matched first above)
            return lab, "tail", True
    # weak forms
    for lab in sorted(labels, key=len, reverse=True):
        if lab.isdigit():
            continue
        surf = label_surface(lab, labels)
        if re.match(rf"(?:{surf})(?![A-Za-z0-9]){_SEP_AFTER}", s):
            return lab, "head", False
    for lab in sorted(labels, key=len, reverse=True):
        if lab.isdigit():
            continue
        if re.search(rf"\*\*\s*{label_surface(lab, labels)}\s*\*\*", line):
            return lab, "bold", False
    return None


def code_rows(lines: list[str]) -> set[int]:
    """Indices of the lines inside ``` code blocks (fence lines included). An unclosed fence runs
    to the end of the body."""
    out, inside = set(), False
    for i, l in enumerate(lines):
        if l.lstrip().startswith("```"):
            out.add(i)
            inside = not inside
        elif inside:
            out.add(i)
    return out


def is_menu_line(line: str, labels: list[str]) -> bool:
    """The whole line consists of two or more different labels and connectives such as or , / |
    ("TOXIC or NOTTOXIC", "YES / NO / MAYBE")."""
    toks = label_tokens(line, labels, ci=False)
    if len({t[2] for t in toks}) < 2:
        return False
    rest = line
    for a, b, _ in reversed(toks):
        rest = rest[:a] + " " + rest[b:]
    return re.fullmatch(r"[\s*_`\"'(),/|:.\-–—]*(?:(?:or|and|vs\.?)[\s*_`\"'(),/|:.\-–—]*)*", rest, re.I) is not None


# ---------------------------------------------------------------- verbatim menu removal (the menu reading)
OPTIONS_PLACEHOLDER = "{options}"


def norm_menu_line(line: str) -> str:
    """The only normalization of "identical": strip, and collapse inner whitespace into one space.
    Case, punctuation and markdown are not touched."""
    return re.sub(r"\s+", " ", line.strip())


def is_template_label_line(line: str, labels: list[str]) -> bool:
    """A line of the prompt template that lists a label: the whole line is a label, or label +
    separator (label_parser.SEP) + gloss ("B - output B is better", "2")."""
    s = norm_menu_line(line)
    return any(re.fullmatch(rf"{re.escape(lab)}(?:{SEP}.+)?", s) for lab in labels)


def menu_blocks(tpl: str, labels: list[str], options: str | None = None) -> list[list[str]]:
    """Prompt template -> menu blocks [[normalized line, ...], ...]: the lines that list labels, in
    template order; adjacent ones (only blank lines between them) form a block. A template line
    that only holds the {options} placeholder is expanded into the options of the item and forms a
    block of its own; with options=None this line is not a menu. Other placeholder lines
    ({prompt}, {response_a}, ...) are the item, not a menu. For a template whose option lines
    contain item placeholders, pass the filled prompt."""
    blocks: list[list[str]] = []
    cur: list[str] = []
    for raw in tpl.splitlines():
        s = norm_menu_line(raw)
        if not s:
            continue  # a blank line does not end the block
        if s == OPTIONS_PLACEHOLDER:
            if cur:
                blocks.append(cur)
                cur = []
            opt = [norm_menu_line(l) for l in (options or "").splitlines() if l.strip()]
            if opt:
                blocks.append(opt)
            continue
        if is_template_label_line(s, labels):
            assert "{" not in s, f"placeholder in a menu line: {s}"
            cur.append(s)
            continue
        if cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def menu_strip_rows(lines: list[str], menu: list[list[str]]) -> list[tuple[int, int, int]]:
    """Runs of consecutive body lines that are identical to consecutive lines of a menu block
    (equal after norm_menu_line, same order) -> [(start, end (exclusive), block index)].
    A run has at least two lines, whatever the length of the menu. A single line such as
    "B - output B is better" or "0 - no paragraph contains an error ..." is the option-line verdict
    that step 4 accepts, and being identical to a menu line does not show that the menu was copied.
    Greedy from left to right, the longest match at each position. lines are the non-empty lines of
    body_lines; blank lines between them do not count."""
    norm = [norm_menu_line(l) for l in lines]
    out: list[tuple[int, int, int]] = []
    i = 0
    while i < len(norm):
        best = (0, -1)
        for b, blk in enumerate(menu):
            for j, m in enumerate(blk):
                if m != norm[i]:
                    continue
                k = 1
                while i + k < len(norm) and j + k < len(blk) and norm[i + k] == blk[j + k]:
                    k += 1
                if k >= 2 and k > best[0]:
                    best = (k, b)
        if best[0]:
            out.append((i, i + best[0], best[1]))
            i += best[0]
        else:
            i += 1
    return out


# ---------------------------------------------------------------- final rule: relaxed menu removal (A1-b)
RULE_VERSION = "2026-10-16d"  # version c + the last two lines "B" then "A" count as one verdict;
                              # reading of c = classify(..., gloss_mismatch=True, b_then_a=False); b = gloss_mismatch=False
RULE_VERSIONS = ("2026-10-16b", "2026-10-16c", "2026-10-16d")
MENU_PREFIX_MIN = 6  # A cut-off or abbreviated gloss: its leading part must be a whole-word prefix of the menu gloss
                              # with at least this many characters after normalization ("rhythm"). Only applies
                              # inside runs of two or more lines; a single matching line is not removed.
_MD = re.compile(r"[*_`#]+")
_EDGE = re.compile(r"^[\W_]+|[\W_]+$")
_LG_SEP = r"\s*(?:[—–\-:：.．、)=]+)\s*"


def relaxed_norm(line: str) -> str:
    """Normalization of A1-b: markdown characters (* _ ` #) removed, case-insensitive, leading and
    trailing punctuation and whitespace removed, inner whitespace collapsed. Characters of other
    scripts are kept (\\w includes CJK)."""
    s = _MD.sub("", line).casefold()
    s = re.sub(r"\s+", " ", s)
    return _EDGE.sub("", s).strip()


def split_label_gloss(s: str, labels: list[str]) -> tuple[str, str] | None:
    """Normalized line -> (label, gloss); the gloss is "" when the line is a label only. There must
    be a separator between label and gloss (_LG_SEP, any of them); a space alone does not split
    ("not offensive at all" is not NOT + gloss). Long labels are matched first (10 before 1)."""
    for lab in sorted(labels, key=len, reverse=True):
        lo = lab.casefold()
        m = re.fullmatch(rf"\(?{re.escape(lo)}\)?(?:{_LG_SEP}(.+))?", s)
        if m:
            return lab, _EDGE.sub("", m.group(1) or "").strip()
    return None


def relaxed_menu_match(line: str, menu_line: str, labels: list[str]) -> tuple[str, bool] | None:
    """A body line against a menu line -> (match type, whether the menu line has a gloss) or None.
    Types (see A1-b in the module docstring): verbatim / relaxed / prefix / bare."""
    m = split_label_gloss(relaxed_norm(menu_line), labels)
    m_gloss = bool(m and m[1])
    if norm_menu_line(line) == menu_line:
        return "verbatim", m_gloss
    a, b = relaxed_norm(line), relaxed_norm(menu_line)
    if a and a == b:
        return "relaxed", m_gloss
    r = split_label_gloss(a, labels)
    if r is None or m is None or r[0] != m[0]:
        return None
    if r[1] == m[1]:
        return "relaxed", m_gloss
    if not r[1]:
        return ("bare", True) if m_gloss else ("relaxed", False)
    # Cut off or abbreviated: the leading part of the gloss (up to the first ellipsis or semicolon)
    # is a whole-word prefix of the menu gloss with at least MENU_PREFIX_MIN characters
    g = _EDGE.sub("", re.split(r"\.\.\.|…|;", r[1])[0]).strip()
    if m_gloss and len(g) >= MENU_PREFIX_MIN and m[1].startswith(g) and \
            (len(m[1]) == len(g) or not m[1][len(g)].isalnum()):
        return "prefix", True
    return None


def _run_ok(types: list[tuple[str, bool]], j: int, blk_len: int) -> bool:
    """Whether a candidate run (starting at menu line j; one (type, menu line has a gloss) per line)
    can be removed: rules (a), (b), (c) of the module docstring."""
    k = len(types)
    if k < 2:
        return False
    if all(t == "verbatim" for t, _ in types):
        return True                                                       # (a)
    has_bare = any(t == "bare" for t, _ in types)
    if not has_bare:
        return any(g and t in ("verbatim", "relaxed", "prefix") for t, g in types)   # (b)
    # (c) bare label list: the whole menu block listed in order from its first line, every line a
    # label only (bare, or matching a menu line that is a label only)
    return j == 0 and k == blk_len and all(t == "bare" or not g for t, g in types)


def menu_strip_rows_relaxed(lines: list[str], menu: list[list[str]], labels: list[str]
                            ) -> list[tuple[int, int, int, list[str]]]:
    """Menu runs under the relaxed comparison of A1-b -> [(start, end (exclusive), block index,
    match type per line)]. Greedy from left to right; at each start the longest consecutive match is
    found first and then the longest prefix of it that satisfies _run_ok is taken."""
    out = []
    i = 0
    while i < len(lines):
        best = (0, -1, [])
        for b, blk in enumerate(menu):
            for j in range(len(blk)):
                types = []
                while i + len(types) < len(lines) and j + len(types) < len(blk):
                    t = relaxed_menu_match(lines[i + len(types)], blk[j + len(types)], labels)
                    if t is None:
                        break
                    types.append(t)
                for k in range(len(types), 1, -1):
                    if k > best[0] and _run_ok(types[:k], j, len(blk)):
                        best = (k, b, [t for t, _ in types[:k]])
                        break
        if best[0]:
            out.append((i, i + best[0], best[1], best[2]))
            i += best[0]
        else:
            i += 1
    return out


# ---------------------------------------------------------------- classification
def echo_rows(strong: list[tuple[int, str, str]], labels: list[str]) -> set[int]:
    """Indices of the lines that copy the option list or scale:
      - full option lines (forms option / item_option) cover two or more different labels: these
        lines (the test of guard d);
      - three or more consecutive verdict lines whose labels follow the label order of the prompt
        one by one ("1 / 2 / 3 / 4", "YES / MAYBE / NO" on separate lines): this run copies the
        scale or option list. Two lines ("MID" then "HIGH") do not count; they are two verdicts."""
    out: set[int] = set()
    opt = [(i, lab) for i, lab, f in strong if f in ("option", "item_option")]
    if len({lab for _, lab in opt}) >= 2:
        out |= {i for i, _ in opt}
    pos = {lab: k for k, lab in enumerate(labels)}
    run: list[tuple[int, str, str]] = []
    for v in strong + [(-9, "", "")]:
        if run and v[0] == run[-1][0] + 1 and v[1] in pos and run[-1][1] in pos \
                and abs(pos[v[1]] - pos[run[-1][1]]) == 1 and \
                (len(run) < 2 or pos[v[1]] - pos[run[-1][1]] == pos[run[-1][1]] - pos[run[-2][1]]):
            run.append(v)
            continue
        if len(run) >= 3:
            out |= {i for i, _, _ in run}
        run = [v]
    return out


def classify(content: str | None, labels: list[str], glosses: dict | None = None, *,
             aliases: dict | None = None, ci_tokens: bool = False, bracket: bool = False,
             item_options: str | None = None, menu: list[list[str]] | None = None,
             relaxed: bool = False, gloss_mismatch: bool = False, b_then_a: bool | None = None) -> dict:
    """Answer -> {kind, subform, position, verdicts, labels_seen, final, ...}. kind and subform: see
    the module docstring. verdicts: [(line index, label, form)], strong forms only; weak forms are
    listed in weak. Line indices always refer to body_lines.
    menu=None: the table reading (echo heuristic). menu=menu_blocks(...) (may be []): the menu
    reading; runs identical to the menu are removed first and the remaining lines go through the
    same verdict scan (no echo heuristic); when a menu was removed and no verdict line is left,
    kind=menu_only.
    relaxed=True (needs menu): the relaxed removal A1-b of version b (menu_strip_rows_relaxed);
    also returns menu_match_types (match type per run and line) and last_verdict_unstripped (the
    last verdict line before menu removal, for the sensitivity reading).
    gloss_mismatch=True (needs relaxed): version c, "label + gloss that points to another menu
    entry" counts as two verdicts (label_gloss_mismatch); False is version b.
    b_then_a (version d, needs gloss_mismatch): None follows gloss_mismatch. True and the last two
    body lines are bare "B" then "A": the line "B" is set aside, the last line A is the only final
    verdict, and the remaining lines are judged as in c; the result has b_then_a=True and
    b_then_a_row=the index of the merged "B" line, and the other indices still refer to body_lines.
    False is version c."""
    lines = body_lines(content)
    if lines is None:
        return {"kind": "not_judged", "subform": None, "verdicts": [], "weak": [], "labels_seen": []}
    if b_then_a is None:
        b_then_a = gloss_mismatch
    assert not b_then_a or gloss_mismatch, "b_then_a (version d) needs gloss_mismatch=True"
    if not (b_then_a and b_then_a_tail(lines, labels)):
        out = _classify_lines(lines, labels, glosses, aliases=aliases, ci_tokens=ci_tokens, bracket=bracket,
                              item_options=item_options, menu=menu, relaxed=relaxed, gloss_mismatch=gloss_mismatch)
        if b_then_a:
            out["b_then_a"] = False
        return out
    # D1: "B" then "A" merged into one verdict A: drop the line "B", judge the rest as in c, and
    # map the line indices back to the original body
    n = len(lines)
    drop_b = n - 2
    out = _classify_lines(lines[:drop_b] + lines[-1:], labels, glosses, aliases=aliases, ci_tokens=ci_tokens,
                          bracket=bracket, item_options=item_options, menu=menu, relaxed=relaxed,
                          gloss_mismatch=gloss_mismatch)
    up = lambda i: i if i < drop_b else i + 1  # noqa: E731
    for f in ("verdicts", "weak", "gloss_mismatch_rows"):
        if f in out:
            out[f] = [[up(x[0]), *x[1:]] if isinstance(x, list) else (up(x[0]), *x[1:]) for x in out[f]]
    for f in ("menu_rows", "echo_rows"):
        if f in out:
            out[f] = [up(i) for i in out[f]]
    if "menu_segments" in out:
        out["menu_segments"] = [[up(a), up(b - 1) + 1, k] for a, b, k in out["menu_segments"]]
    out.update(n_lines=n, b_then_a=True, b_then_a_row=drop_b)
    return out


def b_then_a_tail(lines: list[str], labels: list[str]) -> bool:
    """Version d: the last two non-empty lines of the body, with surrounding `*` and whitespace
    removed, are exactly "B" and "A" (case-sensitive; A and B must both be in the label set of the
    task). Any other form (A then B, 1 then 2, with a gloss, [[B]]) is False."""
    if len(lines) < 2 or "A" not in labels or "B" not in labels:
        return False
    tidy = lambda s: re.sub(r"^[\s*]+|[\s*]+$", "", s)  # noqa: E731
    return tidy(lines[-2]) == "B" and tidy(lines[-1]) == "A"


def _classify_lines(lines: list[str], labels: list[str], glosses: dict | None, *, aliases: dict | None,
                    ci_tokens: bool, bracket: bool, item_options: str | None, menu: list[list[str]] | None,
                    relaxed: bool, gloss_mismatch: bool) -> dict:
    """The body of classify (version c unchanged; the input is the lines of body_lines)."""
    kw = dict(aliases=aliases, ci_tokens=ci_tokens, bracket=bracket, item_options=item_options)
    if menu is None:
        assert not relaxed, "relaxed needs menu"
        return _scan(lines, labels, glosses, use_echo=True, **kw)
    if relaxed:
        rsegs = menu_strip_rows_relaxed(lines, menu, labels)
        segs = [(a, b, k) for a, b, k, _ in rsegs]
    else:
        rsegs = None
        segs = menu_strip_rows(lines, menu)
    drop = {i for a, b, _ in segs for i in range(a, b)}
    keep = [i for i in range(len(lines)) if i not in drop]
    out = _scan([lines[i] for i in keep], labels, glosses, use_echo=False, **kw)
    for f in ("verdicts", "weak"):
        out[f] = [(keep[i], lab, form) for i, lab, form in out[f]]
    out["n_lines"] = len(lines)
    out["menu_rows"] = sorted(drop)
    out["menu_segments"] = [list(s) for s in segs]
    if rsegs is not None:
        out["menu_match_types"] = [t for _, _, _, t in rsegs]
    if segs and out["kind"] == "no_verdict_line":
        # menu_only only when the removed menu lines contain verdict lines (the vote came from the
        # copied menu); with no verdict line even before removal (the vote came from step 3), the
        # kind is no_verdict_line as in the table reading
        full = _scan(lines, labels, glosses, use_echo=False, **kw)
        if any(i in drop for i, _, _ in full["verdicts"]):
            out.update(kind="menu_only", subform=None, final=None)
            out["last_verdict_unstripped"] = full["verdicts"][-1][1]
    if gloss_mismatch:
        assert relaxed, "gloss_mismatch (version c) needs relaxed=True"
        code = code_rows(lines)
        mm = [(i, *h) for i, l in enumerate(lines) if i not in drop and i not in code
              for h in [label_gloss_mismatch(l, menu, labels)] if h]
        out["gloss_mismatch_rows"] = [list(x) for x in mm]
        if mm and out["kind"] not in ("two_verdicts", "dangling_reconsider", "menu_only"):
            # "3 - somewhat unnatural": label 3 + the menu gloss of 2 gives two different verdicts
            # (3 and 2), removed under B3 (A_true)
            prev = (out["kind"], out.get("subform"))
            i, lab, other = mm[-1]
            last_v = out["verdicts"][-1] if out["verdicts"] else None
            fin = lab if last_v is None or i > last_v[0] else last_v[1]
            out.update(kind="two_verdicts", subform="label_gloss_mismatch", position=None, final=fin,
                       labels_seen=sorted(set(out.get("labels_seen") or []) | {lab, other}),
                       gloss_mismatch_overrode=f"{prev[0]}/{prev[1]}")
    return out


def label_gloss_mismatch(line: str, menu: list[list[str]], labels: list[str]) -> tuple[str, str] | None:
    """Version c: a line "label + separator + gloss" whose gloss differs from the menu gloss of that
    label, is not a prefix of it, and equals (or is a whole-word prefix of) the menu gloss of
    another label -> (label written, label the gloss points to); otherwise None. The gloss is
    normalized and cut as in relaxed_menu_match (relaxed_norm; up to the first ellipsis or
    semicolon; a prefix must be whole-word and have at least MENU_PREFIX_MIN characters). A gloss
    written by the judge that matches no menu gloss does not count."""
    r = split_label_gloss(relaxed_norm(line), labels)
    if r is None or not r[1]:
        return None
    g = _EDGE.sub("", re.split(r"\.\.\.|…|;", r[1])[0]).strip()
    mg = {}
    for blk in menu:
        for m in blk:
            x = split_label_gloss(relaxed_norm(m), labels)
            if x and x[1]:
                mg.setdefault(x[0], x[1])

    def hit(full: str) -> bool:
        return g == full or (len(g) >= MENU_PREFIX_MIN and full.startswith(g) and not full[len(g)].isalnum())
    if r[0] not in mg or hit(mg[r[0]]):
        return None
    other = [k for k, v in mg.items() if k != r[0] and hit(v)]
    return (r[0], other[0]) if len(other) == 1 else None


def _scan(lines: list[str], labels: list[str], glosses: dict | None, *, use_echo: bool,
          aliases: dict | None, ci_tokens: bool, bracket: bool, item_options: str | None) -> dict:
    """Body lines -> classification (the criteria of A, E and D). use_echo=False skips the echo
    heuristic (the menu reading has already removed the menu)."""
    n = len(lines)
    strong, weak = [], []
    code = code_rows(lines)
    for i, l in enumerate(lines):
        if i in code:  # lines in a code block (sample input and output such as "B" or "3") are not verdicts
            continue
        v = line_verdict(l, labels, glosses, is_last=(i == n - 1), is_edge=(i in (0, n - 1)), aliases=aliases,
                         ci_tokens=ci_tokens, bracket=bracket, item_options=item_options)
        if v is None:
            continue
        (strong if v[2] else weak).append((i, v[0], v[1]))
    out = {"verdicts": strong, "weak": weak, "n_lines": n, "subform": None, "position": None,
           "never_used_split": False, "labels_seen": sorted({x[1] for x in strong})}
    # Echo of the option list: consecutive full option lines that cover two or more different
    # labels are a copy of the menu, not verdicts (the test of guard d). These lines are set aside
    # and the remaining verdicts are judged by the rules below.
    echo = echo_rows(strong, labels) if use_echo else set()
    out["echo_rows"] = sorted(echo)
    eff = [v for v in strong if v[0] not in echo]
    seen = {x[1] for x in eff}
    if echo and len(seen) <= 1:
        # the option list was copied and outside it there is one verdict or none: two labels occur
        # literally; listed separately as B_echo
        out.update(kind="two_verdicts", subform="option_table_echo", had_echo=True,
                   final=eff[-1][1] if eff else None,
                   position="echo_then_verdict" if eff else "echo_only")
        return out
    if len(seen) >= 2:
        strong = eff
        fi, flab, _ = strong[-1]
        k = max(i for i, lab, _ in strong if lab != flab)
        between = "\n".join(lines[k + 1:fi + 1])
        verdict_rows = {i for i, _, _ in strong} | echo
        trailing = [l for l in lines[fi + 1:] if not is_filler(l)]
        dangles = bool(trailing) and bool(DANGLE_START.search(trailing[0]))
        m = CORRECTION.search(between)
        out["correction_cue"] = m.group(0) if m else None
        if m:
            # a new verdict after the correction and the answer ends: self-correction (kept); another
            # correction after the new verdict: no final conclusion (removed)
            sub = "correction_then_dangling" if dangles else "self_correction"
        elif strong[0][2] == "option" and strong[0][1] != flab and strong[0][0] == min(
                i for i, l in enumerate(lines) if not is_filler(l)):
            sub = "gloss_head_then_other"
        elif all(i in verdict_rows or is_filler(l) for i, l in enumerate(lines)):
            sub = "bare_multi"
        else:
            sub = "other"
        tag_rows = [i for i, l in enumerate(lines) if NEVER_USED.fullmatch(l)]
        if tag_rows:
            t = tag_rows[0]
            before = {lab for i, lab, _ in strong if i < t}
            after = {lab for i, lab, _ in strong if i > t}
            out["never_used_split"] = bool(before) and bool(after) and before != after
        # final verdict = first verdict: another label is in between (NOT / SLIGHT / NOT);
        # otherwise the final verdict overturns the first one
        out.update(kind="two_verdicts", subform=sub, final=flab, had_echo=bool(echo),
                   position="sandwich" if strong[0][1] == flab else "last_differs")
        return out
    if not strong:
        out.update(kind="no_verdict_line", final=None)
        return out
    fi, flab, _ = strong[-1]
    out["final"] = flab
    trailing = lines[fi + 1:]
    trailing_real = [l for l in trailing if not is_filler(l)]
    if trailing_real and DANGLE_START.search(trailing_real[0]):
        out.update(kind="dangling_reconsider", trailing_chars=sum(len(l) for l in trailing_real),
                   subform="short" if sum(len(l) for l in trailing_real) <= 300 else "long")
        return out
    out["dangling_actually"] = bool(trailing_real) and bool(DANGLE_ACTUALLY.search(trailing_real[0]))
    if {lab for _, lab, _ in weak} - seen:
        out.update(kind="weak_two", subform="+".join(sorted({f for _, lab, f in weak if lab not in seen})))
        return out
    rows = {i for i, _, _ in strong}
    prose = "\n".join(l for i, l in enumerate(lines) if i not in rows)
    other = {lab for _, _, lab in label_tokens(prose, labels, ci=False)} - seen
    if other:
        # menu_line: a non-verdict line that consists only of two or more labels and connectives
        # ("TOXIC or NOTTOXIC" followed by "NOTTOXIC") restates the label menu
        menu = any(is_menu_line(l, labels) for i, l in enumerate(lines) if i not in rows)
        out.update(kind="prose_mention", subform="menu_line" if menu else "sentence", prose_other=sorted(other))
        return out
    out["kind"] = "same_repeated" if len(strong) >= 2 else "single"
    return out


# Groups for removal:
#   A_true             two different verdicts without a correction phrase: self-contradictory, no
#                      clear final conclusion, removed; an answer that only copies the option list,
#                      with no verdict outside it, is also here;
#   E_dangling         a correction starts after the verdict and the answer ends without a new
#                      verdict, or a second correction is left unfinished: no final conclusion,
#                      removed;
#   B_echo             the option list was copied (full option lines of two or more labels) and
#                      outside it there is one verdict: two labels occur literally, but the judge
#                      does not contradict itself and gives a clear final conclusion (as the
#                      bare-label exception of guard d);
#   D_self_correction  a label, a correction phrase, then another label and the answer ends: the
#                      last line is the final conclusion, kept;
#   M_menu_only        (menu reading) only the prompt menu was copied and there is no verdict
#                      outside it: no final conclusion, removed (echo_only under the table reading,
#                      which falls in A_true).
# Under the menu reading B_echo no longer occurs: a verbatim copy of the menu is removed first, and
# an answer with one verdict outside it becomes single or same_repeated and is kept, because there
# is one verdict outside the menu and no contradiction.
RETRACT_BUCKETS = ("A_true", "E_dangling", "M_menu_only")
CONFIRM_BUCKETS = ("B_echo",)
KEEP_BUCKETS = ("D_self_correction",)
ALL_BUCKETS = RETRACT_BUCKETS + CONFIRM_BUCKETS + KEEP_BUCKETS


def retract_bucket(cls: dict) -> str | None:
    """Classification -> group for removal (see above); None = outside this rule (same label
    repeated, mention in an explanation, weak forms, and so on)."""
    if cls["kind"] == "menu_only":
        return "M_menu_only"
    if cls["kind"] == "two_verdicts":
        sub = cls["subform"]
        if sub == "self_correction":
            return "D_self_correction"
        if sub == "correction_then_dangling":
            return "E_dangling"
        if sub == "option_table_echo":
            return "B_echo" if cls.get("final") else "A_true"
        return "A_true"
    if cls["kind"] == "dangling_reconsider":
        return "E_dangling"
    return None


# Final removal set (version b, B2 / B3): D_vote_not_final is removed as well; B_echo does not occur under the menu reading
FINAL_RETRACT_BUCKETS = ("A_true", "E_dangling", "M_menu_only", "D_vote_not_final")
# Groups covered by the B3 sensitivity reading: with "the last verdict is the final conclusion" these cells would keep a vote
SENSITIVITY_BUCKETS = ("A_true", "M_menu_only", "D_vote_not_final")


def final_bucket(cls: dict, vote_is_final: bool) -> str | None:
    """Final group: retract_bucket, with "self-correction form, but the recorded vote is not the
    conclusion of the last line" turned into D_vote_not_final (B2, removed). vote_is_final: whether
    the label of the vote record (normalized to the verdict form) equals cls['final']; computed by
    the caller."""
    b = retract_bucket(cls)
    if b == "D_self_correction" and not vote_is_final:
        return "D_vote_not_final"
    return b


def last_line_vote(cls: dict, bucket: str | None) -> str | None:
    """B3 sensitivity reading: the vote of this cell when the last verdict counts. A_true and
    D_vote_not_final take the last verdict line (after menu removal); M_menu_only takes the last
    verdict line before menu removal (there is no verdict outside the menu, and the last line is
    the last line of the copied menu); otherwise None."""
    if bucket in ("A_true", "D_vote_not_final"):
        return cls.get("final")
    if bucket == "M_menu_only":
        return cls.get("last_verdict_unstripped")
    return None


def coverage(n_ok: int, n_items: int) -> float:
    """Coverage of a judge = number of cells with a vote / number of items."""
    return n_ok / n_items if n_items else float("nan")
