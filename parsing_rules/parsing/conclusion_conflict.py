"""Detection of answers in which the sentence right before the final verdict asserts a different
label. Pure functions.

Only the one asserting sentence that directly precedes the verdict of the last line is looked at;
concessive, conditional and negated sentences are excluded. When the label asserted by that
sentence differs from the verdict of the last line, the cell is a hit. Every adjustable part of
the rule (patterns, word lists, sentence splitting, the tasks it applies to and their label
spaces, the definition of a hit) is in conclusion_conflict_rule_v1.json; this module only executes
it. The rule was fixed before it was run over the votes and was not changed afterwards.

Steps, for one answer
  1. Body = multi_verdict.body_lines (think blocks removed and so on, as in the two-verdict rule).
  2. Last line = the last line that is not filler; multi_verdict.line_verdict gives a strong
     verdict V, otherwise the answer is out of scope.
  3. Adjacent sentence: when the last line has the tail form, the text before the end punctuation
     on the same line; otherwise walk upwards, skipping filler lines and bare heading lines
     ("Final Answer:"), and take the first other line as the candidate. A candidate inside a code
     block, or one that is itself a verdict line, is out of scope. Markdown is removed from the
     candidate, it is split into sentences at end punctuation, and the last sentence is taken.
  4. Assertions: the patterns of the profile of the task are matched one by one and give
     (label, position); a gloss of three or more words that occurs as whole words also counts.
  5. Exclusions: at sentence level (question / self-correction or restatement / conditional /
     concessive) and at match level (inside a quotation / first half of a contrast / negation
     within the clause).
  6. Hit: after exclusions, the set S of asserted labels has exactly one element and it differs
     from V.

Hits were read by a reader who saw neither the gold label nor whether the vote was right, and
only the confirmed cells were recorded as missing.
"""
from __future__ import annotations

import re

from multi_verdict import body_lines, code_rows, is_filler, label_surface, line_verdict

JUDGED = "judged"
OUT_OF_SCOPE = ("not_judged", "last_in_code", "last_not_verdict", "adjacent_in_code",
                "adjacent_is_verdict_line", "no_adjacent", "empty_sentence")


# ---------------------------------------------------------------- compilation
def _fill(tpl: str, lex: dict[str, str]) -> str:
    """Replace {KEY} in a template by the regex of the word list (not str.format: the regexes
    contain braces such as {1,2} themselves)."""
    out = tpl
    for _ in range(3):  # word-list values do not nest placeholders; the extra passes guard against ordering
        for k, v in lex.items():
            out = out.replace("{" + k + "}", v)
    return out


def _label_alt(lab: str, labels: list[str], ls: dict) -> str:
    """Regex of the surface forms of the category label lab: label_surface + aliases; labels in
    case_sensitive_labels only match in their original upper case."""
    base = label_surface(lab, labels)
    aliases = ls["aliases"].get(lab, [])
    parts = [base if lab in ls["case_sensitive_labels"] else f"(?i:{base})"] + [f"(?i:{a})" for a in aliases]
    return r"(?<![A-Za-z0-9_])(?:" + "|".join(sorted(parts, key=len, reverse=True)) + ")"


def _num_alt(labels: list[str]) -> str:
    digs = sorted((l for l in labels if l.isdigit()), key=len, reverse=True)
    return r"(?<![\d.\-−+])(?P<lab>" + "|".join(digs) + r")(?!\d)(?![.,]\d)"


def gloss_regex(gloss: str, min_words: int) -> re.Pattern | None:
    words = re.findall(r"[A-Za-z0-9]+", gloss)
    if len(words) < min_words:
        return None
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\W_]+".join(map(re.escape, words)) + r"(?![A-Za-z0-9])", re.I)


def compile_set(rule: dict, ds: str, labels: list[str], glosses: dict | None) -> dict:
    """Compiled rule of task ds: [(pattern id, regex, fixed label or None, verb map or None)] +
    gloss regexes + exclusion regexes. The label space must equal, entry by entry, the one
    registered in the rule file."""
    reg = rule["scope"]["sets"][ds]
    if list(reg["labels"]) != list(labels):
        raise ValueError(f"{ds}: label space at run time {labels} != label space in the rule file {reg['labels']}")
    prof = rule["profiles"][reg["profile"]]
    ls = rule["label_surfaces"]
    lex = dict(rule["lexicon"])
    for k, v in prof.get("lex", {}).items():
        lex[k] = rule["lexicon"][v]
    letters = [l for l in labels if len(l) == 1 and l.isalpha() and l.isupper()]
    digits = [l for l in labels if l.isdigit()]
    pats = []
    for pid in prof["patterns"]:
        tpl = rule["patterns"][pid]
        vmap = rule["verb_maps"].get(pid)
        if vmap is not None:
            pats.append((pid, re.compile(_fill(tpl, lex)), None, {k.lower(): v for k, v in vmap.items()}))
            continue
        if "{X}" in tpl:
            xs = letters if prof["x"] == "letters" else digits
            if not xs:
                continue
            x = "|".join(sorted(xs, key=len, reverse=True))
            pats.append((pid, re.compile(_fill(tpl, {**lex, "X": x})), None, None))
        elif "{L}" in tpl:
            for lab in labels:
                if pid.startswith("C3_") and lab not in ls["adjectival_labels"]:
                    continue
                if len(lab) == 1 and not lab.isalpha() or lab.isdigit():
                    continue
                pats.append((pid, re.compile(_fill(tpl.replace("(?P<lab>{L})", "(?P<lab>" + _label_alt(lab, labels, ls) + ")"),
                                                  lex)), lab, None))
        elif "{N}" in tpl:
            if not digits:
                continue
            pats.append((pid, re.compile(_fill(tpl.replace("{N}", _num_alt(digits)), lex)), None, None))
        else:
            raise ValueError(f"pattern {pid} has no label placeholder")
    gl = []
    if prof.get("gloss") and glosses:
        for lab, g in glosses.items():
            rx = gloss_regex(g, rule["gloss"]["min_words"])
            if rx is not None and lab in labels:
                gl.append((lab, rx))
    ex = rule["exclusions"]
    adj = rule["adjacent_sentence"]
    return {"ds": ds, "profile": reg["profile"], "labels": labels, "patterns": pats, "glosses": gl,
            "x": {k: re.compile(ex[k]) for k in ("question", "self_correction", "conditional", "concessive",
                                                  "contrast_after_match", "negation", "clause_delim")},
            "order": ex["order"], "sentence_level": ex["sentence_level"],
            "skip_line": re.compile(adj["skip_line_regex"]),
            "strip": [re.compile(p) for p in adj["strip_regex"]],
            "boundary": re.compile(adj["sentence_boundary_regex"]),
            "no_split": re.compile(adj["no_split_after_regex"])}


# ---------------------------------------------------------------- adjacent sentence
def split_sentences(text: str, comp: dict) -> list[str]:
    """Split into sentences at end punctuation; no split when the text before the boundary ends
    with an abbreviation (e.g. / vs. / a single capital letter with a period ...)."""
    out, last = [], 0
    for m in comp["boundary"].finditer(text):
        if comp["no_split"].search(text[last:m.start()].rstrip("\"”'’)]")):
            continue
        out.append(text[last:m.start()])
        last = m.end()
    out.append(text[last:])
    return [s.strip() for s in out if s.strip()]


def clean_line(line: str, comp: dict) -> str:
    s = line
    for rx in comp["strip"]:
        s = rx.sub("", s)
    return s.strip()


def last_sentence(text: str, comp: dict) -> str | None:
    segs = [s for s in split_sentences(clean_line(text, comp), comp) if re.search(r"[A-Za-z0-9一-鿿]", s)]
    return segs[-1] if segs else None


def adjacent(content: str | None, comp: dict, kw: dict) -> dict:
    """-> {status, final_label, final_form, final_idx, adj_idx, same_line, sentence, lines}.
    status is in OUT_OF_SCOPE or is "judged". kw: the glosses / aliases / ci_tokens / bracket /
    item_options arguments of line_verdict."""
    lines = body_lines(content)
    if lines is None:
        return {"status": "not_judged"}
    code = code_rows(lines)
    real = [i for i, l in enumerate(lines) if not is_filler(l)]
    if not real:
        return {"status": "not_judged"}
    f = real[-1]
    base = {"lines": lines, "final_idx": f}
    if f in code:
        return {**base, "status": "last_in_code"}
    lv_kw = {k: kw.get(k) for k in ("aliases", "item_options") if kw.get(k) is not None}
    lv_kw.update(ci_tokens=bool(kw.get("ci_tokens")), bracket=bool(kw.get("bracket")))
    v = line_verdict(lines[f], comp["labels"], kw.get("glosses"), is_last=True, is_edge=True, **lv_kw)
    if v is None or not v[2]:
        return {**base, "status": "last_not_verdict"}
    base.update(final_label=v[0], final_form=v[1])
    if v[1] == "tail":
        k = max(lines[f].rfind(c) for c in ".!?:")
        cand = lines[f][:k + 1] if k >= 0 else ""
        if re.search(r"[A-Za-z一-鿿]", cand):
            s = last_sentence(cand, comp)
            if s:
                return {**base, "status": JUDGED, "adj_idx": f, "same_line": True, "sentence": s}
    j = f - 1
    while j >= 0 and (is_filler(lines[j]) or comp["skip_line"].search(lines[j].strip())):
        j -= 1
    if j < 0:
        return {**base, "status": "no_adjacent"}
    base["adj_idx"] = j
    if j in code:
        return {**base, "status": "adjacent_in_code"}
    w = line_verdict(lines[j], comp["labels"], kw.get("glosses"), is_last=False, is_edge=(j == 0), **lv_kw)
    if w is not None and w[2]:
        return {**base, "status": "adjacent_is_verdict_line", "adj_verdict": w[0]}
    s = last_sentence(lines[j], comp)
    if not s:
        return {**base, "status": "empty_sentence"}
    return {**base, "status": JUDGED, "same_line": False, "sentence": s}


# ---------------------------------------------------------------- assertions and exclusions
def raw_matches(sent: str, comp: dict) -> list[dict]:
    """All pattern matches in the adjacent sentence -> [{pid, lab, start, end, ls, le}] (ls/le =
    position of the label text, masked in the negation check). A label text covered by a longer
    text of a different label is dropped (the TOXIC of NOT TOXIC and the like)."""
    out = []
    for pid, rx, fixed, vmap in comp["patterns"]:
        for m in rx.finditer(sent):
            if vmap is not None:
                lab = vmap.get(re.sub(r"\s+", " ", m.group("verb").lower()))
                ls_, le_ = m.span("verb")
            else:
                lab = fixed or m.group("lab").upper()
                ls_, le_ = m.span("lab")
            if lab is None or lab not in comp["labels"]:
                continue
            out.append({"pid": pid, "lab": lab, "start": m.start(), "end": m.end(), "ls": ls_, "le": le_,
                        "text": m.group(0)})
    for lab, rx in comp["glosses"]:
        for m in rx.finditer(sent):
            out.append({"pid": "G_gloss", "lab": lab, "start": m.start(), "end": m.end(), "ls": m.start(),
                        "le": m.end(), "text": m.group(0)})
    keep = []
    for a in out:
        if any(b["lab"] != a["lab"] and b["ls"] <= a["ls"] and a["le"] <= b["le"] and (b["le"] - b["ls"]) > (a["le"] - a["ls"])
               for b in out):
            continue
        keep.append(a)
    return sorted(keep, key=lambda d: (d["start"], d["pid"]))


def _in_quotes(sent: str, pos: int) -> bool:
    pre = sent[:pos]
    return pre.count('"') % 2 == 1 or pre.count("“") > pre.count("”")


def _clause_start(sent: str, pos: int, comp: dict) -> int:
    st = 0
    for m in comp["x"]["clause_delim"].finditer(sent, 0, pos):
        st = m.end()
    return st


def match_exclusion(sent: str, m: dict, comp: dict) -> str | None:
    """Match-level exclusions: inside a quotation / first half of a contrast / negation within the
    clause (after the label text is masked)."""
    if _in_quotes(sent, m["start"]):
        return "quoted"
    if comp["x"]["contrast_after_match"].search(sent[m["end"]:]):
        return "contrast_first_half"
    cs = _clause_start(sent, m["start"], comp)
    seg = sent[cs:m["ls"]] + " " * (m["le"] - m["ls"]) + sent[m["le"]:m["end"]]
    if m["pid"] == "G_gloss":
        seg = sent[cs:m["start"]]
    if comp["x"]["negation"].search(seg):
        return "negation"
    return None


def sentence_exclusions(sent: str, comp: dict) -> list[str]:
    return [k for k in comp["sentence_level"] if comp["x"][k].search(sent)]


def assess(sent: str, final_label: str, comp: dict) -> dict:
    """Adjacent sentence -> {outcome, asserted, matches, excl_primary, excl_any}. outcome is one of
    hit / consistent / multi_assert / excluded / no_assertion (see hit_definition in the rule file)."""
    ms = raw_matches(sent, comp)
    if not ms:
        return {"outcome": "no_assertion", "asserted": [], "matches": [], "excl_primary": None, "excl_any": []}
    sl = sentence_exclusions(sent, comp)
    for m in ms:
        m["excluded"] = sl[0] if sl else match_exclusion(sent, m, comp)
    surv = sorted({m["lab"] for m in ms if m["excluded"] is None})
    trig = set(sl) | {m["excluded"] for m in ms if m["excluded"]}
    excl_any = [k for k in comp["order"] if k in trig]
    if not surv:
        outcome = "excluded"
    elif len(surv) >= 2:
        outcome = "multi_assert"
    elif surv[0] == final_label:
        outcome = "consistent"
    else:
        outcome = "hit"
    return {"outcome": outcome, "asserted": surv,
            "matches": [{k: m[k] for k in ("pid", "lab", "text", "excluded")} for m in ms],
            "excl_primary": excl_any[0] if outcome == "excluded" else None, "excl_any": excl_any}


def judge_cell(content: str | None, comp: dict, kw: dict) -> dict:
    """One answer -> the result of adjacent(), merged with the result of assess() when judged."""
    a = adjacent(content, comp, kw)
    a.pop("lines", None)
    if a["status"] != JUDGED:
        return a
    a.update(assess(a["sentence"], a["final_label"], comp))
    return a
