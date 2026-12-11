"""Offline demonstration of the parsing rules on made-up answers.

Run:  python examples/parsing_demo.py

Nothing is downloaded and no model is called. The statement task, the options of the items and
every answer below were written for this demonstration (the three glosses of the template follow
a released prompt, and the last part uses the rule set of the released task babe-1000); none of
them is an item of a dataset or an answer of a judge. Each line of the output shows the label that
the rules read and the step that gave it, or the reason why there is no vote.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "parsing"))

import conclusion_conflict as CC  # noqa: E402
import early_parsers as E  # noqa: E402
import label_parser as P  # noqa: E402
import multi_verdict as MV  # noqa: E402
import non_final_votes as NF  # noqa: E402

TEMPLATE = """You will read a short statement about an event.

Statement: {statement}

Did the event happen? Choose one label:
YES — it happened
MAYBE — it may or may not have happened
NO — it did not happen

You may explain your reasoning. Put exactly one label on the last line."""
LABELS = ["YES", "MAYBE", "NO"]
SPEC = {"labels": LABELS, "fields": ["statement"]}
GLOSS = P.option_glosses(TEMPLATE, LABELS)


def response(content, finish_reason="stop", reasoning=None):
    """A minimal chat-completion response around an answer text."""
    message = {"content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {"choices": [{"finish_reason": finish_reason, "message": message}]}


def show(title, content, spec=SPEC, gloss=GLOSS, resp=None, item=None):
    resp = response(content) if resp is None else resp
    label, why, extra = P.judge_vote(content, spec, gloss, resp, item)
    step = extra.get("parse_step") or P.parse_label_step(content, spec["labels"], gloss,
                                                         truncated=P.finish_reason(resp) == "length")[2]
    result = f"label {label!r} (step {step})" if label is not None else f"no vote ({why})"
    print(f"  {title:<58s} -> {result}")


def chain():
    print("Parsing chain (label_parser.judge_vote)")
    print("  glosses read from the template:", GLOSS)
    show("step 2, label on the last line",
         "The statement reports a finished action.\nYES")
    show("step 2b, label on the first line",
         "NO\nThe speaker only planned the trip.")
    show("guard b, first line overridden at the end",
         "NO\nThe report is clear after all.\nAnswer: YES.")
    show("step 3, one label in the body",
         "I think the answer here is MAYBE because the wording is vague.")
    show("step 3, two labels in the body",
         "It could be YES, but NO is also defensible.")
    show("label word only in running text",
         "there is no way to tell from this")
    show("step 4, one full option line",
         "Not YES, in my view.\nNO — it did not happen\nThat is all.")
    show("step 5, formatting residue removed",
         "YES or NO? The second.\n**Answer:** NO\n\\confidence{90}")
    show("step 6, gloss on the last line",
         "Hard to say, YES or NO.\nit may or may not have happened")
    show("guard d, the option list was copied",
         "YES — it happened\nMAYBE — it may or may not have happened\nNO — it did not happen")
    show("step 1, closed think block removed",
         "<think>Probably NO.</think>\nYES")
    show("step 1, unclosed think block",
         "<think>Probably NO, but the second clause")
    show("guard c, only a closing think tag",
         "The tense suggests NO, or perhaps YES.</think>\nMAYBE")
    text = "The first clause suggests YES, although the second"
    show("truncation guard (finish_reason=length)", text, resp=response(text, "length"))
    show("answer only in the reasoning field",
         "", resp=response("", reasoning="Leaning towards YES."))

    letter_spec = {"labels": ["A", "B", "C", "D"], "letter_options": "options"}
    letter_item = {"options": "A. a red kite\nB. a paper boat\nC. a tin drum\nD. a glass bead"}
    show("step 8, letter and option text", "The object floats on water.\nB. a paper boat",
         spec=letter_spec, gloss={}, item=letter_item)
    show("step 8, letter and text disagree", "The object floats on water.\nC. a paper boat",
         spec=letter_spec, gloss={}, item=letter_item)

    sense_spec = {"labels": ["0", "1", "2"], "item_options": "options"}
    sense_item = {"options": "0. none of the senses below\n"
                             "1. the side of a river (Example: we sat on the bank)\n"
                             "2. a place that keeps money (Example: she went to the bank)"}
    show("step 7, option line of the item", "The sentence is about money.\n2. a place that keeps money",
         spec=sense_spec, gloss={}, item=sense_item)

    number_spec = {"labels": [str(i) for i in range(13)]}
    show("multi-digit label on the last line", "Paragraphs 1 and 2 are fine.\n12", spec=number_spec, gloss={})
    show("multi-digit label, two numbers joined", "1, 2", spec=number_spec, gloss={})

    print("Truncation rule TR-1 (label_parser.tr1_verdict)")
    for title, content in [("partial last line dropped", "MAYBE\nThe wording is vag"),
                           ("degenerate loop", "The same line again.\n" * 25)]:
        label, why, step = P.tr1_verdict(content, False, LABELS, GLOSS)
        result = f"label {label!r} (step {step})" if label is not None else f"no vote ({why})"
        print(f"  {title:<58s} -> {result}")


def early():
    print("Parsers of the four earlier tasks (early_parsers)")
    print("  parse_nli('<think>maybe neutral</think> Entailment.')      ->", E.parse_nli("<think>maybe neutral</think> Entailment."))
    print("  parse_nli('<think>neutral, or')                             ->", E.parse_nli("<think>neutral, or"))
    print("  parse_alphanli('Hypothesis 2 is more plausible.')           ->", E.parse_alphanli("Hypothesis 2 is more plausible."))
    print("  parse_toxicity('This comment is NON-TOXIC.')                ->", E.parse_toxicity("This comment is NON-TOXIC."))
    print("  parse_toxicity('TOXIC? No, NON-TOXIC.')                     ->", E.parse_toxicity("TOXIC? No, NON-TOXIC."))
    content = "<think>neutral</think> entailment"
    _, had, unclosed = E.strip_think(content)
    kind = NF.classify("n", content, from_reasoning=False, finish_reason="stop",
                       verdict_outside_think=E.parse_nli(content), had_think=had, unclosed_think=unclosed)
    print("  non_final_votes.classify, recorded 'n' but the answer says 'e' ->", kind)


def two_verdicts():
    print("Two verdicts in one answer (multi_verdict.classify, final reading)")
    menu = MV.menu_blocks(TEMPLATE, LABELS)
    cases = [
        ("one verdict", "The action is finished.\nYES"),
        ("two bare verdicts", "YES\nNO"),
        ("self-correction, the last line is final", "NO\nWait, I misread the tense.\nYES"),
        ("correction left unfinished", "NO\nHold on, I should check the tense again."),
        ("menu copied, then one verdict",
         "YES — it happened\nMAYBE — it may or may not have happened\nNO — it did not happen\nMAYBE"),
        ("only the menu copied",
         "YES — it happened\nMAYBE — it may or may not have happened\nNO — it did not happen"),
        ("label with the gloss of another label", "The wording is hedged.\nYES — it did not happen"),
    ]
    for title, content in cases:
        cls = MV.classify(content, LABELS, GLOSS, menu=menu, relaxed=True, gloss_mismatch=True)
        bucket = MV.final_bucket(cls, vote_is_final=True)
        verdict = "removal set" if bucket in MV.FINAL_RETRACT_BUCKETS else "kept"
        print(f"  {title:<42s} -> kind {cls['kind']}, subform {cls.get('subform')}, group {bucket} ({verdict})")


def conclusion_conflict():
    print("Sentence before the verdict asserts another label (conclusion_conflict.judge_cell)")
    rule = json.load(open(os.path.join(HERE, "..", "parsing", "conclusion_conflict_rule_v1.json"), encoding="utf-8"))
    task = "babe-1000"
    labels = rule["scope"]["sets"][task]["labels"]
    comp = CC.compile_set(rule, task, labels, None)
    cases = [
        ("conflict", "The wording takes a side. Therefore the sentence is BIASED.\nNONBIASED"),
        ("consistent", "The wording takes a side. Therefore the sentence is BIASED.\nBIASED"),
        ("conditional sentence, excluded", "If the source is unnamed, the sentence is BIASED.\nNONBIASED"),
        ("concessive sentence, excluded", "Although the tone is neutral, the sentence is BIASED.\nNONBIASED"),
        ("no assertion before the verdict", "The wording is plain.\nNONBIASED"),
    ]
    for title, content in cases:
        res = CC.judge_cell(content, comp, {})
        print(f"  {title:<42s} -> status {res['status']}, outcome {res.get('outcome')}, "
              f"asserted {res.get('asserted')}, final {res.get('final_label')}")


if __name__ == "__main__":
    chain()
    early()
    two_verdicts()
    conclusion_conflict()
