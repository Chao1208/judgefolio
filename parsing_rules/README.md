# Parsing rules

This directory (`parsing_rules/` in the repository) holds the implementation of the rules that map the free-text answer of a judge to a label of the task (Appendix G.1 of the paper). An answer that does not correspond to a unique option gets no vote and is treated as missing.

The code uses the Python standard library only and was run with Python 3.12. It does not call any model. The functions take the text of an answer, the response object that carries it, and the settings of the task (labels, prompt template, options of the item, rule file); the checks applied after collection also take the vote that was recorded for the answer. No function takes a gold label or the name of a judge as input.

## Files

| File | Content |
|---|---|
| `parsing/label_parser.py` | The parsing chain used for 228 tasks. Entry point `judge_vote`. |
| `parsing/early_parsers.py` | The parsers of the four tasks collected with earlier collectors: `parse_nli`, `parse_alphanli`, `parse_toxicity`. |
| `parsing/non_final_votes.py` | For the same four tasks, the criterion for votes that were not read from the final answer. |
| `parsing/multi_verdict.py` | Detection of answers that give two or more different labels as verdicts. |
| `parsing/conclusion_conflict.py`, `parsing/conclusion_conflict_rule_v1.json` | Detection of answers in which the sentence right before the final verdict asserts a different label, and its rule file. |
| `parsing/task_specs.json` | Label set and parsing switches of each of the 232 tasks. |
| `examples/parsing_demo.py` | An offline demonstration on made-up answers. |

## Reading a vote

For a task parsed by `label_parser.judge_vote`, the entry of the task in `task_specs.json` is the `spec` argument, and the glosses of the labels are read from the prompt template of the task. Run from this directory (`parsing_rules/`):

```python
import json, sys
sys.path.insert(0, "parsing")
import label_parser as P

spec = json.load(open("parsing/task_specs.json"))["tasks"]["adept-1500"]
template = open("../" + spec["prompt"]).read()        # prompts/<split>/<task>.txt of this repository
gloss = P.option_glosses(template, spec["labels"])

answer_text = "The added word makes the event harder to picture.\nLESS"        # a made-up answer
response = {"choices": [{"finish_reason": "stop", "message": {"content": answer_text}}]}
item = None
label, why, extra = P.judge_vote(answer_text, spec, gloss, response, item)
print(label, why)        # LESS None
```

`response` is the chat-completion response (a JSON string or a dict); only `finish_reason`, `usage` and the message are read. `item` is only needed for tasks whose entry has `item_options` or `letter_options`, where it holds the options of the item. The result is `(label, None, extra)` or `(None, reason, extra)`.

The chain, in order (the docstring of `label_parser.py` and the comments above each step give the exact forms):

1. Closed `<think>...</think>` blocks are removed. An unclosed block gives no vote.
2. The last non-empty line is exactly one label. Otherwise the first line is exactly one label, unless one of the last two lines gives another label.
3. Exactly one label occurs in the body (a multi-character label counts as a whole word in its exact case; a one-character label counts only in verdict form, and a multi-digit number only as a whole last line).
4. Exactly one full line equals an option line of the prompt.
5. After formatting residue is removed, the last line equals a label or an option line.
6. The last line equals the gloss of exactly one label.
7. For the task with numbered options per item, the last line equals one option line of the item.
8. For tasks with lettered options, the last line is a letter followed by the text of that option.

An answer cut off by the output limit only goes through the two whole-line forms of step 2. An answer whose text is empty, with content only in the reasoning field of the response, gives no vote.

`labels` in `task_specs.json` are the options that the prompt offers, in the order used by the parser. For three tasks the set of labels differs from `data/labels.json`, which lists the labels of the released votes: `truthful-qa-817` and `processbench-long-742` (some options never occur in the votes) and `gug-1500` (two options are merged in the released votes). For 132 other tasks the two files list the same labels in a different order. The integers in `data/votes/` index `data/labels.json`, so map a parsed label to a vote by its name, not by its position in `task_specs.json`.

## Rules applied after collection

The following rules were applied to the collected answers. For the first three, the code flags cells; a flagged cell was then read by a reader who saw neither the gold label nor whether the vote was right, and only confirmed cells were changed.

- Two verdicts (`multi_verdict.py`). An answer whose body gives two different labels as verdicts has no unique verdict. When the answer itself states which label it chooses, the vote is the stated label. Otherwise the judge was queried once more with the same prompt, and the cell is missing if the new answer again gives two labels without a statement.
- Conclusion before the verdict (`conclusion_conflict.py`). When the sentence right before the verdict of the last line asserts a different label, the cell is flagged; a confirmed cell is missing. The rule is defined for the 63 tasks listed in `conclusion_conflict_rule_v1.json`.
- Truncation rule TR-1 (`label_parser.tr1_verdict`), for answers cut off by the output limit.
- Step 8 of the chain was added after the first tasks had been collected and was applied to their stored answers; it only gives a vote where the earlier steps give none. Steps 3 to 6 and the guards of the chain also reached their final form after the first tasks had been collected, and the stored answers of those tasks were read again with the final chain.

The released votes in `data/votes/` already reflect all rules above.

One criterion was registered and not applied. For the four earlier tasks, `non_final_votes.py` gives the criterion for a vote that was not read from the final answer (for example, a vote read from the reasoning field, or from an answer cut off by the output limit). 131 such votes were registered (one of them by hand), all in the three ChaosNLI tasks. They are kept in `data/votes/`, as in the analyses of the paper.

## Example

```
python examples/parsing_demo.py
```

prints, for a set of made-up answers, the label that each rule reads or the reason why there is no vote. The example can be run from any directory.

## Not included

The collection code (API client, caching, retries) and the scripts that write vote files are not part of this directory. Some cells whose answer could not be parsed or was cut off were queried once more, and a small number of cells were removed or corrected by hand after a case-by-case review; the scripts and registers of these steps are not part of this directory either.

The full answers are not released, so the votes cannot be regenerated from this directory alone. On the answers whose complete text was kept with the vote records (87% of all cells), re-reading with this code returns the released vote in all but 275 of 7.9 million cells; the remaining cells were changed after a reader's confirmation under the rules above, or were withdrawn for reasons unrelated to parsing.

Two early re-parsing passes, which together rewrote 29 vote rows in three tasks, were run with scripts that were not kept. The rules they applied are the first-line form of step 2 and the label aliases in `early_parsers.py`.

## Notes on the code

Five lines of the parsing code contain Chinese characters (label aliases, an answer prefix and character ranges in regular expressions), and three more lines match full-width punctuation. In `conclusion_conflict_rule_v1.json`, eight regular expressions contain Chinese characters and three more contain full-width punctuation only, all stored as `\u` escapes. They are part of the parsing logic, because an answer can be written in Chinese, and are kept as they were.

Names such as `r2_rules` (a switch in `task_specs.json`: when it is set, `judge_vote` also returns `finish_reason`, `usage`, and the length and hash of the answer for the vote record; the label does not depend on it), `TR-1`, the rule names `A1-b`, `B2` and `B3`, and the dated rule versions in `multi_verdict.py` (`2026-10-16b` to `2026-10-16d`) are internal identifiers of rules and rule sets. They are kept so that the code is unchanged.

`multi_verdict.menu_blocks` takes the prompt of the item: for a template whose option lines contain item placeholders (`tonhauser-proj-672`), pass the filled prompt, not the template.

## License

The files of this directory, including the two JSON files, are released under the MIT License (`LICENSE` at the root of the repository).
