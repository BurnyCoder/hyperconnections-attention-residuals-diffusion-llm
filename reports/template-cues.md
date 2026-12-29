# Do both locations force a two-step deduction?

A rule based on word order and word identities solved 128/128 container-change pairs without reading which container was where. Swapping the two container names in the location statements reduced that to 0/128. This post hoc check identifies a shortcut in the questions. It cannot tell us whether any model used it.

| Case | Prompt | Follows the facts | Follows the cue |
| --- | --- | --- | --- |
| Original | A bird flew by. The basket was in the garden. The hat was in the kitchen. Tom left the toy in the basket. The toy was in the | garden | garden |
| Swapped | A bird flew by. The hat was in the garden. The basket was in the kitchen. Tom left the toy in the basket. The toy was in the | kitchen | garden |

The control exchanges the subjects of the location sentences. It keeps the order of the locations and the object’s placement unchanged. A [symbolic check](../src/residual_lab/probe_check.py) follows both links and verifies the reversed key for every prompt. The intervention changes text only in memory. There are no new model scores.

| Rule | Correct prompts | Both prompts correct |
| --- | --- | --- |
| Parity only | 192/256 | 64/128 |
| Full rule | 256/256 | 128/128 |
| Full rule after swapping | 0/256 | 0/128 |

## What the rule can see

The rule reads one prompt at a time. It never sees the candidate list, labels, pair ID, name, or subjects of the location sentences. It uses the [generator’s](../src/residual_lab/probes.py) fixed word lists. Count from zero in both lists.

1. Find the container in the placement sentence in this list — bag, box, basket, hat. Call its index `c`. Choose the first location for even `c` and the second for odd `c`. This is the parity rule.
2. Only when placement comes first, find the chosen location in this list — park, garden, kitchen, room, forest, house, yard, school. Call its index `p`. Switch to the other location if the remainder of `c − p` modulo four is one or two.

This is a counterexample to the claim that a perfect score would require connecting the two facts. We derived the rule after seeing the template. Its accuracy describes this finite set only. The original task results stand. The story continuation test uses different data and no template answers.

For a future evaluation, include both bindings for every fixed placement and sentence order, balance names and location order independently, and reserve unseen templates. Score whether answers change correctly when only the bindings change.

[Frozen questions and responses](../results/T01/reasoning.jsonl.zst) · [Counts](../results/independent-audit/2026-12-29/template-cues.json) · [Calculation](../src/residual_lab/template_cues.py) · [CheckList](https://aclanthology.org/2020.acl-main.442/) · [HANS](https://aclanthology.org/P19-1334/)
