# Diff algorithm

`tt diff A B` compares two runs structurally and reports the **first observed
behavioral divergence**. It is deterministic, CPU-only, and uses no embeddings or
LLM judge.

## Two stages

### Stage 1 — structural alignment (LCS)

Each span is reduced to a token `(kind, name)` — e.g. `("tool", "search_repo")`
or `("llm", "responses.create")`. Two tokens are equal iff both fields match.

The two span sequences are aligned with the **Longest Common Subsequence** DP and
backtracked into an ordered list of steps:

| step | meaning |
|---|---|
| `MATCH`  | aligned pair, equal token |
| `INSERT` | present in B only (added in run B) |
| `DELETE` | present in A only (removed from run A) |

This is why two traces of **unequal length** (an agent that took an extra step,
or skipped one) still align correctly along their shared backbone, instead of
misaligning every subsequent row the way a naive line-diff would.

LCS is `O(m·n)`. When several alignments share the maximum LCS length on
`(kind, name)`, we pick one deterministically by lexicographic score:

1. **Primary** — maximize the number of aligned token matches (the LCS length).
2. **Secondary** — among those, maximize aligned pairs whose `input` is identical
   (same rules as `jsondiff.diff_values`).
3. **Tertiary** — among those, maximize aligned pairs whose `output` and error
   state agree (same rules as Stage 2 classification).

When backtracking, if an INSERT or DELETE ties with taking a MATCH on identical
repeated tokens, we prefer the edit so the shared prefix lines up and the extra
span is reported at the correct index (append at the end, not shifted to the
start). Between INSERT and DELETE at equal score we still prefer INSERT.

The same pair of runs always produces the same alignment.

> **Why LCS and not Needleman–Wunsch?** With binary token equality and no
> substitution score, NW collapses to LCS, so the simpler algorithm wins. The
> `align()` function is shaped so a scored variant can drop in later — the
> documented upgrade for the case where "same kind, different name" should count
> as a *mismatch* (e.g. two consecutive `llm` spans that differ only in args)
> rather than as two gaps.

### Stage 2 — field diff

For each `MATCH` step, the aligned spans' `input` / `output` / `error` are
compared with a small recursive JSON differ that emits path-tagged deltas
(`input.path`, `output.0.id`, …). Lists diff by index; dicts by key.

## Divergence taxonomy

Each aligned position is classified into at most one kind (the first that
applies, so we never speculate beyond the structural fact):

| kind | when |
|---|---|
| `CONTROL_FLOW` | a span in one run but not the other (INSERT / DELETE) |
| `INPUT_DIVERGENCE` | aligned pair, same token, `input` differs |
| `OBSERVATION_DIVERGENCE` | aligned TOOL, same input, `output` differs |
| `DECISION_DIVERGENCE` | aligned LLM, same input, `output` differs (the model decided differently) |
| `ERROR_DIVERGENCE` | aligned pair whose error state differs |

`PERFORMANCE` drift (duration change) is detected but reported **separately** —
timing is not a behavioral change and is never mixed into the semantic diff.

## First divergence

The first step (in alignment order) that is INSERT/DELETE or whose aligned pair
has a field difference. The report shows its position, the field-level A/B
values, the type, the downstream structural distance (spans affected after it),
and the outcome transition (`PASS → FAIL`).

We report *first observed behavioral divergence*, **not** root cause — the latter
is a causal claim this tool deliberately does not make.

## Honest positioning

The ingredients are old: LCS / Needleman–Wunsch are 1970s bioinformatics; JSON
diffing is solved (`deepdiff`, `dictdiffer`); single-trace agent analysis
(TraceSIR, FALAT, CHIEF) and replay-fidelity diffing (agrepl) already exist.
TraceTape's contribution is the **clean composition** of pairwise structural
alignment + recursive field diff + first-divergence localization into one tiny,
dependency-free, library-usable tool — an engineering contribution, not a new
algorithm.
