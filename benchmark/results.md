# TraceTape benchmark

Synthetic 50-trace run (pure CPU, no network, no API key).

| metric                    | value |
|---------------------------|-------|
| replay fidelity           | 100.0% |
| first-divergence accuracy | 100.0% |
| record wall time          | 2769.8 ms |
| replay wall time          | 1217.8 ms |
| replay speedup            | 2.3x |
| upstream calls (live)     | 273 |
| upstream calls (replay)   | 0 |

## Method

* **Replay fidelity**: generate a random tool-only program, record it, then
  replay and assert the agent's output list is byte-identical to the live run.
  Expected 100% (the replay contract).
* **First-divergence accuracy**: take a random span sequence, mutate *one* span's
  input or output in place (token unchanged -> exact LCS alignment), and check
  `compare(...).first_divergence.step_index` equals the mutated index. Expected 100%.
* **Cost**: replay never calls a live boundary, so upstream calls are always 0.
