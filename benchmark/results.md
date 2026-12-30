# TraceTape benchmark

Synthetic 10-trace run (pure CPU, no network, no API key).

| metric                    | value |
|---------------------------|-------|
| replay fidelity           | 100.0% |
| first-divergence accuracy | 100.0% |
| record wall time          | 242.1 ms |
| replay wall time          | 16.6 ms |
| replay speedup            | 14.6x |
| upstream calls (live)     | 49 |
| upstream calls (replay)   | 0 |

## Method

* **Replay fidelity**: generate a random tool-only program, record it, then
  replay and assert the agent's output list is byte-identical to the live run.
  Expected 100% (the replay contract).
* **First-divergence accuracy**: take a random span sequence, mutate *one* span's
  input or output in place (token unchanged -> exact LCS alignment), and check
  `compare(...).first_divergence.step_index` equals the mutated index. Expected 100%.
* **Cost**: replay never calls a live boundary, so upstream calls are always 0.
