# IFICON: reference results of the paper (three seeds)

Mean relative error over the 19 problem types (9,500 test prompts), raw final weights (`metrics_final_raw.json`).

| Seed | 1 demo | 2 | 3 | 4 | 5 demos |
|---|---|---|---|---|---|
| 1 | 0.1267 | 0.0839 | 0.0713 | 0.0663 | 0.0653 |
| 2 | 0.1266 | 0.0858 | 0.0745 | 0.0708 | 0.0692 |
| 3 | 0.1275 | 0.0873 | 0.0756 | 0.0714 | 0.0694 |
| **mean ± sd** | **0.1270 ± 0.0005** | **0.0857 ± 0.0017** | **0.0738 ± 0.0022** | **0.0695 ± 0.0028** | **0.0680 ± 0.0024** |

Each folder holds the run settings (`run_config.json`, including the exact `QIFICON_*` environment and 4,795,185
parameters) and the per-type metrics for the raw and the averaged (EMA) final weights. Seed 1 is the run analysed in the paper.
