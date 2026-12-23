# Table 2. Paired replication on new prompts

| Arm | Errors | Prefix | Acc. (%) | Valid (%) | Exit 1–2 (%) | Exit 5–6 (%) | Y ± SD | L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 0 | 0 | 100.000 | 99.393 | 0.061 | 0.013 | — | — |
| D | 41 | 36 | 99.199 | 97.370 | 1.174 | 0.199 | −0.297 ± 0.145 | 0.3286 |
| G | 6 | 2 | 99.883 | 98.344 | 0.268 | 0.171 | −0.290 ± 0.144 | 0.3277 |
| H | 38 | 35 | 99.258 | 97.534 | 1.124 | 0.091 | −0.293 ± 0.149 | 0.3275 |

Each row covers 5,120 evaluations of the same 1,024 new prompts across seeds 59, 71, 83, 97 and 109. Every adapter uses a learning rate of 5 × 10⁻⁴. SFT is the selected base for each seed, so LoRA geometry is undefined. Exit denotes the probability of first leaving the legal answer tree in the specified pair of positions. Generation metrics come from `probability20.csv`, checked against the 15 corresponding adapter rows in `runs57.csv`.

Counts sum greedy generations across seeds. Prefix counts the subset of errors whose first impossible character is at position 1 or 2. Acc. is exact greedy accuracy. Valid sums the model probabilities of all three legal answers. Y is the change in effective rank from step 25 to 200, reported as the mean and sample standard deviation across paired seeds. L is left-subspace overlap between steps 5 and 200. Other continuous values are seed means.

Run `python scripts/make_tables.py` from the repository root to regenerate this table from recorded results. The LaTeX fragment requires `booktabs`.
