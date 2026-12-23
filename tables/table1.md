# Table 1. Exploratory conditions across three learning rates

| LR | Arm | Y ± SD | eRank 200 | L | Acc. (%) | Valid (%) | Errors | Prefix |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 × 10⁻⁴ | A | −0.720 ± 0.092 | 3.559 | 0.2875 | 99.935 | 99.505 | 2 | 2 |
| 5 × 10⁻⁴ | B | −0.968 ± 0.109 | 3.606 | 0.2485 | 99.935 | 99.446 | 2 | 2 |
| 5 × 10⁻⁴ | C | −0.554 ± 0.269 | 3.596 | 0.3116 | 99.284 | 97.344 | 22 | 14 |
| 5 × 10⁻⁴ | D | −0.362 ± 0.109 | 3.686 | 0.3251 | 98.698 | 96.535 | 40 | 34 |
| 5 × 10⁻⁴ | E | −1.070 ± 0.174 | 3.361 | 0.2477 | 99.935 | 99.424 | 2 | 2 |
| 5 × 10⁻⁴ | F | −0.968 ± 0.116 | 3.595 | 0.2484 | 99.935 | 99.442 | 2 | 2 |
| 5 × 10⁻⁴ | G | −0.339 ± 0.113 | 3.713 | 0.3241 | 99.805 | 98.051 | 6 | 1 |
| 5 × 10⁻⁴ | H | −0.360 ± 0.110 | 3.688 | 0.3254 | 98.633 | 96.615 | 42 | 36 |
| 5 × 10⁻⁵ | A | −0.709 ± 0.205 | 3.587 | 0.3274 | 99.967 | 99.404 | 1 | 1 |
| 5 × 10⁻⁵ | B | −0.714 ± 0.258 | 3.877 | 0.2589 | 99.967 | 99.364 | 1 | 1 |
| 5 × 10⁻⁵ | C | −0.726 ± 0.262 | 3.433 | 0.3916 | 99.967 | 99.300 | 1 | 1 |
| 5 × 10⁻⁵ | D | −0.677 ± 0.250 | 3.415 | 0.4302 | 99.967 | 99.298 | 1 | 1 |
| 5 × 10⁻⁶ | A | −0.490 ± 0.122 | 3.813 | 0.3347 | 99.967 | 99.271 | 1 | 1 |
| 5 × 10⁻⁶ | D | −0.346 ± 0.060 | 3.768 | 0.4560 | 99.967 | 99.260 | 1 | 1 |

Each condition has 3,072 evaluations of the same 1,024 prompts across seeds 11, 23 and 47. LR is the adapter learning rate. eRank 200 is the final effective rank. The 14 rows cover all 42 exploratory runs in `runs57.csv`.

Counts sum greedy generations across seeds. Prefix counts the subset of errors whose first impossible character is at position 1 or 2. Acc. is exact greedy accuracy. Valid sums the model probabilities of all three legal answers. Y is the change in effective rank from step 25 to 200, reported as the mean and sample standard deviation across paired seeds. L is left-subspace overlap between steps 5 and 200. Other continuous values are seed means.

Run `python scripts/make_tables.py` from the repository root to regenerate this table from recorded results. The LaTeX fragment requires `booktabs`.
