# Reading the saved results

Use [runs57.csv](runs57.csv) as the adapter index. Each row represents one training seed, one objective and one learning rate. `source` distinguishes the 24 original, 18 extension and 15 replication runs. `phase` combines the first two batches under `exploratory`. Rows from different phases refer to different test sets.

## Which data produced each result?

| Artifact | Input | How to check it |
|---|---|---|
| [Figure 1](../figures/01_cancellation.pdf) | [example_group.csv](example_group.csv) | First group from `make_data(2701)`, adaptation split |
| [Figure 2](../figures/02_dynamics.pdf) | [trajectories42.csv](trajectories42.csv) | Select `projection=All`, arms A and D |
| [Figure 3](../figures/03_interaction.pdf) | [runs57.csv](runs57.csv) | Pair A–D by seed at the two rates with all four arms |
| [Figure 4](../figures/04_replication.pdf) | [probability20.csv](probability20.csv), [transitions57.csv](transitions57.csv) | Pair D/G/H by seed. Compare greedy errors and total legal probability |
| [Figure 5](../figures/05_positions.pdf) | [probability20.csv](probability20.csv) | Sum `loss_1` and `loss_2` for early exits. Sum all seven columns for total exit |
| [Table 1](../tables/table1.md) | [runs57.csv](runs57.csv) | Group the exploratory subset by arm and rate |
| [Table 2](../tables/table2.md) | [runs57.csv](runs57.csv), [probability20.csv](probability20.csv) | Include the five SFT controls alongside 15 replication adapters |
| Worked example | [prompts20.csv](prompts20.csv), [test57.csv](test57.csv) | Select seed 109 and prompt `904841=`. Preserve leading zeros |

## Units and pairing

- `accuracy`, `valid`, `near`, `offgrid` and `loss_1` through `loss_7` are fractions. The suffix `_pp` denotes percentage points. A difference of 0.01 corresponds to one percentage point.
- `valid` sums the probabilities of the three correct strings. `near` sums the other six strings in the nine-answer grid. `offgrid` covers all remaining outputs. The seven first-exit masses sum to `1 − valid`. `fail2` adds the first two. [Computation](../src/verification.py)
- `errors` and `err_pre2` count greedy decodes. A wrong answer is first invalid at the earliest character where no legal answer can share the generated prefix. `margin` is the difference between the mean per-token log probabilities of the three legal answers and the six near misses.
- `erank` uses normalized squared singular values at step 200. `delta_erank` subtracts the step-25 value. `left` and `right` use the step-5 reference. Trajectories average over eight Q/V modules or over four modules of a single type. [Definitions](../src/metrics.py)
- `differences57.csv` and `paired57.csv` use signed differences, so a negative change in errors favors the first arm. `effects57.csv` also reports `net_fewer` as errors before minus errors after. `summary57.csv`, `effects57.csv` and `paired57.csv` focus on D/G/H at 5e-4 in each phase. `paired42.csv` includes exploratory contrasts.
- `leave_one_out57.csv` drops one training seed at a time. `target_effects15.csv` and `target_sensitivity15.csv` describe the 89 target sums represented in the replication. They do not supply 89 independent training replicates.
- `probability45.csv` covers 42 exploratory adapters and three bases. `probability20.csv` covers 15 replication adapters and five bases. `prompts20.csv` contains the 20,480 individual replication responses. The [eight seed archives](../checkpoints/) contain raw predictions for every model, including all exploratory responses.

## Rebuild the main comparisons

From the root, `python scripts/reproduce.py` reads the original logs and tensors, verifies them against the reference data and writes a compact set of plotting inputs to `build/reproduction/results/`. It rebuilds the two tables and all five figures. The compact tables contain the columns used for plotting. Other archived files preserve supplementary diagnostics from the experiment, including timings, sensitivity analyses and model reload checks. The [replication notebook](../notebooks/03_independent_validation.ipynb) walks through the key paired comparisons.
