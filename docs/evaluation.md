# Replaying the study

Use a fresh output directory for each invocation. The default `build/replay/` may already contain an earlier replay. Run these commands from the repository root.

## 1. Recover the logged metrics

```bash
python scripts/evaluate.py
```

This takes NumPy and pandas. It reads the eight ZIPs in `checkpoints/` without extracting them. It verifies the per-condition metadata, step counts, module roster, prompt pairing and split fingerprints. It checks each prediction against the arithmetic task, then compares model and trajectory summaries to the reference CSV files. Mismatches raise errors. Row order may differ. The numerical tolerances are absolute, 2e-6 for run metrics and 1e-10 for the archived trajectories. Timing is excluded from comparisons.

| Output | Unit | Source |
|---|---|---|
| `build/replay/runs.csv` | One row per adapter, 57 total | Greedy predictions, optimizer logs, spectra and endpoint metadata |
| `build/replay/trajectories.csv` | One point per run, step and aggregation, 1,197 total | The 8 Q/V modules, the 4 Q modules or the 4 V modules |

The ready-to-use `results/runs57.csv` additionally includes probability decompositions, provenance and diagnostic columns. The label `errors` counts wrong greedy strings. The first impossible character of a wrong answer is the earliest position at which no legal string can match the generated prefix. `err_pre2` counts these events at positions 1 and 2. Each observation has 1,024 prompts. Prompts repeat across models within a phase.

## 2. Recompute probabilities from checkpoints

```bash
python scripts/verify_weights.py --seed 59 --out build/seed59
python scripts/verify_weights.py --threads 2
```

This CPU pass needs PyTorch. The first command checks one SFT base and three adapters. The second checks all 65 models on their own paired test set, for 66,560 generations. It reloads weights using the restricted tensor loader, checks the test tensor hash, recomputes each adapter's final spectrum, and checks that every generated token maximizes its model's logits on the observed prefix. Causal masking makes this equivalent to checking a greedy rollout by induction. A difference at a near-tie is reported as a mismatch. Per-prompt positive and negative log scores use an absolute tolerance of 2e-5 to accommodate differences in CPU and CUDA floating point operations.

For each prompt there are three legal strings and six near misses. Every near miss shares six characters with a legal string. The three legal answers have identical first and second digits, then diverge at the third digit. One teacher-forced pass on these three paths thus suffices to recover all nine probabilities.

Define S(t) as the sum of probabilities over **distinct** length-t prefixes of legal answers, with S(0) = 1. The probability that the first impossible character occurs at t is S(t−1) − S(t). The script checks the masses against the published reference rows when using the bundled checkpoints. The output `probabilities.csv` contains the following fields.

- `seed,arm,lr` identify the model. SFT rows use the learning rate of the supervised stage.
- `valid` is S(7), `near` sums the six near misses and `offgrid` is the probability left outside these nine strings.
- `loss_1` through `loss_7` contain the first-exit masses. `fail2` sums the first two. All masses and accuracy are fractions in [0, 1].
- `accuracy` is the fraction of legal greedy responses, which can be high even if legal probability mass falls.

Join adapter probabilities to `runs.csv` by `seed,arm,lr`. Exclude SFT from adaptation counts. Geometry overlaps require the step-5 subspace, so they are verified against logs in the fast pass. Final spectra, norms and numerical ranks can be checked directly against the archived weights.

## 3. Check a new training run

```bash
python scripts/evaluate.py --input runs --out build/new
python scripts/verify_weights.py --input runs --out build/new
```

Point `--input` at a parent of seed directories, one seed directory, or a single study ZIP. Only complete 200-step research branches are supported. Smoke tests use shorter validation runs and have their own checks. Custom directories are checked for internal consistency, allowing a subset of the study and differences between devices. To also require all 57 rows and numerical agreement in the logged metrics, use `scripts/evaluate.py --input runs --compare`. Keep fresh results separate from the archived references.
