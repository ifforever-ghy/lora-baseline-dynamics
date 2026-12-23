# Shared prefixes in offline LoRA adaptation

**When correct and incorrect answers start with the same tokens, does subtracting the mean reward remove useful supervision?** This project studies a small arithmetic decoder where every legal answer and every shared prefix can be enumerated exactly. It tracks both the geometry of the LoRA updates and the probability assigned to correct answers.

[Figures and tables (PDF)](docs/figures.pdf) · [Run the notebooks](docs/notebooks.md) · [Training](docs/training.md) · [Verification](docs/evaluation.md) · [Data guide](results/README.md)

## What changed when we restored two tokens?

For each prompt, a centered objective **D** contrasts correct and incorrect answers. **G** adds positive supervision on the first two answer tokens. **H** adds the same number of terms at positions 5–6. We compared the three objectives using five new model seeds on the same 1,024 fresh prompts.

![By seed, D made 0, 1, 2, 13 and 25 errors. G made 0, 0, 2, 4 and 0. H made 0, 1, 2, 11 and 24. G increased legal probability in all five pairs.](figures/04_replication.png)

| Model | Greedy errors / 5,120 | Wrong by token 2 | Accuracy | Probability of a legal answer |
|---|---:|---:|---:|---:|
| Supervised base | 0 | 0 | 100.000% | 99.393% |
| D · Centered | 41 | 36 | 99.199% | 97.370% |
| G · Prefix | 6 | 2 | 99.883% | 98.344% |
| H · Later tokens | 38 | 35 | 99.258% | 97.534% |

**G mitigated damage from centered adaptation.** It corrected 35 errors and introduced none relative to D, a gain of 0.684 percentage points in accuracy. The original supervised base still performed best. Legal-answer probability increased by 0.975 percentage points for G relative to D. The first two tokens accounted for 0.906 points of that gain, or 93.0%.

**The size of the improvement varied sharply.** Two seeds accounted for 34 of the 35 corrections. Removing seed 109 leaves 16 errors for D and 6 for G across 4,096 evaluations. The five pairs give three wins and two ties for greedy errors, and five wins for legal probability. Exact two-sided sign tests across seeds give *p* = 0.25 after excluding ties and *p* = 0.0625, respectively. These are descriptive checks across very few seeds. Each seed saw the same prompts.

[Full replication table](tables/table2.md) · [Position breakdown](figures/05_positions.pdf) · [Paired comparisons](results/paired57.csv) · [Leave-one-seed-out checks](results/leave_one_out57.csv)

## Try it on CPU

Run commands from the repository root. The project contains the data generator, saved predictions and all 65 final models. No model downloads, API keys, Google Drive access or GPU are needed to inspect the results. The three [executed notebooks](notebooks/) also run independently in Colab with their embedded CSV excerpts.

### 1. Set up Python

The replay environment used Linux, CPython 3.12.14, PyTorch 2.8.0+cpu, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. On Linux with a CPU, use the following commands. For GPU training, install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) that matches the machine in place of the CPU wheel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 2. Inspect a real prediction and check the logs

```bash
python scripts/predict.py --seed 109 --arm D --prompt 904841=
python scripts/predict.py --seed 109 --arm G --prompt 904841=
python scripts/evaluate.py
python -m unittest discover -s tests -v
```

The prompt specifies a sum of 904 and a second addend in {841, 842, 843}. D emits `073+841`, which sums to 914. G emits `063+841`, which sums to 904. Every correct answer starts with `06`. This example was chosen from the seed with the largest improvement. [See the recorded responses](results/prompts20.csv) and [the test that checks the case](tests/test_findings.py).

The fast evaluator checks 57 adapter runs and 1,197 trajectory rows against the logs. To check the downloaded data and weight archives on Linux, run `sha256sum -c SHA256SUMS`.

### 3. Rebuild the figures and tables

```bash
# Replay all weights and logs, then reconstruct five figures and two tables.
python scripts/reproduce.py --threads 2

# Or redraw directly from the committed CSVs, without loading models.
python scripts/make_figures.py --out build/figures --formats png pdf svg
python scripts/make_tables.py --out build/tables
```

The full replay checks 66,560 greedy generations, the final spectra and the legal-answer probabilities. It writes a new set of plotting inputs and outputs under `build/reproduction/`, then compares the two LaTeX tables with the published values. Historical subspace overlaps use logged trajectories because the checkpoint archives retain final adapters. See [verification details](docs/evaluation.md) for the tolerances and single-seed checks.

For the four-page [figure booklet](docs/figures.pdf), run `mkdir -p build` and `pdflatex -output-directory=build docs/figures.tex` from the project root with TeX Live. The booklet uses the committed figures, tables and captions for the archived study.

## Why the prefix matters

The prompt `TTTaaa=` asks for `bbb+ccc` such that b + c = T and c is a, a + 1 or a + 2. The generator keeps the first two digits fixed for each operand. During adaptation, four precomputed answers per prompt include either one or three correct examples. The mean-centered reward coefficients sum to zero. At answer positions 1 and 2 the candidates have the same token and the same preceding context, so their direct gradient contributions cancel exactly. Other tokens can still change prefix predictions through shared model parameters.

![Example group for 429146= with centered rewards 0.75, −0.25, −0.25, −0.25. The shared first two digits have identical histories.](figures/01_cancellation.png)

### Separating prompt weighting from the signed contrast

Let *k* be the count of correct candidates. Let μ+ and μ− be the averages of the seven-token mean log probabilities of correct and incorrect candidates. Each objective minimizes the negative weighted mean of a prompt score.

| Score | Weight by *k* | Equal weights |
|---|:---:|:---:|
| Positive only, μ+ | A | B |
| Signed contrast, (μ+ − μ−) / 2 | C | D |

The centered prompt weight *k*(1 − *k*/4) equals 0.75 for both group types. E and F remove positions 1–2 and 5–6 from B, respectively. In loss units G = D + (B − E) and H = D + (B − F). All arms keep the denominator of seven and all teacher-forced contexts. H matches G in the number of terms and coefficient. The two positions differ in context, difficulty and gradient size.

The first 42 runs examined geometry. We used the change in effective rank from step 25 to 200, *Y*, with squared singular values normalized to a probability distribution. The weight-by-contrast interaction (*Y*ᴅ − *Y*ᴄ) − (*Y*ʙ − *Y*ᴀ) was +0.441 ± 0.144 at 5 × 10⁻⁴ and +0.055 ± 0.111 at 5 × 10⁻⁵ (mean ± sample SD, three seeds each). The independent replication tested D/G/H only. It did not retest the four-arm interaction.

[All 14 conditions](tables/table1.md) · [Learning curves](figures/02_dynamics.pdf) · [Interaction plot](figures/03_interaction.pdf) · [Loss code and gradient checks](src/objectives.py)

### Relationship to prior work

[Liu et al. (2026)](https://arxiv.org/abs/2611.08414) compare SFT, rejection sampling fine-tuning (RFT), centered RFT and GRPO on larger pretrained models. Their Figures 1–2 report a mid-rate rank rebound for SFT and RFT, and faster left-subspace rotation for centered methods at low rates under zero-B initialization.

Our A and D isolate an analogous offline weighting change on constructed candidates. Both show a net **decline** in effective rank after step 25 at every tested rate. At 5 × 10⁻⁶, mean overlap with the step-5 left subspace is **higher** for D than A at step 200 (0.456 versus 0.335), indicating less net rotation. In the five new seeds, G changes mean *Y* by only +0.0076 relative to D despite the improvement in decoding. This motivates checking token-level behavior alongside aggregate geometry.

The constructed groups, frozen small decoder, update normalization and Q/V-only adapters limit transfer. We did not evaluate online policy optimization, language benchmarks or the effect of removing the deliberately shared prefix. The comparison tests which mechanisms carry over to this controlled setting.

## Train from scratch

```bash
python scripts/train.py --dry-run
python scripts/train.py --smoke
# Full GPU experiment, including the eight supervised bases.
python scripts/train.py --phase all --device cuda --out runs
python scripts/reproduce.py --input runs --out build/refit
```

The CPU smoke test uses a tiny network and the validation split. The full run requires a CUDA runtime for the command shown and can incur compute charges. Rerunning a compatible job resumes it. Refit outputs stay separate from the archive. Hardware and library versions can change the training trajectory.

| Phase | Seeds | Conditions per seed | Runs |
|---|---|---|---:|
| [Original](notebooks/01_main_experiments.ipynb) | 11, 23, 47 | A–F at 5e-4 and A, D at 5e-5 | 24 |
| [Extension](notebooks/02_ablation_studies.ipynb) | Same three | G, H at 5e-4, B, C at 5e-5 and A, D at 5e-6 | 18 |
| [Replication](notebooks/03_independent_validation.ipynb) | 59, 71, 83, 97, 109 | D, G, H at 5e-4 | 15 |

- **Data.** The generator uses 32,768 supervised, 4,096 adaptation and 512 validation prompts. Each test has 1,024 prompts. Both tests use the same held-out sum pool and share no prompts or legal completions. [Generation code](src/dataset.py)
- **Model.** Four causal Transformer blocks, width 128, four heads, no dropout. Rank-8 query and value adapters use α = 16 and 16,384 trainable parameters. [Model code](src/model.py)
- **Optimization.** Each supervised base trained for 5,000 AdamW steps at 5e-4, batch 128, with selection by validation NLL. Each adapter trained for 200 Adam steps on batches of 32 prompt groups. Arms within a seed share a base, initialization and batch order. [Training protocol](docs/training.md)
- **Compute.** Original runs used Google Colab, a single Tesla T4 and PyTorch 2.14.1+cu130 in FP32. Across eight seeds the study used 40,000 supervised steps and 11,400 adaptation steps. See the [configuration files](configs/) and the per-seed metadata in [checkpoints](checkpoints/).

## References and assistance

- Chenruo Liu, Zihan Wang, Yijun Dong and Qi Lei. [Spectral and Subspace Dynamics of LoRA in Supervised Fine-Tuning and Reinforcement Learning](https://arxiv.org/abs/2611.08414), 2026.
- Edward J. Hu et al. [LoRA — Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
- Zhihong Shao et al. [DeepSeekMath — Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024.

ChatGPT and Codex assisted with study design, code, Colab execution, verification, figures and interpretation. The project uses PyTorch, NumPy, pandas and Matplotlib. The reported measurements come from the archived runs. The [tests](tests/) document the checks supporting them.
