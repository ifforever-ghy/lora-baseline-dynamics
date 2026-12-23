# Training and inference

Run commands from the repository root with the dependencies in the [README](../README.md). The data generator is local. Training starts from a randomly initialized character decoder and requires no outside model, dataset or account.

## Inspect the models first

```bash
python scripts/predict.py --seed 109 --arm D --prompt 904841=
python scripts/predict.py --seed 109 --arm G --prompt 904841=
```

The archived D model emits `073+841`. G emits `063+841`, a valid sum of 904. Both decode seven characters greedily over the full vocabulary. This single example illustrates how an early error can invalidate the answer. For aggregate checks see [evaluation](evaluation.md).

`--input` accepts the directory of bundled ZIPs (the default), one seed ZIP, or the output root of a training job. Use `--arm SFT` for the selected base. The same loader is available from Python.

```python
from src.model import load_model, predict

model = load_model("checkpoints", seed=11, arm="D", lr=5e-5)
print(predict(model, "904841="))
```

## Choose a training job

```bash
# Show the complete matrix without training.
python scripts/train.py --dry-run

# Run the CPU pipeline on a small network. No test scores are produced.
python scripts/train.py --smoke

# Train one supervised base and one adapter.
python scripts/train.py --phase exploratory --seed 11 --arm A --lr 5e-4 --device cuda --out runs

# Complete all 14 adapters for the same seed, reusing the base.
python scripts/train.py --phase exploratory --seed 11 --device cuda --out runs

# Run only the 15 replication conditions.
python scripts/train.py --phase replication --device cuda --out runs

# Complete the entire study.
python scripts/train.py --phase all --device cuda --out runs
```

Each command stands alone. The default research job uses CUDA. Use `--device cpu` for CPU execution. The [smoke configuration](../configs/smoke.json) uses seed 0, one 32-wide block, four supervised steps and five steps per D/G/H adapter. It evaluates only the validation split and writes to `runs/smoke/0/` by default. Keep smoke and research outputs separate.

| Stage | Seeds | Learning rate and objectives per seed | Adapters |
|---|---|---|---:|
| [Exploratory](../configs/exploratory.json), first batch | 11, 23, 47 | 5e-4 A–F and 5e-5 A, D | 24 |
| Exploratory extension | Same three | 5e-4 G, H and 5e-5 B, C and 5e-6 A, D | 18 |
| [Replication](../configs/replication.json) | 59, 71, 83, 97, 109 | 5e-4 D, G, H | 15 |

There are eight supervised bases and 57 adapters. Within each seed, all branches share the same selected base, initial adapter factors and minibatch order. A comparison between objectives is paired by seed.

## Data and pairing

The prompt `TTTaaa=` specifies a target sum T and lower bound a. Valid outputs are `bbb+ccc` with b + c = T and c in {a, a+1, a+2}. Each integer has three digits including leading zeros. The vocabulary is `0123456789+=`. The generator restricts a and T so the three choices of each operand differ only in the last digit. Pairing the three possible left operands with the three possible right operands gives three legal strings and six near misses.

[The generator](../src/dataset.py) uses seed 2701 and partitions target sums within hundreds bands before sampling prompts. The SFT pool has 32,768 prompts with three valid answers each. The offline adaptation pool has 4,096 prompts with four candidates each. Validation has 512 prompts and testing has 1,024, both with all nine candidate strings per prompt.

The replication keeps the same training and validation data. Seed 570271 draws fresh prompts from the original pool of 90 test sums, excluding anchors within two units of an old anchor at the same sum. This yields zero shared prompts and zero shared legal answer strings. The new draw contains 89 of the original sums. The five replication seeds share this one new test set. This design checks sensitivity to prompts and training seeds within the same task.

## Model and optimization

- **Decoder.** Four pre-normalized causal Transformer blocks, width 128, four heads, learned positions and a 512-wide GELU feed-forward network. No dropout. The first answer digit is predicted at the equals sign.
- **Supervision.** AdamW, learning rate 5e-4, weight decay 0.01, batch size 128, 5,000 updates. A NumPy generator seeded with the model seed plus 1,010 draws prompts and legal completions uniformly with replacement. Every 250 updates the model is scored on all legal validation completions. The earliest minimum validation token NLL selects the base.
- **LoRA.** Freeze the base and adapt query and value projections in all four blocks. Each update matrix is (16/8) BA with rank 8. Initialize A with Kaiming uniform on CPU at seed plus 10,000 and B with zeros. The 16,384 trainable parameters receive 200 Adam updates. Both training stages clip the global gradient norm at 1 and use constant learning rates.
- **Pairing.** A NumPy generator at seed plus 121 permutes each stratum without replacement per pass. Every batch of 32 contains 16 prompts with one legal candidate and 16 with three. Candidates stay fixed during training. This is an offline objective experiment.

## Objectives

Let k count the correct candidates among four. Score each candidate by its mean teacher-forced log probability over the seven response tokens. Let μ+ and μ− be the averages of these scores within the correct and incorrect candidates. Minimize the negative weighted mean of the following per-prompt scores across the batch.

| Arm | Score | Prompt weight |
|---|---|---|
| A | μ+ | k |
| B | μ+ | k(1 − k/4) |
| C | (μ+ − μ−)/2 | k |
| D | (μ+ − μ−)/2 | k(1 − k/4) |

For k equal to 1 or 3, the B and D weights are both 3/4. E removes the direct contributions of response positions 1–2 from B. F removes positions 5–6. Both retain the full teacher-forcing context and divide by seven. In loss units G = D + (B − E) and H = D + (B − F), with restoration coefficient 1.

Positions 1–2 have identical tokens **and** identical preceding contexts across the group. Their direct contributions therefore cancel in D. Positions 5–6 also have shared tokens, but their preceding contexts can differ. The controls isolate these direct score terms. Shared parameters still allow the other positions to change prefix predictions. See [objective implementations and gradient checks](../src/objectives.py).

## Outputs, resumption and validation

Each seed has its own directory under `--out`. Rerun the same command to continue after an interruption. Use a single writer per seed. The script checks the stored configuration, input hashes and recorded environment before continuing. Choose a fresh directory after a code change or a change to the recorded environment.

- `spec.json`, `schedule.csv`, `checks.json` and `test.pt` record setup, pairing, algebra checks and research test inputs.
- `sft.pt` saves optimizer state at validation steps. `best.pt` stores the selected base. `sft_history.json` records the selection trace.
- A branch such as `11/A_5e-04/` contains `train.csv`, `geometry.json`, `predictions.csv`, adapters at steps 5, 25, 100 and 200, and `resume.pt` from step 25 onward. `done.json` marks a completed branch. The bundled archives retain the selected bases and final adapters for inference.
- `probability_mass.csv` is regenerated from reloaded weights. The script verifies mean correct and incorrect token log scores against recorded values. `finished.json` marks completion of a seed's full roster.

Geometry is measured at steps 5, 10, 25, 50, 100, 150 and 200. [The SVD code](../src/metrics.py) computes effective rank as the exponential of the entropy of normalized squared singular values. Subspace overlap is the squared Frobenius norm of the cross-product of two orthonormal bases divided by the retained dimension. Step 5 supplies the reference. Undefined overlaps are missing.

The archived Colab runs used PyTorch 2.14.1+cu130. Training requests deterministic FP32 arithmetic, disables TF32 and uses the CUDA math attention backend. Floating-point differences can accumulate across devices and library versions. Use the saved checkpoints for exact historical comparisons. Run the following regression tests for the split hashes, batch schedules, objective gradients, decoding, spectrum and CPU pipeline.

```bash
python -m unittest discover -s tests -p 'test_training.py' -v
```
