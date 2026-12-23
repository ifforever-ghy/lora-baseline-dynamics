# Run the notebooks

The three notebooks ship with executed tables and figures. Open any one in Jupyter or use **File → Upload notebook** in Colab and select **Runtime → Run all**. A CPU runtime is sufficient. The default analysis needs no checkpoint, Drive mount, project upload or network request from the code.

| Notebook | Data | Main check |
| --- | --- | --- |
| [01 · Main experiments](../notebooks/01_main_experiments.ipynb) | 24 original runs | Compare rank changes and subspace overlap at two learning rates. |
| [02 · Ablation studies](../notebooks/02_ablation_studies.ipynb) | 42 exploratory runs, including the original 24 | Separate prompt weighting from the signed contrast and inspect position-specific controls. |
| [03 · Independent validation](../notebooks/03_independent_validation.ipynb) | 15 new runs and five frozen bases | Pair errors by seed, trace probability loss by position and test sensitivity to individual seeds. |

The folded **Source data** cell holds plain CSV excerpts. Each notebook searches its current directory and its parents for `results/runs57.csv`. When it finds the project, it reads the source tables and checks every selected column and row against its embedded copy. The notebook stops if the values disagree beyond numerical tolerance. Outside the project, it runs on those embedded rows. The analyses always refer to the archived experiments.

## Check the saved analyses locally

In a Python environment with the project dependencies, run the following from the project root. The check executes each notebook in memory without changing the saved files.

```sh
python -m pip install nbclient nbformat ipykernel
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

for path in sorted(Path("notebooks").glob("*.ipynb")):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    NotebookClient(book, timeout=120, kernel_name="python3", record_timing=False).execute()
    print("Passed", path.name)
PY
```

## Optional GPU training in Colab

The last cell in each notebook prints one training command. Its `REFIT` switch defaults to `False`. A fresh training run requires a GPU runtime and can consume Colab compute units.

1. Select a GPU runtime. Use the **Files** panel to upload a trusted project ZIP. Rename it to `lora-baseline-dynamics.zip` or update the path below.
2. Extract it in a separate cell and locate the directory that contains `scripts/train.py`.

```python
from pathlib import Path
from shutil import unpack_archive

project = Path("/content/project")
unpack_archive("/content/lora-baseline-dynamics.zip", project)
checkout, = [p.parents[1] for p in project.rglob("scripts/train.py")]
print(checkout)
```

3. Check the training dependencies in the [README](../README.md). Run the notebook in order with the default switches first.
4. Set `CHECKOUT = checkout` and `REFIT = True` in the last cell to run the indicated branch. Reuse the same output directory for paired arms so they share a supervised base. To preview the selected jobs without training, insert `args.append("--dry-run")` immediately before `if REFIT:`.
5. Copy the resulting `runs/notebook/` folder out of the runtime before disconnecting and deleting the runtime. Follow the [evaluation guide](evaluation.md) to inspect model outputs.

Fresh results remain separate from the archived tables. GPU model, hardware and library versions can affect numerical reproducibility.
