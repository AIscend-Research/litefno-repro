# litefno-repro

Code and three-seed results for the paper [[Re] Reimplementing LiteFNO with a CNN Control: An Inconclusive Test of Fourier Inductive Bias at Low Resolution](https://doi.org/10.5281/zenodo.23195718), in review at ReScience C ([issue 111](https://github.com/ReScience/submissions/issues/111)). We rebuilt the Lightweight Fourier Neural Operator (LiteFNO, Ahn et al., 2025) from its description, without its transduction stage, and compared it with a smaller CNN that has no Fourier transform.

> **Status: LiteFNO is only partly reproduced.** The spectral model with CP-factorized weights was built and trained. The transduction stage was not implemented. We trained at 32x32 and the original paper uses 64x64, so our numbers cannot be compared with the original ones. The test of LiteFNO's Fourier inductive bias is inconclusive.

See [docs/reproducibility_findings.md](docs/reproducibility_findings.md) for what was built, what was not, and what a full reproduction still needs.

## What was built

| Arm in the paper | Model | Parameters | Code |
| --- | --- | --- | --- |
| A, LiteFNO | 8-layer `neuraloperator` FNO with `factorization="cp"`, rank 0.02, width 64, 16 modes | 179,666 | `build_real_litefno` in [scripts/build_seeds_notebook.py](scripts/build_seeds_notebook.py) |
| B, CNN control | 8 low-rank `Conv2d` blocks, no Fourier transform | 107,842 | class `LiteFNO` in [src/litefno/models/litefno.py](src/litefno/models/litefno.py) |
| C, dense FNO-S | 8 spectral layers, width 64, 12 modes | 9,470,786 | class `FNOS` in [src/litefno/models/fno_s.py](src/litefno/models/fno_s.py) |

**The class named `LiteFNO` is the CNN control.** It was added as a stub and kept its name. The `litefno_*.yaml` configs select it, so every `*_litefno.jsonl` log is a CNN run.

## Result

Arms A and B were trained together on Gray-Scott over seeds 0, 1 and 2, with the same data and settings. The CNN has the lower one-step VRMSE on every seed (0.0105 ± 0.0001 against 0.0132 ± 0.0004). Its rollout error is lower on average, but the order changes with the seed. The per-seed numbers are in [results/seeds/seed_table.csv](results/seeds/seed_table.csv), where `generic_spectral_fno` is Arm A and `cnn_placeholder` is Arm B.

## Limits

- The transduction stage, which extends LiteFNO from space to space and time, is missing.
- A 32x32 grid leaves 16 Fourier modes per axis, which may hide any benefit of the spectral layers. This is why the test is inconclusive.
- The CNN has 40% fewer parameters than Arm A, so the two are not parameter-matched.
- Arm A was trained only on Gray-Scott, on two of its six regimes.
- The files in `results/extensions/` that compare the CNN with LiteFNO come from an earlier pair of single runs that was not matched. The paper keeps its error numbers only as a historical note.
- Known preprocessing discrepancies and their fixes are in [docs/notes_deviations.md](docs/notes_deviations.md).

## Repository layout

```
src/litefno/   Python package (models, training, metrics, data, preprocessing)
configs/       YAML configs: datasets/ and experiments/
scripts/       CLI helpers and Kaggle notebook builders (build_*_notebook.py)
notebooks/     Generated or experimental Kaggle notebooks
results/       Numeric outputs and experiment logs (interpret with the status caveat above)
figures/       Experiment figures (interpret with the status caveat above)
data/          Gray-Scott data (raw/ and processed/; not in git, see archive note below)
tests/         pytest suite
docs/          Setup, reproduction guide, and reproducibility notes
```

`metadata.yaml` and `bibliography.bib` are the paper's submission metadata and references.

## Install

```bash
conda create -n fno python=3.10
conda activate fno
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e .          # add [dev] for the test dependencies
```

Dataset downloads use the official Polymathic `the_well` package, which provides the `the-well-download` CLI:

```bash
pip install the_well
the-well-download --help   # verify it is on your PATH
```

The downloader pulls from HuggingFace; if a dataset is gated, authenticate with HuggingFace before downloading.

## Data archive

A project archive is available on Zenodo: [10.5281/zenodo.20718092](https://doi.org/10.5281/zenodo.20718092).

It has the preprocessed 32x32 Gray-Scott data and the three-seed checkpoints. `litefno_seed*.pt` is Arm A, without the transduction stage, and `cnn_seed*.pt` is Arm B.

If you use the archived preprocessed data, the existing bundle layout can be copied as follows:

```bash
unzip litefno-repro-data.zip
cp -R litefno-repro-data/data/processed/* data/processed/
```

This avoids re-downloading the raw dataset from The Well.

## Slow path: build the data yourself

The project expects The Well datasets as HDF5 with shape `(n_traj, n_steps, H, W, fields)`.

```bash
litefno download   --config configs/datasets/gray_scott_reaction_diffusion.yaml
litefno preprocess --config configs/datasets/gray_scott_reaction_diffusion.yaml
```

## Train and evaluate

```bash
litefno train --config configs/experiments/litefno_gray_scott_reaction_diffusion.yaml
```

This configuration trains the CNN control (Arm B) with batch size 512 and mixed precision. The three-seed comparison used batch size 64 and fp32. To repeat it, run [notebooks/headline_3seed.ipynb](notebooks/headline_3seed.ipynb), which trains Arms A and B on a Kaggle GPU.

Override any config value on the CLI:

```bash
litefno train --config configs/experiments/litefno_gray_scott_reaction_diffusion.yaml \
  --set training.epochs=10 --set training.device=cuda
```

Metrics are appended to the JSONL path in the config under `logging.metrics_path`.

Evaluate a checkpoint on a split (`train`, `valid`, or `test`; default `test`). Evaluation reports describe the checkpoint provided; they do not establish that it implements LiteFNO.

```bash
litefno test \
  --config configs/experiments/litefno_gray_scott_reaction_diffusion.yaml \
  --checkpoint outputs/checkpoints/gray_scott_reaction_diffusion/litefno/best.pt
```

### Checkpoints

When `training.checkpoint_every > 0` or `training.checkpoint_best_metric` is set, checkpoints go to `training.checkpoint_dir` (default `outputs/checkpoints/<dataset>/<model>/`):

- `last.pt`: overwritten every `checkpoint_every` epochs
- `best.pt`: overwritten whenever `checkpoint_best_metric` (e.g. `valid_vrmse`) improves

Resume with `training.resume_from`, either in the config or via `--set training.resume_from=<path>`.

## Run experiments

```bash
scripts/run_all.sh                       # both models, all 8 datasets
scripts/run_all.sh --model litefno       # the CNN control (Arm B)
scripts/run_all.sh --dataset gray_scott_reaction_diffusion
```

## Tests

```bash
python -m pytest
```

GitHub Actions runs the same command on pushes and pull requests via [`.github/workflows/tests.yml`](.github/workflows/tests.yml).

## Documentation

- [Project overview](docs/overview.md) and [TL;DR](docs/tldr.md)
- [Setup](docs/setup.md)
- [Data and preprocessing](docs/data.md)
- [Training and evaluation](docs/training.md)
- [Reproduction guide](docs/reproduction.md)
- [Experiments](docs/experiments.md)
- [Configuration reference](docs/configs.md)
- [Metrics](docs/metrics.md)
- [Reproducibility findings](docs/reproducibility_findings.md)
- [Deviations from the original paper](docs/notes_deviations.md)
- [Extensions roadmap](docs/extensions.md)
