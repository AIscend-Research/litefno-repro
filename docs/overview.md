# Project Overview

This repository is a from-scratch reimplementation of the Lightweight Fourier Neural Operator (LiteFNO) for time-dependent partial differential equations, with a compact CNN control that the original paper does not have. **LiteFNO is only partly reproduced.** The spectral model with CP-factorized weights was built and trained at 32x32, and the transduction stage was not implemented. The class named `LiteFNO` is the CNN control. The spectral model is built in `scripts/build_seeds_notebook.py`.

## Goals

- Rebuild LiteFNO from the original paper's description and compare it with a compact CNN under one protocol.
- Document experimental details, preprocessing, hyperparameters, model sizes, and metrics.
- Extend the work toward low-resource settings (smaller ranks, quantization, robustness, explainability).

## Repository layout

- `configs/`: dataset and experiment configurations.
- `src/litefno/`: CLI, data pipeline, preprocessing, models, training, and metrics.
- `docs/`: setup, data, training, metrics, deviations, and reproducibility status.
- `scripts/`: wrappers around the CLI and notebook builders.
- `tests/`: unit tests for preprocessing and metrics.

## Phases (roadmap)

1. **Setup:** environment and dependencies.
2. **Data preparation:** download and preprocess The Well datasets.
3. **Implementation and reproduction:** the spectral LiteFNO and the CNN control are compared over three seeds. The transduction stage and 64x64 runs are not done.
4. **Extensions:** low-rank sweeps, quantization, robustness, and explainability.
5. **Writing:** our paper is in review at ReScience C ([issue 111](https://github.com/ReScience/submissions/issues/111)).

See [reproducibility_findings.md](reproducibility_findings.md) for what was built, what was not, and the limits of the result.
