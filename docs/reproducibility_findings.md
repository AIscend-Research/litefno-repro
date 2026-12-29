# Reproducibility notes

This document records the status and findings of our attempt to reproduce
*"Lightweight Fourier Neural Operator for Time-Dependent Partial Differential
Equations"* (LiteFNO, NeurIPS ML4PS 2025).

## Important framing: this is a from-scratch reimplementation

This repository is **our own from-scratch implementation** built from the paper
description (initial commit by the team, scaffolding/stubs added with a coding
assistant). It is **not** a fork of, and does not run, the authors' released
code. Therefore we make **no claims** about the correctness or contents of the
authors' official implementation (`anonymous.4open.science/r/LFNO`); any
statements here concern only our own reimplementation. The abstract of the
original paper gives that address for its code and dataset. The link had expired
when checked on 29 December 2026.

## Current implementation status

Our paper compares three models, which it calls arms. Parameter counts are for
Gray-Scott. Arm A counts each complex weight once, and Arm C counts it as two
real numbers.

- **Arm A, LiteFNO** (`build_real_litefno` in
  [../scripts/build_seeds_notebook.py](../scripts/build_seeds_notebook.py)): an
  8-layer FNO from the `neuraloperator` library with `factorization="cp"`, rank
  0.02 (77 CP components per layer), width 64 and 16 modes. It has 179,666
  parameters. Of the original paper's three core components, it has two:
  1. spectral convolution (FFT): implemented,
  2. CP low-rank factorization of the spectral weights: implemented,
  3. transduction (spatial -> spatio-temporal fine-tuning): **not implemented**.

- **Arm B, CNN control** (class `LiteFNO` in
  [../src/litefno/models/litefno.py](../src/litefno/models/litefno.py)): a
  **low-rank CNN** (1x1/3x3 `Conv2d` + GELU bottlenecks) with no Fourier
  transform. It has 107,842 parameters. The class was added as a stub and kept
  its name.

- **Arm C, FNO-S** ([../src/litefno/models/fno_s.py](../src/litefno/models/fno_s.py)): a
  spectral FNO (uses `torch.fft.rfft2`, complex spectral weights, mode
  truncation) with dense weights. It has 9,470,786 parameters. It is not the
  original paper's FNO-S, which is low-rank and has 176,968.

Arms A and B were trained together on Gray-Scott over seeds 0, 1 and 2. The
per-seed results are in
[../results/seeds/seed_table.csv](../results/seeds/seed_table.csv), where
`generic_spectral_fno` is Arm A and `cnn_placeholder` is Arm B.

`build_real_litefno` falls back to Tucker or dense weights if the CP model
cannot be built. That did not happen in this run. The saved Arm A checkpoints
(`seeds/litefno_seed*.pt` inside `results (7).zip` at commit `c1cc0ae`) hold CP
`weights` and `factor_0` to `factor_3` in all 8 layers, and no Tucker `core`.

Every `*_litefno.jsonl` file in [../results/logs/](../results/logs/) is an Arm B
run. The logs come from separate single runs of Arms B and C with batch size 512
and fp16, so they are not part of the three-seed comparison. Arm A was trained
only on Gray-Scott.

## What a full reproduction still needs

- The **transduction** stage (LiteFNO's central novelty).
- Runs at 64x64 under the original protocol, so that the results can be compared
  with the **original paper's reported numbers** (Tables 6/7).
- Arm A runs on the original paper's other seven datasets.
- The original paper's own baselines: its low-rank FNO-S (176,968 parameters) and
  its dense FNO-ST (Full). We did not test the original claim that compact models
  beat dense ones.

## Protocol notes and deviations

Arms A and B share one protocol: 200 epochs, MSE loss, single-step training,
fp32 and batch size 64. The original paper uses a 500 + 100-epoch transduction
recipe with relative-L2 loss and super-resolution evaluation. Our preprocessing
also differs from the original setup (GS downsample factor 4 -> 32x32, single
step). Our numbers are therefore not directly comparable to Tables 6/7.

## Limits of the result

LiteFNO is **only partly reproduced**: the spectral CP-factorized model was built
and trained, and the transduction stage was not implemented.

The comparison with the CNN is inconclusive about LiteFNO's Fourier inductive
bias. On the 20 maze test trajectories, the CNN has the lower one-step VRMSE on
every seed (0.0105 ± 0.0001 against 0.0132 ± 0.0004), and the rollout order
changes with the seed. Arm A keeps 16 Fourier modes per axis (frequencies up to
8), about half of what a 32x32 grid has. The coarse grid and this setting may
hide any benefit of the spectral layers. The CNN has 40% fewer parameters than
Arm A.

Both arms were trained on two of the six Gray-Scott regimes and tested on one of
them, maze. The paper also tests them on all six regimes, where their one-step
errors are level overall. The CNN's error is lower on gliders, maze and spots,
LiteFNO's is lower on spirals, and on bubbles and worms the order changes with
the seed.
