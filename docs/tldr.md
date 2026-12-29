# TL;DR

## The paper in simple terms

- The paper proposes a lightweight Fourier Neural Operator for predicting how physical systems change over time.
- It uses Fourier-domain operations, low-rank factorization, and a transduction stage to reduce computational cost while preserving useful predictive accuracy.

## This project in simple terms

We rebuilt LiteFNO from the paper's description and compared it with a smaller CNN. LiteFNO is **only partly reproduced**.

- Our LiteFNO has the Fourier-domain operations and the low-rank factorization. It does not have the transduction stage.
- The class named `LiteFNO` is the CNN. The spectral LiteFNO is built in [`scripts/build_seeds_notebook.py`](../scripts/build_seeds_notebook.py).
- On Gray-Scott at 32x32, the CNN had the lower one-step error on all three seeds. On longer rollouts the order changed with the seed.
- This does not settle whether Fourier structure gives an advantage, because the coarse grid may leave it no room to help.

See [the reproducibility notes](reproducibility_findings.md) for the details and the limits.

## What remains

- Implement the paper's transduction stage.
- Train LiteFNO and the CNN at the paper's 64x64 resolution and on more datasets.
- Re-run affected preprocessing experiments after the fixes documented in [notes_deviations.md](notes_deviations.md).
