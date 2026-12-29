# Differential Privacy Research

A research archive of differential privacy theory, implementations, experiments, and reproducibility records.

## Research projects

### 1. Finite-output grids and exact DP calibration

A theoretical study comparing a finite equally spaced output grid with a continuous bounded exponential-mechanism family under the **same exact pure-DP budget**. The central question is whether discretizing the output support changes worst-case squared error after each mechanism is recalibrated to the same privacy level.

- Main report: [`01_Finite-Grid-Exponential-Mechanism/theory/finite_grid_dp_complete_chinese.pdf`](01_Finite-Grid-Exponential-Mechanism/theory/finite_grid_dp_complete_chinese.pdf)
- Project overview and evidence boundaries: [`01_Finite-Grid-Exponential-Mechanism/README.md`](01_Finite-Grid-Exponential-Mechanism/README.md)
- Reproducibility status: [`01_Finite-Grid-Exponential-Mechanism/reproducibility/STATUS.md`](01_Finite-Grid-Exponential-Mechanism/reproducibility/STATUS.md)

**Important:** the report and progress document are recovered and included. The original Arb certification scripts and all numerical experiment source files have not yet been recovered, so this repository does not currently claim that the reported certificates can be independently rerun from source code.

### 2. DP-SGD input-transformation experiment

A Fashion-MNIST subset experiment comparing standard training and DP-SGD under original, random-rotation, and horizontal-flip inputs. See [`02_DP-SGD/input_transform/README.md`](02_DP-SGD/input_transform/README.md).

### 3. Earlier B/C mechanism research notes

Recovered research notes are archived under [`03_Research-Notes/`](03_Research-Notes/). These notes should not be interpreted as a complete executable implementation unless explicitly stated.

### 4. Differentially private synthetic data

This is the current learning and literature-review direction. The folder contains only a scope/status note; no completed synthetic-data experiment is claimed yet. See [`04_DP-Synthetic-Data/README.md`](04_DP-Synthetic-Data/README.md).

## Repository principles

- Distinguish proved or interval-certified statements from numerical observations, hypotheses, and unfinished work.
- Do not claim a privacy guarantee unless the adjacency relation, sampling model, mechanism, and accountant assumptions match.
- Preserve negative results and limitations.
- Add code, environment files, raw outputs, and exact reproduction commands when an experiment is made reproducible.

## Suggested citation

If referring to this repository, cite the specific project and commit rather than treating the entire archive as a peer-reviewed publication.
