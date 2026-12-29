# DP-SGD input-transform feasibility experiment

This experiment tests whether stochastic, label-preserving input transforms can improve the **utility or optimization behaviour** of DP-SGD. It does not claim that transforms strengthen the formal DP guarantee.

## Hypotheses

- H1: under identical sampling rate, steps, clipping norm and noise multiplier, random rotations may alter per-example gradient norms/directions and therefore the clipping rate.
- H2: if this acts as useful augmentation/regularization, DP test utility may improve; it may also worsen because the transform consumes model capacity or is not perfectly label-preserving.
- H3: a lower loss-threshold membership-inference AUC is only empirical attack evidence, never a tighter DP guarantee.

## Fixed design

Fashion-MNIST, a small CNN, 2,000 training and 1,000 test examples by seeded subsampling. All groups start from the exact same parameters. DP groups use the same random fixed-size batch size, number of steps, per-example L2 bound C, Gaussian noise multiplier, add/remove adjacency and RDP accountant. The transform is applied before per-example gradient computation. The test set is never transformed.

Groups: ordinary SGD; DP-SGD on original inputs; DP-SGD with independent uniform rotation in ±30 degrees; DP-SGD with 50% horizontal flip as a control.

## Reproduce

```powershell
python -m pip install torch torchvision opacus numpy
python dp_transform_experiment.py
```

The default `C=8` reproduces the main run in `outputs/dp_transform_run_c8`. The retained `C=1` sensitivity run is in `outputs/dp_transform_run`; it exposed nearly 100% clipping. For stronger evidence, repeat with several seeds and a larger/full training set.

## Important limitations

- Fashion-MNIST rotations and horizontal flips are plausible but not mathematically guaranteed to preserve every label (for example asymmetric footwear or bags). The chosen ±30-degree range avoids the much stronger label ambiguity of arbitrary rotations. A transform is randomized preprocessing of each record; it does not change the neighboring-dataset definition.
- The accountant uses the standard Poisson-subsampling RDP model, while the compact training loop draws a uniformly random fixed-size batch at every step. The reported epsilon is therefore an explicit modelling approximation/conservative reference, not a theorem for that exact sampler implementation.
- One small subset and one seed are a feasibility check, not a publishable comparison. Hyperparameters were not tuned per group.
- The loss-threshold membership attack uses training loss versus held-out loss and reports ROC AUC. It is intentionally simple and can have low power; it neither proves nor quantifies DP.
- Gradient-direction diagnostics are measured at the common initialization on paired original/rotated examples. Norm/clipping statistics are collected along each DP training trajectory and thus mix transform and parameter-path effects.
