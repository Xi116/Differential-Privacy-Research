# Small DP-SGD input-transform feasibility experiment

## Question and hypotheses

The test asks whether a fresh random, plausibly label-preserving transform applied to each sampled image *before* per-example gradient computation changes DP-SGD optimization and utility. The mechanism remains per-example L2 clipping plus Gaussian noise.

- H1: rotation changes per-example gradient directions and norm/clipping statistics.
- H2: this may improve DP utility if augmentation/regularization benefits outweigh transform difficulty, but it can also hurt.
- H3: membership-inference results are only an empirical diagnostic and do not strengthen or replace the DP guarantee.

## Reproducible setup

- Data: seeded Fashion-MNIST subset, 2,000 train / 1,000 test.
- Model: two-convolution small CNN; all groups use the identical initialization.
- Training: 80 steps, batch 64, sampling rate q=0.032, SGD learning rate 0.12.
- DP: add/remove-one-record adjacency, per-example clipping, C=8 main run, Gaussian noise multiplier 1.1, delta=1e-5.
- Accounting: Opacus RDP accountant, Poisson-subsampling model; reported epsilon = 2.0192.
- Transform groups: no transform; independent uniform rotation in [-30°, +30°]; independent horizontal flip with probability 0.5.
- Evaluation: untransformed held-out test set; loss-threshold membership inference uses negative loss as membership score and reports ROC AUC.

## Main result (seed 20261106, C=8)

| Group | Test acc. | Test loss | Train acc. | Grad norm mean / median / p90 | Clip fraction | MIA AUC |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary SGD | 0.746 | 0.709 | 0.744 | n/a | n/a | 0.489 |
| DP-SGD original | 0.640 | 1.578 | 0.629 | 18.57 / 10.28 / 52.59 | 0.574 | 0.498 |
| DP-SGD rotation | 0.593 | 1.366 | 0.585 | 19.18 / 11.14 / 51.08 | 0.607 | 0.489 |
| DP-SGD horizontal flip | 0.642 | 1.205 | 0.636 | 19.04 / 11.34 / 50.59 | 0.606 | 0.502 |

Accuracy over steps 20/40/60/80 was: original DP 0.570/0.592/0.636/0.640; rotation DP 0.471/0.578/0.625/0.593; flip DP 0.448/0.604/0.623/0.642. Thus rotation showed late instability and finished 4.7 percentage points below DP on original inputs. Flip essentially tied original accuracy but achieved lower test loss in this one run.

At the common initialization, paired original-versus-rotated per-example gradients had mean cosine similarity 0.851 (SD 0.083). Mean gradient norm moved from 3.874 to 3.718. This confirms that rotation changes gradient direction without making it unrelated; it does not by itself establish a useful privacy effect.

## Sensitivity check (C=1)

With all other privacy and training parameters fixed, clipping saturated: original DP 99.94%, rotation 100%, flip 100%. Final test accuracies were 0.651, 0.577 and 0.531, respectively. This run is retained as evidence that C=1 makes clip-rate comparisons uninformative here; epsilon remains 2.0192 because changing C also scales the Gaussian noise and does not change the accountant inputs.

## Cautious conclusion

This small run establishes **technical feasibility**: stochastic transforms can be inserted before per-example DP gradient computation, and their effects on directions, norms, clipping and convergence can be measured under an otherwise matched mechanism. It does **not** support the stronger substantive claim that random rotation improves DP-SGD. In the main run, rotation increased clipping (57.4% to 60.7%) and reduced final accuracy (64.0% to 59.3%). Horizontal flip was approximately neutral in accuracy, suggesting that label/geometry compatibility matters more than transform randomness alone.

The formal privacy parameters are identical across the three DP groups only under the same stated accountant model. The random transform is internal randomized preprocessing of a sampled record and does not change the add/remove adjacency relation. It neither lowers the stated epsilon nor licenses treating a near-0.5 membership AUC as proof of stronger privacy.

## Limits and next decision

This is one seed, a small subset, a short schedule and an untuned model. Fashion-MNIST transformations are plausible, not guaranteed, label-preserving; arbitrary rotations would be especially unsafe. The training sampler is random fixed-size without replacement per step, while the compact accountant calculation uses the standard Poisson-subsampling RDP model, so epsilon should be read as an explicit reference approximation rather than an exact proof for this loader.

A worthwhile next experiment would pre-register 5 seeds, use a sampler/accountant pair with exactly matched Poisson semantics, evaluate a small angle sweep (±5°, ±15°, ±30°), and add an independently trained label-invariance audit. On the present evidence, there is no reason yet to invest in a large attack suite or claim a new privacy mechanism.
