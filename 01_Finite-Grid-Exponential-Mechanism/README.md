# Finite Output Grids and Exact Differential Privacy Calibration

**Working title:** Finite Output Grids and Exact Differential Privacy Calibration  
**研究状态：** 理论研究阶段性整理；原始认证代码待恢复  
**Mechanism family:** finite-grid and continuous bounded exponential mechanisms  
**Privacy notion:** pure differential privacy (\(\varepsilon\)-DP)  
**Loss:** worst-case squared error

## 1. Research question

Consider a bounded scalar input/output domain \([0,1]\), with neighboring inputs satisfying \(|x-x'|\leq\Delta\). The study compares two mechanisms built from the same quadratic score:

1. a continuous bounded exponential mechanism whose output lies in \([0,1]\);
2. a discrete exponential mechanism whose output is restricted to a finite equally spaced grid.

The comparison recalibrates each mechanism separately so that both satisfy the same **exact pure-DP budget** \(\varepsilon\). The question is whether restricting the output support changes the worst-case mean squared error, and how the answer depends on \((\varepsilon,\Delta)\) and grid resolution.

## 2. Main conceptual point

Discretization is not treated merely as numerical approximation of a continuous output. It changes the normalization constant of the exponential mechanism. That change also affects the mechanism parameter required by exact privacy calibration. The reported first-order risk effect combines:

- the direct change in risk caused by replacing the continuous support with a finite grid; and
- the indirect change caused by recalibrating the mechanism parameter to retain the same exact privacy budget.

Consequently, the sign of the calibrated first-order effect can be positive or negative. The archived analysis does **not** support a universal claim that finite output is always better.

## 3. Reported results in the recovered technical report

The following are results stated in the recovered full report. They are archived as reported claims; the original certification source code is not yet present in this repository.

### 3.1 A parameter point with asymptotic improvement

At \((\varepsilon,\Delta)=(1,0.05)\), the report gives an Arb interval certificate for a negative first-order coefficient, with the reported interval lying below \(-0.06\). This implies that all sufficiently fine equally spaced grids strictly improve worst-case risk after exact recalibration. The report notes that an explicit threshold for how fine the grid must be was not obtained.

### 3.2 A finite 23-output-point example

For a grid with 23 output points, the report gives a continuous-domain risk upper bound below \(0.038696414717\), and a lower bound for the optimal continuous-family worst-case risk above \(0.041403856792\). The resulting relative worst-case MSE improvement is reported to be strictly greater than 6.539%.

This is a certified finite example in the report; it does not establish that 23 points are globally optimal among all grids.

### 3.3 A parameter point with asymptotic deterioration

At the interior parameter point \((\varepsilon,\Delta)=(1,0.95)\), the report gives a strictly positive first-order coefficient. Thus sufficiently fine grids worsen the worst-case risk after exact recalibration. This rules out the claim that discretization is universally beneficial.

### 3.4 A local parameter boundary

On the \(\varepsilon=1\) slice, the report isolates a zero of the first-order coefficient in

\[
\Delta_c\in(0.83755,0.83760),
\]

and reports a strictly positive derivative over the isolating interval, yielding a locally unique smooth boundary there. This is a local statement, not a global characterization of the entire parameter space.

## 4. What this project does and does not claim

### Supported by the recovered report

- An exact pure-DP calibration comparison between a continuous bounded family and finite equally spaced output grids.
- A first-order decomposition combining direct discretization and privacy-recalibration effects.
- A parameter setting where sufficiently fine grids improve worst-case risk.
- A different interior parameter setting where sufficiently fine grids worsen worst-case risk.
- A reported 23-point finite example with a certified improvement exceeding 6.539%.
- A locally isolated sign boundary on the \(\varepsilon=1\) slice.

### Not claimed

- A universally superior finite-output DP mechanism.
- Global optimality of the 23-point grid.
- A global description or uniqueness result for the boundary over the full parameter domain.
- Automatic extension to high-dimensional domains, other score functions, other loss functions, or other adjacency definitions.
- That the earlier absorbing-boundary / first-hitting-kernel intuition itself was shown to improve privacy or utility.
- Independent reproducibility of the Arb certificates from this repository at the current stage.

## 5. Research materials

- `theory/finite_grid_dp_complete_chinese.pdf` — recovered full technical report.
- `reports/finite_grid_research_progress_report.docx` — recovered progress-report document.
- `experiments/` — reserved for original numerical scripts and raw outputs once recovered.
- `reproducibility/STATUS.md` — current code and reproduction status.

## 6. Next reproducibility tasks

1. Recover the exact Arb scripts used for privacy-calibration root isolation, risk certification, and parameter-boundary verification.
2. Recover the 23-point grid construction and its exact calibration interval.
3. Recover the one-million-subinterval continuous-domain risk certification and the Lipschitz enclosure implementation.
4. Record Arb version, precision settings, compiler/runtime, and exact commands.
5. Re-run the scripts from a clean environment and compare their output intervals with the archived report.
6. Separate exploratory floating-point calculations from rigorous interval certificates.

## 7. Provenance

This repository section is an archive of the research materials recovered from the author's prior work. The numerical claims above are attributed to the included technical report. They should be treated as reported results until the original scripts and an independent clean reproduction are added.
