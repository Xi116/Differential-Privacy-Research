"""Reproduce the principal numerical checkpoints from the recovered report."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import mpmath as mp
from .model import (
    calibrate_cont, calibrate_finite, epsilon_cont, epsilon_finite,
    risk_cont, risk_finite, first_order_coefficient
)

def dense_grid_risk_upper(beta, m, intervals=1_000_000):
    """Floating-point diagnostic + report's global Lipschitz covering bound.

    The grid scan uses NumPy float64, not Arb. The returned value is NOT a
    rigorous interval certificate. The Lipschitz constant 2 + beta/2 follows
    from the report's analytic bound |R'_m(x)| <= 2 + beta/2.
    """
    import numpy as np
    xs = np.linspace(0.0, 1.0, intervals+1, dtype=np.float64)
    anchors = np.linspace(0.0, 1.0, m+1, dtype=np.float64)
    weights = np.exp(-float(beta) * (anchors[None,:]-xs[:,None])**2)
    losses = (anchors[None,:]-xs[:,None])**2
    risks = np.sum(weights*losses, axis=1)/np.sum(weights, axis=1)
    node_max = float(np.max(risks))
    lipschitz = 2.0 + float(beta)/2.0
    cover = lipschitz/(2.0*intervals)
    return {
        "node_max_float64": node_max,
        "lipschitz_constant": lipschitz,
        "covering_increment": cover,
        "grid_plus_cover_upper_float64": node_max+cover,
        "intervals": intervals,
        "warning": "Diagnostic only: float64 is not outward-rounded Arb certification."
    }

def run(intervals=1_000_000):
    mp.mp.dps = 60
    eps, delta, m = mp.mpf(1), mp.mpf("0.05"), 22
    beta_c = calibrate_cont(eps,delta)
    beta_m = calibrate_finite(eps,delta,m)
    r_cont = risk_cont(0,beta_c)
    grid = dense_grid_risk_upper(beta_m,m,intervals)
    beta_095, f_095 = first_order_coefficient(1,mp.mpf("0.95"))
    beta_005, f_005 = first_order_coefficient(1,mp.mpf("0.05"))
    beta_lo, f_lo = first_order_coefficient(1,mp.mpf("0.83755"))
    beta_hi, f_hi = first_order_coefficient(1,mp.mpf("0.83760"))
    return {
      "reconstruction_status":"independent numerical reconstruction; not original source",
      "precision_mpmath_decimal_digits":mp.mp.dps,
      "main_parameters":{"epsilon":"1","delta":"0.05","m":22,"output_points":23},
      "beta_continuous":mp.nstr(beta_c,40),
      "beta_finite_m22":mp.nstr(beta_m,40),
      "continuous_endpoint_risk":mp.nstr(r_cont,30),
      "finite_grid_risk_scan":grid,
      "relative_improvement_using_grid_upper":float((r_cont-grid["grid_plus_cover_upper_float64"])/r_cont),
      "first_order_coefficients":{
        "epsilon_1_delta_0.05":{"beta":mp.nstr(beta_005,30),"F":mp.nstr(f_005,30)},
        "epsilon_1_delta_0.95":{"beta":mp.nstr(beta_095,30),"F":mp.nstr(f_095,30)},
        "epsilon_1_delta_0.83755":{"beta":mp.nstr(beta_lo,30),"F":mp.nstr(f_lo,30)},
        "epsilon_1_delta_0.83760":{"beta":mp.nstr(beta_hi,30),"F":mp.nstr(f_hi,30)}
      },
      "historical_report_targets":{
        "beta_continuous_interval":"(12.0758, 12.0759)",
        "beta_m22_interval":"(11.90137, 11.90138)",
        "finite_risk_upper":"< 0.038696414717",
        "continuous_risk_lower":"> 0.041403856792",
        "zero_delta_interval":"(0.83755, 0.83760)",
        "note":"Targets copied from recovered report; this script does not certify them."
      },
      "certification_warning":"No Arb interval certificate is produced by this script."
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--intervals", type=int, default=1_000_000)
    parser.add_argument("--output", default="outputs/reproduction_results.json")
    args = parser.parse_args()
    result = run(args.intervals)
    out = Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
