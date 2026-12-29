"""Numerical model for the bounded quadratic exponential mechanism.

This is a reconstructed implementation based on the recovered research report.
It is not the missing historical source file and does not itself provide
machine-checkable Arb interval certificates.
"""
from __future__ import annotations
import mpmath as mp

def _mp(x):
    return mp.mpf(str(x))

def z_cont(x, beta):
    x, beta = _mp(x), _mp(beta)
    s = mp.sqrt(beta)
    return mp.sqrt(mp.pi) / (2*s) * (
        mp.erf(s*(1-x)) + mp.erf(s*x)
    )

def _moment_t(x, beta, order):
    """Integral_{-x}^{1-x} t^order exp(-beta*t^2) dt."""
    x, beta = _mp(x), _mp(beta)
    a, c = -x, 1-x
    e_a = mp.exp(-beta*a*a)
    e_c = mp.exp(-beta*c*c)
    vals = {}
    vals[0] = mp.sqrt(mp.pi)/(2*mp.sqrt(beta)) * (
        mp.erf(mp.sqrt(beta)*c) - mp.erf(mp.sqrt(beta)*a)
    )
    if order == 0:
        return vals[0]
    vals[1] = (e_a-e_c)/(2*beta)
    for n in range(2, order+1):
        vals[n] = (
            -c**(n-1)*e_c + a**(n-1)*e_a
        )/(2*beta) + (n-1)/(2*beta)*vals[n-2]
    return vals[order]

def risk_cont(x, beta):
    return _moment_t(x, beta, 2) / z_cont(x, beta)

def variance_squared_error_cont(x, beta):
    r = risk_cont(x, beta)
    return _moment_t(x, beta, 4)/z_cont(x, beta) - r*r

def z_finite(x, beta, m):
    x, beta = _mp(x), _mp(beta)
    h = mp.mpf(1)/int(m)
    return mp.fsum(mp.exp(-beta*(i*h-x)**2) for i in range(int(m)+1))

def risk_finite(x, beta, m):
    x, beta = _mp(x), _mp(beta)
    h = mp.mpf(1)/int(m)
    weights = [mp.exp(-beta*(i*h-x)**2) for i in range(int(m)+1)]
    numerator = mp.fsum(w*(i*h-x)**2 for i, w in enumerate(weights))
    return numerator/mp.fsum(weights)

def epsilon_cont(beta, delta):
    beta, delta = _mp(beta), _mp(delta)
    return beta*(2*delta-delta**2) + mp.log(z_cont(0,beta)) - mp.log(z_cont(delta,beta))

def epsilon_finite(beta, delta, m):
    beta, delta = _mp(beta), _mp(delta)
    return beta*(2*delta-delta**2) + mp.log(z_finite(0,beta,m)) - mp.log(z_finite(delta,beta,m))

def calibrate_cont(epsilon, delta, bracket=(mp.mpf("1e-8"), mp.mpf("1000"))):
    epsilon, delta = _mp(epsilon), _mp(delta)
    lo, hi = map(_mp, bracket)
    f = lambda b: epsilon_cont(b,delta)-epsilon
    # Bisection is deliberately used instead of an unconstrained Newton solve.
    flo, fhi = f(lo), f(hi)
    if flo*fhi > 0:
        raise ValueError("Calibration root not bracketed; supply a wider bracket.")
    for _ in range(300):
        mid = (lo+hi)/2
        fm = f(mid)
        if fm == 0:
            return mid
        if flo*fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
        if abs(hi-lo) < mp.mpf("1e-45"):
            break
    return (lo+hi)/2

def calibrate_finite(epsilon, delta, m, bracket=(mp.mpf("1e-8"), mp.mpf("1000"))):
    epsilon, delta = _mp(epsilon), _mp(delta)
    lo, hi = map(_mp, bracket)
    f = lambda b: epsilon_finite(b,delta,m)-epsilon
    flo, fhi = f(lo), f(hi)
    if flo*fhi > 0:
        raise ValueError("Calibration root not bracketed; supply a wider bracket.")
    for _ in range(300):
        mid = (lo+hi)/2
        fm = f(mid)
        if fm == 0:
            return mid
        if flo*fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
        if abs(hi-lo) < mp.mpf("1e-45"):
            break
    return (lo+hi)/2

def calibration_slope_g(beta, delta):
    beta, delta = _mp(beta), _mp(delta)
    return (2*delta-delta**2) - risk_cont(0,beta) + risk_cont(delta,beta)

def e1_discretization(beta, delta):
    beta, delta = _mp(beta), _mp(delta)
    b0 = (1+mp.exp(-beta))/2
    bd = (mp.exp(-beta*delta**2)+mp.exp(-beta*(1-delta)**2))/2
    return b0/z_cont(0,beta) - bd/z_cont(delta,beta)

def c_disc_endpoint(beta):
    beta = _mp(beta)
    r0 = risk_cont(0,beta)
    return (mp.exp(-beta)-r0*(1+mp.exp(-beta)))/(2*z_cont(0,beta))

def first_order_coefficient(epsilon, delta):
    """Return (beta*, F(epsilon,delta)) for the calibrated continuum family."""
    beta = calibrate_cont(epsilon,delta)
    g = calibration_slope_g(beta,delta)
    if g == 0:
        raise ZeroDivisionError("G(beta, delta) is zero.")
    v0 = variance_squared_error_cont(0,beta)
    e1 = e1_discretization(beta,delta)
    f = c_disc_endpoint(beta) + e1*v0/g
    return beta, f
