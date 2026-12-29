import mpmath as mp
from finite_grid_dp.model import (
    calibrate_cont, calibrate_finite, epsilon_cont, epsilon_finite,
    first_order_coefficient, risk_cont, risk_finite
)

def test_continuous_calibration_main_point():
    mp.mp.dps = 40
    b = calibrate_cont(1, mp.mpf("0.05"))
    assert mp.mpf("12.0758") < b < mp.mpf("12.0759")
    assert abs(epsilon_cont(b,mp.mpf("0.05"))-1) < mp.mpf("1e-35")

def test_finite_calibration_23_points():
    mp.mp.dps = 40
    b = calibrate_finite(1,mp.mpf("0.05"),22)
    assert mp.mpf("11.90137") < b < mp.mpf("11.90138")
    assert abs(epsilon_finite(b,mp.mpf("0.05"),22)-1) < mp.mpf("1e-35")

def test_sign_reversal_checkpoints():
    mp.mp.dps = 40
    _, f_good = first_order_coefficient(1,mp.mpf("0.05"))
    _, f_bad = first_order_coefficient(1,mp.mpf("0.95"))
    assert f_good < -mp.mpf("0.06")
    assert f_bad > 0

def test_finite_risk_is_finite():
    assert 0 < risk_finite(mp.mpf("0.3"),12,22) < 1
    assert 0 < risk_cont(mp.mpf("0.3"),12) < 1
