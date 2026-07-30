"""Tests for 4PL fitting and QC.

Ground truth is synthesised, so every assertion has a known correct answer:
we build a curve with a chosen EC50 and check the fit recovers it, then
plant each failure mode and check the corresponding flag fires.
"""

import numpy as np
import pytest

from utils.curves import CurveFit, fit_dose_response, four_pl


def make_curve(ec50=10.0, bottom=0.0, top=100.0, hill=1.0, n=8,
               lo=1e-2, hi=1e3, noise=0.0, seed=0):
    """Synthesise a clean dose-response curve bracketing `ec50`."""
    conc = np.logspace(np.log10(lo), np.log10(hi), n)
    signal = four_pl(conc, bottom, top, ec50, hill)
    if noise:
        signal = signal + np.random.default_rng(seed).normal(0, noise, size=n)
    return conc, signal


def test_recovers_known_ec50():
    conc, signal = make_curve(ec50=10.0)
    fit = fit_dose_response(conc, signal)
    assert fit.ec50 == pytest.approx(10.0, rel=0.02)
    assert fit.top == pytest.approx(100.0, rel=0.02)
    assert fit.bottom == pytest.approx(0.0, abs=1.0)
    assert fit.r_squared > 0.999


def test_recovers_ec50_with_noise():
    conc, signal = make_curve(ec50=25.0, noise=1.5, seed=42)
    fit = fit_dose_response(conc, signal)
    assert fit.ec50 == pytest.approx(25.0, rel=0.20)


def test_clean_curve_has_no_flags():
    conc, signal = make_curve(ec50=10.0, noise=0.5, seed=1)
    fit = fit_dose_response(conc, signal)
    assert fit.flags == [], f"unexpected flags: {fit.reasons}"
    assert fit.is_reliable


def test_hook_effect_is_flagged():
    conc, signal = make_curve(ec50=10.0)
    signal = signal.copy()
    signal[-2:] -= [25.0, 45.0]  # signal falls instead of plateauing
    fit = fit_dose_response(conc, signal)
    assert "hook_effect" in fit.flags
    assert "hook effect" in fit.reasons["hook_effect"].lower()


def test_unsaturated_curve_is_flagged():
    # EC50 far above the top tested concentration: plateau never reached.
    conc, signal = make_curve(ec50=5000.0, lo=1e-1, hi=1e3)
    fit = fit_dose_response(conc, signal)
    assert "unsaturated" in fit.flags or "ec50_out_of_range" in fit.flags


def test_flat_curve_flagged_as_no_response():
    conc = np.logspace(-2, 3, 8)
    signal = np.full_like(conc, 5.0) + np.random.default_rng(3).normal(0, 0.4, 8)
    fit = fit_dose_response(conc, signal)
    assert "no_response" in fit.flags


def test_high_replicate_cv_is_flagged():
    conc, signal = make_curve(ec50=10.0)
    cv = np.full(len(conc), 0.05)
    cv[3] = 0.35  # one bad concentration
    fit = fit_dose_response(conc, signal, replicate_cv=cv)
    assert "high_variance" in fit.flags
    assert "35%" in fit.reasons["high_variance"]


def test_few_points_is_flagged():
    conc, signal = make_curve(ec50=10.0, n=5)
    fit = fit_dose_response(conc, signal)
    assert "few_points" in fit.flags


def test_too_few_points_raises():
    conc, signal = make_curve(ec50=10.0, n=3)
    with pytest.raises(ValueError, match="need >=4"):
        fit_dose_response(conc, signal)


def test_non_positive_concentrations_dropped():
    conc, signal = make_curve(ec50=10.0, n=8)
    conc = np.concatenate([[0.0], conc])  # a zero-concentration blank
    signal = np.concatenate([[0.0], signal])
    fit = fit_dose_response(conc, signal)
    assert fit.n_points == 8  # blank excluded, rest kept


def test_every_flag_has_a_reason():
    """Any flag the QC layer raises must carry an explanation the agent
    can relay verbatim — an unexplained flag is not actionable."""
    conc, signal = make_curve(ec50=10.0, n=5)
    signal = signal.copy()
    signal[-2:] -= [25.0, 45.0]
    fit = fit_dose_response(conc, signal, replicate_cv=np.full(5, 0.5))
    assert fit.flags
    for name in fit.flags:
        assert name in fit.reasons
        assert len(fit.reasons[name]) > 30


def test_summary_shape():
    conc, signal = make_curve(ec50=10.0)
    summary = fit_dose_response(conc, signal).summary()
    assert set(summary) == {
        "kd", "kd_raw", "hill", "top", "bottom", "r_squared",
        "n_points", "reliable", "flags",
    }
    assert isinstance(summary["flags"], list)


def test_curve_fit_dataclass_reliable_property():
    assert CurveFit(0, 1, 1, 1, 1.0, 8, (1, 10)).is_reliable
    assert not CurveFit(0, 1, 1, 1, 1.0, 8, (1, 10), flags=["poor_fit"]).is_reliable
