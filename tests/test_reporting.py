"""A fitted number is not automatically a reportable measurement.

`curve_fit` always converges on something. On a flat well it returns a
KD with three significant figures derived entirely from noise. Surfacing
that alongside a "no binding detected" verdict presents an optimiser
artefact as data, so `reportable_kd` withholds it.
"""

import numpy as np
import pytest

from data.generate_synthetic import VARIANTS, serial_dilution, simulate
from utils.curves import CurveFit, fit_dose_response


@pytest.fixture(scope="module")
def plate():
    rng = np.random.default_rng(20260730)
    conc = serial_dilution()
    return conc, {
        name: simulate(kd, top, mode, conc, rng)
        for name, (kd, top, mode) in VARIANTS.items()
    }


@pytest.mark.parametrize("variant", ["VAR_E", "VAR_D"])
def test_kd_withheld_when_fit_describes_noise_or_extrapolation(plate, variant):
    conc, signals = plate
    fit = fit_dose_response(conc, signals[variant])
    assert fit.reportable_kd is None
    assert fit.format_kd() == "not reportable"
    # The raw value stays available for debugging.
    assert fit.ec50 > 0


@pytest.mark.parametrize("variant", ["VAR_A", "VAR_B", "VAR_F", "VAR_H"])
def test_kd_reported_for_clean_curves(plate, variant):
    conc, signals = plate
    fit = fit_dose_response(conc, signals[variant])
    assert fit.reportable_kd == pytest.approx(fit.ec50)
    assert "nM" in fit.format_kd()


def test_hook_effect_still_reports_kd_with_caveat(plate):
    """A hook distorts the fit but the midpoint is still measured from real
    signal, so the number is qualified rather than withheld — the flag
    carries the warning."""
    conc, signals = plate
    fit = fit_dose_response(conc, signals["VAR_C"])
    assert "hook_effect" in fit.flags
    assert fit.reportable_kd is not None
    assert not fit.is_reliable


def test_weak_qualifiers_do_not_withhold_kd():
    """few_points and high_variance reduce confidence without invalidating
    the measurement."""
    fit = CurveFit(0, 100, 25.0, 1.0, 0.99, 5, (1, 1000),
                   flags=["few_points", "high_variance"])
    assert fit.reportable_kd == 25.0


def test_summary_exposes_both_values():
    fit = CurveFit(0, 100, 25.0, 1.0, 0.99, 8, (1, 1000), flags=["no_response"])
    summary = fit.summary()
    assert summary["kd"] is None
    assert summary["kd_raw"] == 25.0
