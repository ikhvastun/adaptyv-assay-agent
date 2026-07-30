"""End-to-end: synthetic plate -> fit -> expected QC verdict per variant.

The unit tests in test_curves.py check each QC rule in isolation against a
curve built to trigger it. This file checks the rules together on a full
plate, which is where the interesting failures live: two separate bugs
(fitted-parameter yardsticks, and noise estimated from too few points)
produced correct-looking unit tests while mislabelling three of eight
variants on a realistic plate.
"""

import numpy as np
import pytest

from data.generate_synthetic import VARIANTS, serial_dilution, simulate
from utils.curves import estimate_noise, fit_dose_response

# variant -> flag that must be present ("" means the curve must be clean)
EXPECTED_FLAG = {
    "VAR_A": "",
    "VAR_B": "",
    "VAR_C": "hook_effect",
    "VAR_D": "unsaturated",
    "VAR_E": "no_response",
    "VAR_F": "",
    "VAR_G": "",
    "VAR_H": "",
}


@pytest.fixture(scope="module")
def plate():
    """Same seed as the generator, so tests mirror the shipped demo data."""
    rng = np.random.default_rng(20260730)
    conc = serial_dilution()
    return conc, {
        name: simulate(kd, top, mode, conc, rng)
        for name, (kd, top, mode) in VARIANTS.items()
    }


@pytest.mark.parametrize("variant", list(EXPECTED_FLAG))
def test_variant_gets_expected_verdict(plate, variant):
    conc, signals = plate
    fit = fit_dose_response(conc, signals[variant])
    expected = EXPECTED_FLAG[variant]

    if expected:
        assert expected in fit.flags, (
            f"{variant}: expected {expected!r}, got {fit.flags or ['none']}"
        )
    else:
        assert fit.flags == [], (
            f"{variant}: expected a clean curve, got {fit.flags} "
            f"({'; '.join(fit.reasons.values())})"
        )


@pytest.mark.parametrize(
    "variant,true_kd",
    [("VAR_A", 5.0), ("VAR_B", 100.0), ("VAR_F", 40.0), ("VAR_H", 1.0)],
)
def test_clean_variants_recover_true_kd(plate, variant, true_kd):
    """Reliable curves must recover the KD they were generated from."""
    conc, signals = plate
    fit = fit_dose_response(conc, signals[variant])
    assert fit.is_reliable
    assert fit.ec50 == pytest.approx(true_kd, rel=0.25)


def test_flagged_variants_are_not_marked_reliable(plate):
    conc, signals = plate
    for variant, expected in EXPECTED_FLAG.items():
        if expected:
            fit = fit_dose_response(conc, signals[variant])
            assert not fit.is_reliable, f"{variant} should not be reliable"


# --- regression tests for bugs found during end-to-end validation ---


@pytest.mark.parametrize("sigma", [0.5, 1.0, 5.0])
def test_noise_estimate_recovers_known_sigma(sigma):
    """Regression: noise was estimated from the first 3 points only. On a
    baseline that happened to cluster tightly it returned 0.37 for sigma=1.0
    data, collapsing the no_response threshold and letting a flat curve
    through as a hook effect."""
    rng = np.random.default_rng(7)
    signal = 50.0 + rng.normal(0, sigma, 200)
    assert estimate_noise(signal) == pytest.approx(sigma, rel=0.25)


def test_flat_curve_flagged_regardless_of_baseline_luck():
    """The same failure with an explicitly unlucky baseline: the first three
    points are far tighter than the true spread."""
    rng = np.random.default_rng(11)
    conc = serial_dilution()
    signal = 4.0 + rng.normal(0, 1.0, len(conc))
    signal[:3] = [3.98, 4.02, 4.00]  # pathologically tight
    fit = fit_dose_response(conc, signal)
    assert "no_response" in fit.flags


def test_qc_does_not_depend_on_fitted_plateau_for_bad_fits():
    """Regression: QC compared observed signal against fit.top/fit.bottom.
    On a badly-fit curve those are meaningless, which produced spurious
    hook_effect flags on unsaturated and flat curves."""
    conc = serial_dilution()
    # KD far above the tested range: the fit will be poor by construction.
    from utils.curves import four_pl

    signal = four_pl(conc, 4.0, 104.0, 8000.0, 1.0)
    fit = fit_dose_response(conc, signal)
    assert "unsaturated" in fit.flags
    assert "hook_effect" not in fit.flags, "monotonic curve must not read as a hook"
