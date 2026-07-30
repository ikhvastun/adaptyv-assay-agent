"""Dose-response curve fitting and QC for binding assays.

Model: 4-parameter logistic (4PL), the standard for binding/dose-response.

    y = bottom + (top - bottom) / (1 + (EC50 / x) ** hill)

    x -> 0    =>  y -> bottom     (baseline signal)
    x = EC50  =>  y at midpoint
    x -> inf  =>  y -> top        (saturation plateau)

For a simple 1:1 interaction EC50 approximates KD. The QC layer exists
because a fitted number is not the same as a trustworthy one: a curve can
fit beautifully and still be unreportable if the plateau was never reached
or the signal hooks at high concentration.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

# QC thresholds. Deliberately module-level so they are easy to tune and to
# cite in the UI ("flagged because R^2 < 0.95").
MIN_R_SQUARED = 0.95
MIN_POINTS_FOR_FIT = 4
RECOMMENDED_POINTS = 6
HOOK_DROP_FRACTION = 0.15
NOISE_MULTIPLE_FOR_RESPONSE = 3.0
MAX_REPLICATE_CV = 0.20

# Top concentration must exceed KD by this factor for the plateau to be
# considered observed. At 5x KD a 1:1 interaction sits at ~83% occupancy;
# below that the top asymptote is extrapolation, not measurement.
SATURATION_KD_MULTIPLE = 5.0


def four_pl(x, bottom, top, ec50, hill):
    """4-parameter logistic. `x` must be strictly positive."""
    return bottom + (top - bottom) / (1.0 + (ec50 / x) ** hill)


def estimate_noise(signal) -> float:
    """Estimate measurement noise from successive differences.

    Taking the standard deviation of the first few points is the obvious
    approach and a bad one: with 3-4 samples the estimate swings wildly,
    and an unluckily tight baseline makes every downstream threshold far
    too strict.

    Consecutive points on a smooth curve differ mostly by noise, so
    std(diff)/sqrt(2) estimates sigma using every point while staying
    insensitive to the underlying trend. Uses the median absolute
    difference (scaled) rather than the standard deviation so that the
    few genuinely large steps in the steep part of a curve don't inflate
    the estimate.
    """
    signal = np.asarray(signal, dtype=float)
    if len(signal) < 3:
        return float(np.std(signal))
    diffs = np.abs(np.diff(signal))
    # 1.4826 converts MAD to a sigma estimate for normal data;
    # sqrt(2) undoes the variance doubling from differencing.
    return float(1.4826 * np.median(diffs) / np.sqrt(2.0))


@dataclass
class CurveFit:
    bottom: float
    top: float
    ec50: float  # approximates KD under 1:1 binding assumptions
    hill: float
    r_squared: float
    n_points: int
    conc_range: tuple[float, float]
    flags: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)

    # Flags that invalidate the KD itself rather than merely qualifying it.
    # `few_points` or `high_variance` weaken confidence but the number still
    # means something; these three mean the fit is describing noise or an
    # unobserved plateau, so the value is an artefact of the optimiser.
    KD_INVALIDATING_FLAGS = frozenset(
        {"no_response", "unsaturated", "ec50_out_of_range"}
    )

    @property
    def is_reliable(self) -> bool:
        return not self.flags

    @property
    def reportable_kd(self) -> float | None:
        """KD if it can be defended as a measurement, else None.

        `ec50` always holds whatever the optimiser converged on, which is
        useful for debugging. This property is what should reach a user:
        printing "KD = 0.0705 nM" next to a `no_response` verdict presents
        a curve-fit artefact as though it were data.
        """
        if self.KD_INVALIDATING_FLAGS & set(self.flags):
            return None
        return self.ec50

    def format_kd(self, units: str = "nM") -> str:
        kd = self.reportable_kd
        return f"{kd:.3g} {units}" if kd is not None else "not reportable"

    def summary(self) -> dict:
        return {
            "kd": self.reportable_kd,
            "kd_raw": self.ec50,
            "hill": self.hill,
            "top": self.top,
            "bottom": self.bottom,
            "r_squared": self.r_squared,
            "n_points": self.n_points,
            "reliable": self.is_reliable,
            "flags": list(self.flags),
        }


def fit_dose_response(conc, signal, replicate_cv=None) -> CurveFit:
    """Fit a 4PL curve and attach QC flags.

    Args:
        conc: concentrations, strictly positive (log-scale x-axis).
        signal: measured response, same length as `conc`.
        replicate_cv: optional per-concentration coefficient of variation.

    Raises:
        ValueError: fewer than MIN_POINTS_FOR_FIT usable points.
        RuntimeError: propagated from scipy when the fit does not converge.
    """
    conc = np.asarray(conc, dtype=float)
    signal = np.asarray(signal, dtype=float)

    usable = (conc > 0) & np.isfinite(conc) & np.isfinite(signal)
    conc, signal = conc[usable], signal[usable]

    if len(conc) < MIN_POINTS_FOR_FIT:
        raise ValueError(
            f"need >={MIN_POINTS_FOR_FIT} valid points to fit 4PL, got {len(conc)}"
        )

    order = np.argsort(conc)
    conc, signal = conc[order], signal[order]

    p0 = [
        float(np.min(signal)),
        float(np.max(signal)),
        float(np.exp(np.mean(np.log(conc)))),  # geometric midpoint
        1.0,
    ]
    bounds = (
        [-np.inf, -np.inf, conc.min() * 1e-3, 0.1],
        [np.inf, np.inf, conc.max() * 1e3, 10.0],
    )

    popt, _ = curve_fit(four_pl, conc, signal, p0=p0, bounds=bounds, maxfev=10000)
    bottom, top, ec50, hill = popt

    residuals = signal - four_pl(conc, *popt)
    ss_tot = float(np.sum((signal - signal.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(residuals**2)) / ss_tot if ss_tot > 0 else 0.0

    fit = CurveFit(
        bottom=float(bottom),
        top=float(top),
        ec50=float(ec50),
        hill=float(hill),
        r_squared=r_squared,
        n_points=int(len(conc)),
        conc_range=(float(conc.min()), float(conc.max())),
    )
    _run_qc(fit, conc, signal, replicate_cv)
    return fit


def _run_qc(fit: CurveFit, conc, signal, replicate_cv) -> None:
    """Attach QC flags with plain-English reasons an agent can relay.

    Checks are based on the OBSERVED data wherever possible rather than on
    fitted parameters. When a curve is bad the fit is unreliable by
    definition, so using `fit.top`/`fit.bottom` as a yardstick produces
    nonsense flags on exactly the curves that most need correct ones.

    `conc` and `signal` arrive sorted by ascending concentration.
    """
    observed_range = float(signal.max() - signal.min())
    noise = estimate_noise(signal)

    def flag(name: str, reason: str) -> None:
        fit.flags.append(name)
        fit.reasons[name] = reason

    # Checked first and short-circuits: if the signal never rose above
    # noise, describing its "shape" is meaningless and every downstream
    # check would just be reporting on random scatter.
    #
    # Compare the high-concentration end against the low-concentration end
    # rather than using min/max: the range of n noise samples grows with n,
    # so a range-based test drifts with the number of concentrations.
    third = max(1, len(signal) // 3)
    low_end = float(signal[:third].mean())
    high_end = float(signal[-third:].mean())
    response = high_end - low_end
    if response < NOISE_MULTIPLE_FOR_RESPONSE * noise:
        flag(
            "no_response",
            f"Mean signal at the highest concentrations ({high_end:.3g}) is "
            f"not meaningfully above the lowest ({low_end:.3g}); the "
            f"difference ({response:.3g}) is within "
            f"{NOISE_MULTIPLE_FOR_RESPONSE:g}x baseline noise ({noise:.3g}). "
            f"No binding detected above background.",
        )
        return

    if fit.r_squared < MIN_R_SQUARED:
        flag(
            "poor_fit",
            f"4PL fit R^2 = {fit.r_squared:.3f}, below the {MIN_R_SQUARED} "
            f"threshold. The model does not describe these points well, so "
            f"the reported KD is unreliable.",
        )

    low, high = fit.conc_range
    if not (low <= fit.ec50 <= high):
        direction = "lower" if fit.ec50 < low else "higher"
        flag(
            "ec50_out_of_range",
            f"Fitted EC50 ({fit.ec50:.3g}) falls outside the tested range "
            f"({low:.3g}-{high:.3g}). The value is extrapolated rather than "
            f"measured — re-run including {direction} concentrations.",
        )

    # Hook effect: a normal binding curve peaks at its highest
    # concentration. If the peak sits earlier AND the signal falls
    # meaningfully by the top of the range, the response is collapsing.
    if len(signal) >= 5:
        peak_idx = int(np.argmax(signal))
        if peak_idx < len(signal) - 2:
            tail_mean = float(signal[-2:].mean())
            drop = float(signal.max()) - tail_mean
            if drop > HOOK_DROP_FRACTION * observed_range:
                flag(
                    "hook_effect",
                    f"Signal peaks at {conc[peak_idx]:.3g} and then falls by "
                    f"{drop / observed_range:.0%} of its range at the highest "
                    f"concentrations instead of plateauing (hook effect). "
                    f"Commonly aggregation or prozone; the fit is distorted "
                    f"and a re-run is recommended.",
                )

    # Saturation: the standard criterion is that the top concentration
    # sits well above KD. Testing the final step between points instead is
    # tempting but too sensitive to exactly where the dilution series lands.
    top_conc = float(conc[-1])
    if top_conc < SATURATION_KD_MULTIPLE * fit.ec50:
        occupancy = top_conc / (top_conc + fit.ec50)
        flag(
            "unsaturated",
            f"Highest concentration tested ({top_conc:.3g}) is only "
            f"{top_conc / fit.ec50:.1f}x the fitted KD ({fit.ec50:.3g}), "
            f"reaching roughly {occupancy:.0%} occupancy. At least "
            f"{SATURATION_KD_MULTIPLE:g}x KD is needed to observe the "
            f"plateau — the top asymptote and KD are extrapolated. Re-run "
            f"with higher concentrations.",
        )

    if replicate_cv is not None:
        worst_cv = float(np.nanmax(replicate_cv))
        if worst_cv > MAX_REPLICATE_CV:
            flag(
                "high_variance",
                f"Replicate CV reaches {worst_cv:.0%}, above the "
                f"{MAX_REPLICATE_CV:.0%} threshold. Measurement precision is "
                f"poor at one or more concentrations.",
            )

    if fit.n_points < RECOMMENDED_POINTS:
        flag(
            "few_points",
            f"Only {fit.n_points} concentrations were tested. The 4PL model "
            f"has 4 free parameters, so at least {RECOMMENDED_POINTS} points "
            f"are recommended for a trustworthy fit.",
        )
