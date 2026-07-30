"""Generate a synthetic plate-reader export with planted QC failures.

The output deliberately imitates a real instrument export: metadata
preamble, the data block, then footer text. Parsing that is the ingest
agent's first job.

Each variant is a known failure mode so the QC demo is reproducible
rather than dependent on real data misbehaving:

    VAR_A  clean, tight binder        KD ~ 5 nM
    VAR_B  clean, weak binder         KD ~ 100 nM
    VAR_C  hook effect at high conc
    VAR_D  unsaturated (KD above top tested concentration)
    VAR_E  flat, no binding
    VAR_F  clean, mid-range           KD ~ 40 nM
    VAR_G  very noisy (fit degrades)
    VAR_H  clean, very tight          KD ~ 1 nM

Run:  uv run python data/generate_synthetic.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.curves import four_pl  # noqa: E402

TOP_CONC_NM = 1000.0
N_CONC = 12
DILUTION = 3.0
PLATE_ID = "ADPT-2026-0730-01"
OUT_PATH = Path(__file__).parent / f"plate_{PLATE_ID}.csv"

# name -> (kd, top, failure_mode)
VARIANTS = {
    "VAR_A": (5.0, 100.0, None),
    # KD 100 nM against a 1000 nM top concentration = 10x, comfortably
    # saturated. Pushing this to 200 would sit right on the 5x saturation
    # threshold and make the demo's flag output ambiguous.
    "VAR_B": (100.0, 95.0, None),
    "VAR_C": (15.0, 100.0, "hook"),
    "VAR_D": (8000.0, 100.0, "unsaturated"),
    "VAR_E": (50.0, 0.0, "flat"),
    "VAR_F": (40.0, 98.0, None),
    "VAR_G": (30.0, 100.0, "noisy"),
    "VAR_H": (1.0, 102.0, None),
}


def serial_dilution(top=TOP_CONC_NM, n=N_CONC, factor=DILUTION):
    return top / (factor ** np.arange(n))


def simulate(kd, top, mode, conc, rng):
    baseline = 4.0
    signal = four_pl(conc, baseline, top + baseline, kd, 1.0)
    noise = 8.0 if mode == "noisy" else 1.2
    signal = signal + rng.normal(0, noise, size=len(conc))

    if mode == "hook":
        # Prozone: response collapses at the two highest concentrations.
        order = np.argsort(conc)
        signal[order[-1]] -= 0.45 * top
        signal[order[-2]] -= 0.22 * top
    elif mode == "flat":
        signal = baseline + rng.normal(0, 1.0, size=len(conc))

    return np.maximum(signal, 0.0)


def main():
    rng = np.random.default_rng(20260730)
    conc = serial_dilution()

    preamble = [
        "Adaptyv Bio - Plate Reader Export",
        "Instrument: SpectraMax M5",
        "Date: 2026-07-30 09:14:22",
        f"Plate ID: {PLATE_ID}",
        "Assay: Binding (fluorescence polarisation)",
        "Wavelength: 485/525 nm",
        "Temperature: 25.0 C",
        "Concentration units: nM",
        f"Dilution series: {DILUTION:g}-fold from {TOP_CONC_NM:g} nM, "
        f"{N_CONC} points",
        "Operator: automated",
        "SYNTHETIC DATA - generated for demo purposes, not real measurements",
        "",
    ]

    header = "variant," + ",".join(f"{c:.4g}" for c in conc)
    rows = []
    for name, (kd, top, mode) in VARIANTS.items():
        signal = simulate(kd, top, mode, conc, rng)
        rows.append(name + "," + ",".join(f"{v:.3f}" for v in signal))

    footer = [
        "",
        "=== END OF PLATE ===",
        "Read time: 00:02:41",
        "Checksum: 8f3ac91e",
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(preamble + [header] + rows + footer) + "\n")

    print(f"wrote {OUT_PATH}")
    print(f"  {len(preamble)} preamble lines, {len(rows)} variants, "
          f"{N_CONC} concentrations, {len(footer)} footer lines")
    print(f"  concentrations: {conc[0]:.4g} -> {conc[-1]:.4g} nM")


if __name__ == "__main__":
    main()
