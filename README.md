---
title: Assay QC Agent
emoji: 🧪
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.60.0
app_file: app.py
pinned: false
short_description: Fits binding curves and explains which results to distrust
---

# Assay QC Agent

A conversational assistant for binding-assay data: it reads a raw plate-reader
export, fits dose-response curves, and — the part that matters — tells you
which results you should not trust, and why.

## Why this

Adaptyv sells clean, labelled binding data. Someone has to decide what counts
as clean. A curve can fit beautifully and still be unreportable: the plateau
was never reached, the signal hooks at high concentration, the replicates
disagree. That judgement is repetitive, needs domain knowledge, and sits
directly in the delivery path between the instrument and the customer.

This is an attempt to automate the first pass of it, and to make the output
explainable rather than a bare pass/fail — every flag carries the reasoning a
scientist would give.

![Plate QC preview](data/plate_preview.png)

*Eight variants from a synthetic plate. Four clean curves recover their true
KD; four planted failures are caught and explained. Where the verdict
invalidates the fit, no KD is reported at all.*

## Status

Built and tested:

- **`utils/curves.py`** — 4PL dose-response fitting, KD extraction, and a QC
  layer producing six flags (`poor_fit`, `ec50_out_of_range`, `unsaturated`,
  `hook_effect`, `no_response`, `high_variance`, `few_points`), each with a
  plain-English explanation.
- **`data/generate_synthetic.py`** — realistic plate-reader export with
  metadata preamble and footer, eight variants, four with deliberately
  planted failure modes.
- **`tests/`** — 31 tests. Unit tests per QC rule, plus an end-to-end plate
  test asserting the expected verdict for every variant.

Not built yet: the agent layer (ingest / assay / drawing specialists behind a
supervisor) and the Streamlit UI.

## QC design note

QC checks run against the **observed data**, not the fitted parameters. That
distinction turned out to matter: an early version compared signal against
`fit.top`/`fit.bottom`, which are meaningless precisely when a curve is bad,
and it mislabelled an unsaturated curve and a flat non-binder as hook effects.

Similarly, noise is estimated from successive differences across all points
rather than the standard deviation of the first few. With 3–4 samples that
estimate swings wildly; one unluckily tight baseline made the threshold four
times too strict and let a flat curve through.

Both bugs passed unit tests and were only caught by running a full plate —
which is why `tests/test_plate_qc.py` exists and carries regression tests for
each.

## Run

```bash
uv sync
uv run python data/generate_synthetic.py    # writes data/plate_*.csv
uv run pytest                                # 31 tests
```

Fitting a plate directly:

```python
import numpy as np, pandas as pd
from utils.curves import fit_dose_response

df = pd.read_csv("data/plate_ADPT-2026-0730-01.csv",
                 skiprows=12, skipfooter=4, engine="python")
conc = np.array([float(c) for c in df.columns[1:]])

for _, row in df.iterrows():
    fit = fit_dose_response(conc, row.iloc[1:].to_numpy(dtype=float))
    print(row.iloc[0], fit.format_kd(), fit.flags or "OK")
```

Expected output — the four planted failures are caught, the four clean
variants recover their true KD within 25%:

```
VAR_A 5.07 nM        OK
VAR_B 114 nM         OK
VAR_C 7.67 nM        ['poor_fit', 'hook_effect']
VAR_D not reportable ['poor_fit', 'unsaturated']
VAR_E not reportable ['no_response']
VAR_F 40.3 nM        OK
VAR_G 35.4 nM        OK
VAR_H 1.08 nM        OK
```

`uv run python scripts/preview_plate.py` renders all eight panels with fits
and verdicts to `data/plate_preview.png`.

## Reporting rule

`fit.ec50` always holds whatever the optimiser converged on. `fit.reportable_kd`
returns `None` when the verdict is `no_response`, `unsaturated`, or
`ec50_out_of_range` — cases where the number describes noise or an unobserved
plateau rather than a measurement.

This matters more than it sounds. On the flat well, `curve_fit` happily returns
"KD = 0.0705 nM" to three significant figures. Printing that next to "no binding
detected" presents an optimiser artefact as data. A hook effect, by contrast,
still has its midpoint measured from real signal, so the KD is qualified by the
flag rather than withheld.

## Deploying to Hugging Face Spaces

The app runs anywhere that can serve Streamlit. These are the steps for a
Space, which needs no billing setup and gives reviewers a URL that works
without an account.

**1. Create the account and Space.** Sign up at https://huggingface.co/join,
then https://huggingface.co/new-space. Name it `assay-qc-agent`, pick
**Streamlit** as the SDK and **Public** as the visibility. Public means the
URL works for anyone you send it to; the access code below is what stops
strangers from using it.

**2. Add the secrets.** In the Space, *Settings → Variables and secrets →
New secret*. Add two, both as **Secrets** rather than Variables — Variables
are shown in plaintext in the UI:

| Name | Value |
|---|---|
| `GOOGLE_API_KEY` | your key from https://aistudio.google.com/apikey |
| `APP_PASSWORD` | any phrase; this is what reviewers type to get in |

**3. Authenticate git.** Create a token at
https://huggingface.co/settings/tokens with **write** access.

**4. Push.**

```bash
git remote add space https://huggingface.co/spaces/<your-username>/assay-qc-agent
git push space main          # username = your HF username, password = the token
```

The Space rebuilds on every push, taking a couple of minutes the first time
while it installs `requirements.txt`.

**5. Share.** Send the Space URL and the access code. Reviewers need no
Hugging Face account.

### Notes

- A public Space's source is browsable. That is intentional here — a
  reviewer can read the code without cloning — but it means the repository
  is effectively public once pushed. The secrets are safe; they live in the
  encrypted store, never in git.
- Secrets arrive as environment variables, so the code reads them with
  `os.getenv`. `st.secrets` would not see them without a `secrets.toml`,
  which would defeat the point of a secret store.
- The access code is a deterrent against drive-by traffic spending your API
  quota. It is not meaningful security against someone who wants in.
- `requirements.txt` is exported from `uv.lock`. Regenerate it after any
  dependency change:
  `uv export --no-hashes --no-dev --no-emit-project --format requirements-txt -o requirements.txt`

## Limitations

- Synthetic data only. Curve shapes and noise are modelled, not measured.
- 1:1 binding assumed, so EC50 is reported as KD. Cooperative or multi-site
  binding would need a different model.
- QC thresholds (R² ≥ 0.95, top concentration ≥ 5× KD, 15% hook drop) are
  defensible defaults, not validated against a labelled set of good and bad
  curves. Given real flagged/unflagged data they should be tuned.
- No replicate handling yet: `high_variance` accepts a CV array but nothing
  computes one from raw wells.
