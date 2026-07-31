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

## What's here

**Analysis** — `utils/curves.py` fits a 4-parameter logistic, extracts KD, and
runs a QC layer producing seven flags (`poor_fit`, `ec50_out_of_range`,
`unsaturated`, `hook_effect`, `no_response`, `high_variance`, `few_points`),
each carrying the reasoning a scientist would give. `utils/plates.py` locates
the tabular block inside an instrument export and reshapes it to tidy data.

**Agents** — a LangGraph supervisor routes to three specialists:

| Agent | Owns |
|---|---|
| `ingest_agent` | detecting plate structure, loading exports |
| `assay_agent` | fitting, QC verdicts, explanations, affinity ranking |
| `drawing_agent` | dose-response curves, KD comparison, plate overview |

Routing keys on the output the user wants — a loaded file, an answer, or a
figure — rather than on vocabulary, because words like "outlier" and "check"
appear across all three and route wrongly.

**Interface** — `app.py`. The four buttons call their tools directly, so they
are instant and cost no model quota; the chat box exercises the agents. That
split also means the app stays usable if the chat hits a rate limit.

**Data** — `data/generate_synthetic.py` writes a plate-reader-style export
with metadata preamble and footer, eight variants, four carrying deliberately
planted failure modes so the QC demo is reproducible.

**Tests** — 62. Per-rule QC unit tests, a whole-plate end-to-end verdict test,
answer-extraction cases, plot-tool concurrency, and the guarantee that quick
actions never construct a model.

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

## Deploying to Streamlit Community Cloud

Free, and it reads directly from a GitHub repository.

**1. Push to GitHub.** Community Cloud only reads from GitHub, so the
repository needs a remote there even if it also lives elsewhere.

```bash
git remote add github https://github.com/<your-username>/adaptyv-assay-agent.git
git push -u github main
```

**2. Create the app.** Sign in at https://share.streamlit.io with GitHub,
then *Create app → Deploy a public app from GitHub*. Point it at the
repository, branch `main`, main file `app.py`.

**3. Add the secrets.** Under *Advanced settings → Secrets*, paste TOML —
note this is TOML, not the `KEY=value` form used in `.env`:

```toml
GOOGLE_API_KEY = "your-key-here"
APP_PASSWORD = "the-code-you-give-reviewers"
```

**4. Share.** Send the app URL and the access code. Viewers need no account
of any kind.

### Notes

- Secrets set here reach the app two ways: Streamlit exposes them through
  `st.secrets`, and `app.py` promotes them into `os.environ` at startup so
  the agent modules can read them with `os.getenv` without importing a web
  framework.
- The app sleeps after a period of inactivity and takes roughly thirty
  seconds to wake. Worth loading it yourself shortly before a demo.
- Deployed apps are public. The access code is the only gate, and it is a
  deterrent against drive-by traffic spending the API quota rather than
  real security.
- `requirements.txt` is exported from `uv.lock`. Regenerate after any
  dependency change:
  `uv export --no-hashes --no-dev --no-emit-project --format requirements-txt -o requirements.txt`

Hugging Face Spaces was the original plan, but as of mid-2026 any Space
that runs compute requires a PRO subscription — only Static Spaces, which
cannot run Python, remain free.

## Limitations

- Synthetic data only. Curve shapes and noise are modelled, not measured.
- 1:1 binding assumed, so EC50 is reported as KD. Cooperative or multi-site
  binding would need a different model.
- QC thresholds (R² ≥ 0.95, top concentration ≥ 5× KD, 15% hook drop) are
  defensible defaults, not validated against a labelled set of good and bad
  curves. Given real flagged/unflagged data they should be tuned.
- No replicate handling yet: `high_variance` accepts a CV array but nothing
  computes one from raw wells.
