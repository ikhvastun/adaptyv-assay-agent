"""Streamlit front end for the assay QC agent."""

import glob
import hmac
import os
import re
import tempfile
import uuid

import streamlit as st
from dotenv import load_dotenv

# Loaded explicitly rather than relying on the side effect of importing
# agents.coordinator: the access gate below reads the environment, and
# auth that depends on transitive import order breaks the first time
# someone reorders the imports.
load_dotenv()


def _promote_streamlit_secrets() -> None:
    """Copy Streamlit-managed secrets into the environment.

    Hosts disagree about how secrets arrive: Streamlit Community Cloud
    populates st.secrets, most others set environment variables, and
    locally they come from .env. Normalising to os.environ keeps the
    agent modules free of any Streamlit dependency — they should not
    import a web framework to read a key.

    setdefault so a real environment variable always wins.
    """
    try:
        secrets = dict(st.secrets)
    except Exception:
        return  # nothing configured; .env or real env vars will do
    for key, value in secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)


_promote_streamlit_secrets()

from agent import ask_agent  # noqa: E402
from utils.state import plate_manager  # noqa: E402

st.set_page_config(
    page_title="Assay QC Agent",
    page_icon="🧪",
    layout="wide",
)


def check_access() -> bool:
    """Gate the app behind a shared access code.

    Reads APP_PASSWORD from the environment — on Hugging Face Spaces that
    comes from the Space's encrypted Secrets, locally from .env. Note this
    is os.getenv and not st.secrets: HF injects secrets as environment
    variables, and st.secrets only reads .streamlit/secrets.toml.

    When APP_PASSWORD is unset the app stays open but says so loudly. A
    misconfigured deployment should be visible rather than silently
    unprotected, and requiring a code for local development is friction
    with no benefit.
    """
    expected = os.getenv("APP_PASSWORD")
    if not expected:
        st.warning(
            "No `APP_PASSWORD` is set, so this instance is open to anyone "
            "with the URL. Fine locally; set it before deploying.",
            icon="⚠️",
        )
        return True

    if st.session_state.get("access_granted"):
        return True

    st.title("🧪 Assay QC Agent")
    st.caption("Enter the access code from your invitation to continue.")
    entered = st.text_input("Access code", type="password",
                            label_visibility="collapsed")
    if entered:
        # compare_digest rather than == so the check does not leak the
        # code's length or prefix through response timing.
        if hmac.compare_digest(entered, expected):
            st.session_state.access_granted = True
            st.rerun()
        else:
            st.error("Incorrect access code.")
    return False


if not check_access():
    st.stop()

DEMO_GLOB = "data/plate_*.csv"

QUICK_ACTIONS = [
    ("Fit all curves", "Fit all the curves and show me the QC verdicts."),
    ("QC summary", "Give me a QC summary of the plate."),
    ("Plate overview", "Show me an overview plot of every variant."),
    ("Rank binders", "Rank the variants by binding affinity."),
]

EXAMPLES = """
- `Why was VAR_C flagged?` — the reasoning behind a QC verdict
- `Plot the three tightest binders` — ranks, then draws their curves
- `Compare VAR_A and VAR_H` — dose-response on shared axes
- `Which variants have no reportable KD, and why?`
- `Show me the plate overview`
"""


def strip_plot_tokens(text: str) -> str:
    """Remove `PLOT:path` markers — the images render separately."""
    text = re.sub(r"\s*PLOT:\S+\.png", "", text)
    return text.strip()


def demo_plate_path() -> str | None:
    matches = sorted(glob.glob(DEMO_GLOB))
    return matches[0] if matches else None


def save_upload(uploaded) -> str:
    suffix = os.path.splitext(uploaded.name)[1] or ".csv"
    path = os.path.join(tempfile.gettempdir(), f"plate_{uuid.uuid4().hex}{suffix}")
    with open(path, "wb") as fh:
        fh.write(uploaded.getvalue())
    return path


def run_turn(prompt: str, spinner: str = "Working…") -> None:
    """Send a prompt through the agents and append the exchange to history."""
    with st.spinner(spinner):
        answer, plots = ask_agent(prompt, st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    entry = {"role": "assistant", "content": strip_plot_tokens(answer)}
    if plots:
        entry["plots"] = plots
    st.session_state.messages.append(entry)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "loaded_path" not in st.session_state:
    st.session_state.loaded_path = None


# --- Sidebar -----------------------------------------------------------

with st.sidebar:
    st.header("Plate data")

    demo = demo_plate_path()
    if demo and st.button("Load demo plate", use_container_width=True,
                          type="primary"):
        st.session_state.messages = []
        st.session_state.loaded_path = demo
        run_turn(f"Load the plate export at {demo}", "Inspecting plate…")
        st.rerun()

    uploaded = st.file_uploader("…or upload an export", type=["csv", "tsv", "txt"])
    if uploaded is not None and st.session_state.loaded_path != uploaded.name:
        path = save_upload(uploaded)
        st.session_state.messages = []
        st.session_state.loaded_path = uploaded.name
        run_turn(f"Load the plate export at {path}", f"Inspecting {uploaded.name}…")
        st.rerun()

    st.divider()

    if plate_manager.is_loaded:
        st.success(plate_manager.plate_id or "Plate loaded")
        col_a, col_b = st.columns(2)
        col_a.metric("Variants", len(plate_manager.variants))
        col_b.metric("Points", len(plate_manager.df))

        if plate_manager.fits:
            passed = sum(1 for f in plate_manager.fits.values() if f.is_reliable)
            total = len(plate_manager.fits)
            st.metric("Passed QC", f"{passed}/{total}")
            for name in sorted(plate_manager.fits):
                fit = plate_manager.fits[name]
                icon = "🟢" if fit.is_reliable else "🔴"
                st.caption(f"{icon} **{name}** — {fit.format_kd()}")
        else:
            st.caption("No curves fitted yet.")
    else:
        st.info("No plate loaded.")

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main --------------------------------------------------------------

st.title("🧪 Assay QC Agent")
st.caption(
    "Reads a plate-reader export, fits dose-response curves, and explains "
    "which results are not trustworthy — and why."
)

if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "**GOOGLE_API_KEY is not set.** Create a free key at "
        "https://aistudio.google.com/apikey and save it to a `.env` file "
        "in the project root:\n\n```\nGOOGLE_API_KEY=your-key-here\n```"
    )
    st.stop()

if not plate_manager.is_loaded and not st.session_state.messages:
    st.info("👈 Load the demo plate to begin, or upload your own export.")
    with st.expander("What this does", expanded=True):
        st.markdown(
            """
            A fitted KD is not automatically a measurement. A curve can fit
            beautifully and still be unreportable — the plateau was never
            reached, the signal hooked at high concentration, the response
            never rose above noise.

            This agent runs that first-pass judgement and explains itself,
            so a flagged result tells you what to do about it rather than
            just that something is wrong.

            The demo plate contains eight variants: four clean, and four
            with deliberately planted failure modes.
            """
        )

if plate_manager.is_loaded:
    cols = st.columns(len(QUICK_ACTIONS))
    for col, (label, prompt) in zip(cols, QUICK_ACTIONS):
        if col.button(label, use_container_width=True):
            run_turn(prompt, f"{label}…")
            st.rerun()
    st.divider()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for path in message.get("plots", []):
            if os.path.exists(path):
                st.image(path)

if prompt := st.chat_input("Ask about the plate…"):
    run_turn(prompt, "Thinking…")
    st.rerun()

if plate_manager.is_loaded:
    with st.expander("Things to try"):
        st.markdown(EXAMPLES)
