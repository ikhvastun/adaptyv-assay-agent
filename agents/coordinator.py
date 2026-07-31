"""Supervisor routing between the ingest, assay and drawing specialists.

Auth: Google AI Studio API key via GOOGLE_API_KEY. Get one free at
https://aistudio.google.com/apikey and put it in a local .env file.

Config:
    GOOGLE_API_KEY        required
    AGENT_MODEL           optional, see DEFAULT_MODEL below
    COORDINATOR_MODEL     optional per-role overrides
    INGEST_MODEL
    ASSAY_MODEL
    DRAWING_MODEL

To see what a given key can actually reach:
    GET https://generativelanguage.googleapis.com/v1beta/models?key=...
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph_supervisor import create_supervisor

from .prompts import COORDINATOR_PROMPT
from .specialists import build_assay_agent, build_drawing_agent, build_ingest_agent

load_dotenv()

# Pinned rather than using the `gemini-flash-latest` alias: an alias can
# change model behaviour without a deploy, which is the wrong trade for
# something reviewers may open at any time.
#
# Note that model availability is per-key. gemini-2.5-flash still answers
# for older keys but returns 404 "no longer available to new users" for
# keys issued after its sunset, so a model working locally says nothing
# about whether it works in deployment.
#
# Lite tier because free-tier quota is per-minute and per-model, and the
# supervisor pattern amplifies one user question into roughly five model
# calls. gemini-3.6-flash allows 5 requests/minute free, so a single click
# could exhaust the budget. This workload is routing and table formatting,
# which does not need a flagship model.
DEFAULT_MODEL = "gemini-3.5-flash-lite"


def _make_model(role_env: str) -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Create a key at "
            "https://aistudio.google.com/apikey and add it to a .env file:\n"
            "    GOOGLE_API_KEY=your-key-here"
        )
    model_id = os.getenv(role_env) or os.getenv("AGENT_MODEL", DEFAULT_MODEL)
    # No temperature: the 3.x flash models use fixed sampling and warn on
    # every call that the parameter is being ignored. Setting a value that
    # does nothing except fill the logs is worse than not setting one.
    return ChatGoogleGenerativeAI(model=model_id, max_retries=2)


@lru_cache(maxsize=1)
def get_coordinator():
    """Compiled supervisor graph, built once per process."""
    supervisor = create_supervisor(
        agents=[
            build_ingest_agent(_make_model("INGEST_MODEL")),
            build_assay_agent(_make_model("ASSAY_MODEL")),
            build_drawing_agent(_make_model("DRAWING_MODEL")),
        ],
        model=_make_model("COORDINATOR_MODEL"),
        prompt=COORDINATOR_PROMPT,
        output_mode="last_message",
    )
    return supervisor.compile()
