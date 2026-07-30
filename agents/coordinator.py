"""Supervisor routing between the ingest, assay and drawing specialists.

Auth: Google AI Studio API key via GOOGLE_API_KEY. Get one free at
https://aistudio.google.com/apikey and put it in a local .env file.

Config:
    GOOGLE_API_KEY        required
    AGENT_MODEL           optional, default "gemini-2.5-flash"
    COORDINATOR_MODEL     optional per-role overrides
    INGEST_MODEL
    ASSAY_MODEL
    DRAWING_MODEL
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph_supervisor import create_supervisor

from .prompts import COORDINATOR_PROMPT
from .specialists import build_assay_agent, build_drawing_agent, build_ingest_agent

load_dotenv()

DEFAULT_MODEL = "gemini-2.5-flash"


def _make_model(role_env: str) -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Create a key at "
            "https://aistudio.google.com/apikey and add it to a .env file:\n"
            "    GOOGLE_API_KEY=your-key-here"
        )
    model_id = os.getenv(role_env) or os.getenv("AGENT_MODEL", DEFAULT_MODEL)
    return ChatGoogleGenerativeAI(model=model_id, temperature=0.1, max_retries=2)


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
