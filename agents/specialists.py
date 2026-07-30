"""The three specialist agents.

Each is a plain ReAct agent over its own tool set. `name` is required —
the supervisor uses it for handoffs, and the response extractor in
agent.py uses it to tell a specialist's answer apart from the
supervisor's summary of that answer.
"""

from langchain.agents import create_agent

from utils.tools.assay import assay_tools, tool_rank_binders
from utils.tools.drawing import drawing_tools
from utils.tools.ingest import ingest_tools, tool_plate_status

from .prompts import ASSAY_PROMPT, DRAWING_PROMPT, INGEST_PROMPT


def build_ingest_agent(model):
    return create_agent(
        model=model,
        tools=ingest_tools,
        system_prompt=INGEST_PROMPT,
        name="ingest_agent",
    )


def build_assay_agent(model):
    # tool_plate_status is read-only and lets the agent answer "is anything
    # loaded?" without bouncing back through the supervisor.
    return create_agent(
        model=model,
        tools=[*assay_tools, tool_plate_status],
        system_prompt=ASSAY_PROMPT,
        name="assay_agent",
    )


def build_drawing_agent(model):
    # tool_rank_binders is read-only. Without it "plot the three tightest
    # binders" is unanswerable: the agent can draw any named variants but
    # has no way to discover which ones are tightest.
    return create_agent(
        model=model,
        tools=[*drawing_tools, tool_plate_status, tool_rank_binders],
        system_prompt=DRAWING_PROMPT,
        name="drawing_agent",
    )
