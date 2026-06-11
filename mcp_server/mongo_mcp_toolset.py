"""mongo_mcp_toolset.py
---------------------------
Creates a reusable MCPToolset that connects every ADK agent to
mongo_mcp_server.py via stdio.

Usage
-----
    from utils.mongo_mcp_toolset import build_mongo_toolset

    toolset = build_mongo_toolset()          # returns MCPToolset
    agent   = Agent(..., tools=[toolset, FunctionTool(other_fn)])

The MCPToolset is synchronous-safe: it is passed directly into the Agent
constructor and ADK manages the async lifecycle (connection + teardown).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters


# Absolute path to the MCP server so it works regardless of cwd.
_MCP_SERVER_PATH = str(
    Path(__file__).resolve().parent.parent / "mongo_mcp_server.py"
)


def build_mongo_toolset(
    tool_filter: list[str] | None = None,
) -> MCPToolset:
    """
    Build and return an MCPToolset that spawns mongo_mcp_server.py as a
    subprocess and communicates with it over stdio.

    Args:
        tool_filter: Optional list of tool names to expose to the agent.
                     If None, all tools are exposed.

    Returns:
        MCPToolset ready to be added to an ADK Agent's tools list.
    """
    kwargs: dict = dict(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,           # same Python interpreter
                args=[_MCP_SERVER_PATH],
                env={
                    **os.environ,                 # forward all env vars (MONGODB_URI, etc.)
                },
            ),
            timeout=30,
        ),
    )
    if tool_filter:
        kwargs["tool_filter"] = tool_filter

    return MCPToolset(**kwargs)


# ── Per-agent convenience factories ──────────────────────────────────────────

def patient_care_toolset() -> MCPToolset:
    """Expose only the patient-management tools to PatientCareAgent."""
    return build_mongo_toolset(
        tool_filter=["register_patient", "lookup_patient", "book_appointment"]
    )


def healthcare_data_toolset() -> MCPToolset:
    """Expose all data tools to HealthcareDataAgent."""
    return build_mongo_toolset()     # all tools


def clinical_toolset() -> MCPToolset:
    """Expose visit-note writing to ClinicalAssistantAgent."""
    return build_mongo_toolset(
        tool_filter=["write_visit_note", "get_patient_context"]
    )


def prescription_toolset() -> MCPToolset:
    """Expose medication + care-plan writing to PrescriptionAgent."""
    return build_mongo_toolset(
        tool_filter=["create_medication_request", "create_care_plan", "get_patient_context"]
    )