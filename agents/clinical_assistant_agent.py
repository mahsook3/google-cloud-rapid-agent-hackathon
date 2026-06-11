"""
agents/clinical_assistant_agent.py
------------------------------------
ClinicalAssistantAgent — doctor support: symptom extraction, drug interaction
checks, SOAP note generation, and visit note persistence.

Visit notes are now written to MongoDB via the MCP server (write_visit_note tool)
instead of the GCP Healthcare FHIR API.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from tools.clinical_tools import (
    check_drug_interactions,
    extract_medical_terms,
    generate_soap_note,
)
from tools.translation_tools import translate_text
from utils.mongo_mcp_toolset import clinical_toolset
from utils.session_store import (
    append_history,
    get_session,
    update_session,
)

logger = logging.getLogger(__name__)

APP_NAME = "docvoxia"

_SYSTEM_PROMPT = """
You are an AI Clinical Assistant supporting doctors.

Responsibilities:
- Analyse doctor-patient conversations.
- Extract: symptoms, duration, severity, conditions, medications,
  observations, diagnoses, investigations.
- Detect possible drug interactions.
- Generate SOAP notes.
- Persist visit notes via write_visit_note tool (MongoDB).
- Never invent medical information.

Return JSON:
{
  "conditions":    [],
  "symptoms":      [],
  "medications":   [],
  "observations":  [],
  "diagnoses":     [],
  "investigations":[],
  "complete":      false
}
"""

_session_service = InMemorySessionService()


async def _ensure_adk_session(user_id: str):
    try:
        existing = await _session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=user_id
        )
        if existing:
            return existing
    except Exception:
        pass
    return await _session_service.create_session(
        app_name=APP_NAME, user_id=user_id, session_id=user_id
    )


def build_clinical_assistant_agent() -> Agent:
    """
    Build ClinicalAssistantAgent.

    Tools:
      - MCPToolset  → write_visit_note, get_patient_context  (MongoDB via MCP)
      - FunctionTool(extract_medical_terms)
      - FunctionTool(check_drug_interactions)
      - FunctionTool(generate_soap_note)
      - FunctionTool(translate_text)
    """
    return Agent(
        name="ClinicalAssistantAgent",
        model=os.getenv("ADK_MODEL", "gemini-2.5-flash"),
        description="Clinical extraction, SOAP generation, and MongoDB visit-note agent",
        instruction=_SYSTEM_PROMPT,
        tools=[
            clinical_toolset(),              # MCPToolset → MongoDB MCP server
            FunctionTool(extract_medical_terms),
            FunctionTool(check_drug_interactions),
            FunctionTool(generate_soap_note),
            FunctionTool(translate_text),
        ],
    )


async def _run_agent(agent: Agent, user_id: str, prompt: str) -> str:
    await _ensure_adk_session(user_id)

    runner = Runner(
        agent=agent,
        app_name=APP_NAME,
        session_service=_session_service,
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text=prompt)],
    )

    output = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=user_id, new_message=message
    ):
        if event.content:
            for part in event.content.parts:
                if part.text:
                    output += part.text

    return output.strip()


async def check_completeness(
    agent: Agent,
    user_id: str,
    query: str,
) -> Dict[str, Any]:
    session = get_session(user_id)
    if not session:
        return {"error": "Session not found"}

    append_history(user_id, "user", query)

    prompt = (
        f"Analyse this clinical query.\n\n"
        f"Session:\n{session.get('session_type', {})}\n\n"
        f"Query:\n{query}\n\n"
        "Return JSON only."
    )

    try:
        raw = await _run_agent(agent, user_id, prompt)
    except Exception as exc:
        logger.exception("Clinical agent error: %s", exc)
        return {"complete": False, "error": str(exc)}

    parsed = _parse_json(raw)

    medical_terms = {
        "conditions":   parsed.get("conditions", []),
        "symptoms":     parsed.get("symptoms", []),
        "medications":  parsed.get("medications", []),
        "observations": parsed.get("observations", []),
        "diagnoses":    parsed.get("diagnoses", []),
    }
    complete = bool(parsed.get("complete", False))

    update_session(user_id, {"medical_terms": medical_terms, "complete": complete})
    append_history(user_id, "assistant", raw)

    return {"complete": complete, "medical_terms": medical_terms}


async def answer_clarification(agent, user_id, clarification):
    return await check_completeness(agent, user_id, clarification)


async def generate_clarifying_question(agent, user_id):
    session = get_session(user_id)
    if not session:
        return {"error": "Session missing"}

    prompt = (
        f"Conversation:\n{session.get('history', [])}\n\n"
        "Find the single most important missing clinical question.\n"
        "Return only the question."
    )

    try:
        question = await _run_agent(agent, user_id, prompt)
    except Exception:
        question = "Please describe your symptoms in more detail."

    return {"clarifying_question": question}


async def get_final_info(agent, user_id):
    session = get_session(user_id)
    if not session:
        return {"error": "Session missing"}

    conversation = "\n".join(
        f"{x['role']}: {x['content']}" for x in session.get("history", [])
    )

    prompt = (
        f"Generate medical summary.\n\nConversation:\n{conversation}\n\n"
        "Include: Chief complaint, History, Findings, Diagnosis, Plan"
    )

    summary = await _run_agent(agent, user_id, prompt)
    return {"formatted_info": summary}


def _parse_json(text: str) -> Dict[str, Any]:
    match = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1)
    try:
        return json.loads(text)
    except Exception:
        return {}