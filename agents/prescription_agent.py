"""
agents/prescription_agent.py
-----------------------------
PrescriptionAgent — structured prescription generation, follow-up instructions,
and MongoDB MedicationRequest + CarePlan persistence.

MongoDB writes are handled by the MCP server via MCPToolset instead of the
GCP Healthcare FHIR API.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from tools.prescription_tools import generate_prescription
from tools.speech_tools import synthesize_speech
from tools.translation_tools import translate_text
from utils.mongo_mcp_toolset import prescription_toolset
from utils.session_store import get_session

logger = logging.getLogger(__name__)

APP_NAME = "docvoxia"

_SYSTEM_PROMPT = """
You are a Prescription and Care Planning Assistant.

Responsibilities:
1. Generate structured prescriptions using generate_prescription tool.
   Include: generic name, brand name, strength, dosage form, dose,
   route, frequency, duration, instructions.

2. Generate: follow-up instructions, emergency guidance, lifestyle advice,
   adherence tips.

3. Save medication records via create_medication_request tool (MongoDB).
4. Save care plans via create_care_plan tool (MongoDB).
5. Flag allergy conflicts and high-risk medications.

Rules:
- Never invent medications or doses.
- Use only provided clinical information.

Format output as:
[PRESCRIPTION]
[FOLLOW-UP INSTRUCTIONS]
[PATIENT SUMMARY]
[MONGODB RESOURCES]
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


def build_prescription_agent() -> Agent:
    """
    Build PrescriptionAgent.

    Tools:
      - MCPToolset  → create_medication_request, create_care_plan,
                      get_patient_context  (MongoDB via MCP)
      - FunctionTool(generate_prescription)
      - FunctionTool(translate_text)
      - FunctionTool(synthesize_speech)
    """
    return Agent(
        name="PrescriptionAgent",
        model=os.getenv("ADK_MODEL", "gemini-2.5-flash"),
        description="Creates prescriptions and stores them in MongoDB",
        instruction=_SYSTEM_PROMPT,
        tools=[
            prescription_toolset(),          # MCPToolset → MongoDB MCP server
            FunctionTool(generate_prescription),
            FunctionTool(translate_text),
            FunctionTool(synthesize_speech),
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


async def generate_session_prescription(
    agent: Agent,
    user_id: str,
    target_language: str = "en",
    require_approval: bool = True,
) -> Dict[str, Any]:

    session = get_session(user_id)
    if not session:
        return {"error": "Session not found"}
    if not session.get("complete"):
        return {"error": "Session incomplete"}

    medical_terms = session.get("medical_terms", {})
    history       = session.get("history", [])
    session_type  = session.get("session_type", {})
    patient_id    = session.get("patient_id")

    transcript = "\n".join(
        f"{h['role'].upper()}: {h['content']}" for h in history
    )

    prompt = (
        f"Generate prescription.\n\n"
        f"Session: {session_type.get('name')}\n"
        f"Patient MongoDB ID: {patient_id}\n"
        f"Target language: {target_language}\n\n"
        f"Clinical information:\n{medical_terms}\n\n"
        f"Consultation:\n{transcript}\n\n"
        "Generate: Prescription, Follow-up, Patient summary, "
        "then call create_medication_request and create_care_plan to save to MongoDB."
    )

    try:
        output = await _run_agent(agent, user_id, prompt)
    except Exception as exc:
        logger.exception("PrescriptionAgent error: %s", exc)
        return {"error": str(exc)}

    sections = _parse_sections(output)

    return {
        "prescription":    sections.get("PRESCRIPTION", ""),
        "follow_up":       sections.get("FOLLOW-UP INSTRUCTIONS", ""),
        "patient_summary": sections.get("PATIENT SUMMARY", ""),
        "mongodb_records": sections.get("MONGODB RESOURCES", ""),
        "status":          "pending_approval" if require_approval else "finalized",
        "user_id":         user_id,
    }


def _parse_sections(text: str) -> Dict[str, str]:
    parts  = re.split(r"\[([A-Z /\-]+)\]", text)
    result = {}
    i = 1
    while i + 1 < len(parts):
        result[parts[i].strip()] = parts[i + 1].strip()
        i += 2
    return result