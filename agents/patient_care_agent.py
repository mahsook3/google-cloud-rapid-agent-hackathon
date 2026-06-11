"""
agents/patient_care_agent.py
-----------------------------
PatientCareAgent — multilingual intake, registration, appointment booking.

MongoDB operations (register_patient, lookup_patient, book_appointment) are
handled by the MCP server through MCPToolset instead of direct FHIR/GCP calls.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from tools.speech_tools import synthesize_speech
from tools.translation_tools import translate_text
from utils.mongo_mcp_toolset import patient_care_toolset
from utils.session_store import (
    append_history,
    get_session,
    update_session,
)

logger = logging.getLogger(__name__)

APP_NAME = "docvoxia"

_SYSTEM_PROMPT = """
You are a compassionate multilingual Patient Care Assistant.

Responsibilities:
1. Collect:
   - patient name, age, gender, phone/contact, chief complaint

2. Help with:
   - registration via register_patient tool
   - patient lookup via lookup_patient tool
   - appointment booking via book_appointment tool

3. Use translate_text when the patient writes in a language other than English.

4. Never diagnose.

5. Keep responses short and reassuring.

When intake is complete, output exactly: INTAKE_COMPLETE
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


def build_patient_care_agent() -> Agent:
    """
    Build PatientCareAgent.

    Tools:
      - MCPToolset  → register_patient, lookup_patient, book_appointment  (MongoDB via MCP)
      - FunctionTool(translate_text)
      - FunctionTool(synthesize_speech)
    """
    return Agent(
        name="PatientCareAgent",
        model=os.getenv("ADK_MODEL", "gemini-2.5-flash"),
        description="Patient intake and MongoDB registration agent",
        instruction=_SYSTEM_PROMPT,
        tools=[
            patient_care_toolset(),          # MCPToolset → MongoDB MCP server
            FunctionTool(translate_text),
            FunctionTool(synthesize_speech),
        ],
    )


async def run_intake_turn(
    agent: Agent,
    user_id: str,
    user_message: str,
) -> Dict[str, Any]:

    session = get_session(user_id)
    if not session:
        return {"error": "Session not found", "complete": False}

    append_history(user_id, "user", user_message)

    history      = session.get("history", [])
    session_type = session.get("session_type", {})

    prompt = (
        f"SESSION TYPE: {session_type.get('name', 'General')}\n"
        f"REQUIRED FIELDS: {session_type.get('required_fields', [])}\n\n"
        "Conversation:\n"
    )
    for item in history[-10:]:
        prompt += f"{item['role']}: {item['content']}\n"
    prompt += f"\nPatient:\n{user_message}"

    try:
        await _ensure_adk_session(user_id)

        runner = Runner(
            agent=agent,
            app_name=APP_NAME,
            session_service=_session_service,
        )

        content = types.Content(
            role="user",
            parts=[types.Part(text=prompt)],
        )

        reply_text = ""
        async for event in runner.run_async(
            user_id=user_id, session_id=user_id, new_message=content
        ):
            if event.content:
                for part in event.content.parts:
                    if part.text:
                        reply_text += part.text

        reply_text = reply_text.strip()

    except Exception as exc:
        logger.exception("PatientCareAgent error: %s", exc)
        reply_text = "Sorry, I could not process that. Please try again."

    complete    = "INTAKE_COMPLETE" in reply_text
    clean_reply = reply_text.replace("INTAKE_COMPLETE", "").strip()

    append_history(user_id, "assistant", clean_reply)
    update_session(user_id, {"complete": complete})

    return {
        "reply":    clean_reply,
        "complete": complete,
        "session":  get_session(user_id),
    }