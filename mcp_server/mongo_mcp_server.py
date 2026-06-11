"""
mongo_mcp_server.py
--------------------
A lightweight MCP server that exposes MongoDB healthcare CRUD operations
as tools. Launched as a subprocess by Google ADK agents via StdioConnectionParams.

Start manually for testing:
    python mongo_mcp_server.py

ADK agents connect to it via:
    MCPToolset(connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(command="python", args=["mongo_mcp_server.py"])
    ))

Required env vars:
    MONGODB_URI          e.g. mongodb+srv://user:pass@cluster.mongodb.net
    MONGODB_DB_NAME      e.g. docvoxia_healthcare
"""

from __future__ import annotations

import os
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional
from bson import ObjectId

from dotenv import load_dotenv
import mcp.server.stdio
import mcp.types as types
from mcp.server import Server
from mcp.server.models import InitializationOptions
from pymongo import MongoClient
from pymongo.collection import Collection

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MONGODB_URI    = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME        = os.environ.get("MONGODB_DB_NAME", "docvoxia_healthcare")

# ── Shared client (lazy, module-level) ────────────────────────────────────────

_mongo_client: Optional[MongoClient] = None

def _db():
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = MongoClient(MONGODB_URI)
    return _mongo_client[DB_NAME]

def _col(name: str) -> Collection:
    return _db()[name]


# ── JSON serializer (handles ObjectId / datetime) ────────────────────────────

class _Encoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

def _json(obj: Any) -> str:
    return json.dumps(obj, cls=_Encoder, indent=2)


# ── MCP Server setup ──────────────────────────────────────────────────────────

server = Server("mongodb-healthcare-mcp")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="register_patient",
            description="Register a new patient in MongoDB.",
            inputSchema={
                "type": "object",
                "properties": {
                    "given_name":  {"type": "string"},
                    "family_name": {"type": "string"},
                    "birth_date":  {"type": "string", "description": "ISO date e.g. 1990-05-14"},
                    "gender":      {"type": "string", "enum": ["male","female","other","unknown"]},
                    "phone":       {"type": "string"},
                },
                "required": ["given_name","family_name","birth_date","gender"],
            },
        ),
        types.Tool(
            name="lookup_patient",
            description="Look up a patient by their MongoDB _id.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id": {"type": "string"},
                },
                "required": ["patient_id"],
            },
        ),
        types.Tool(
            name="get_patient_context",
            description=(
                "Fetch a complete patient medical context: demographics, conditions, "
                "medications, observations, allergies, and appointments."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id": {"type": "string"},
                },
                "required": ["patient_id"],
            },
        ),
        types.Tool(
            name="book_appointment",
            description="Create an appointment record for a patient.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id":    {"type": "string"},
                    "description":   {"type": "string"},
                    "start":         {"type": "string", "description": "ISO datetime"},
                    "end":           {"type": "string", "description": "ISO datetime"},
                    "practitioner_id": {"type": "string"},
                },
                "required": ["patient_id","description","start","end"],
            },
        ),
        types.Tool(
            name="write_visit_note",
            description="Persist a clinical visit note for a patient.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id": {"type": "string"},
                    "note_text":  {"type": "string"},
                },
                "required": ["patient_id","note_text"],
            },
        ),
        types.Tool(
            name="create_condition",
            description="Create a clinical condition record for a patient.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id":      {"type": "string"},
                    "condition_name":  {"type": "string"},
                    "status":          {"type": "string", "enum": ["active","resolved","inactive"]},
                    "onset_date":      {"type": "string"},
                    "note":            {"type": "string"},
                },
                "required": ["patient_id","condition_name"],
            },
        ),
        types.Tool(
            name="create_medication_request",
            description="Create a medication request / prescription record.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id":       {"type": "string"},
                    "medication_name":  {"type": "string"},
                    "dose_text":        {"type": "string"},
                    "frequency":        {"type": "string"},
                    "duration_days":    {"type": "integer"},
                    "prescriber_id":    {"type": "string"},
                },
                "required": ["patient_id","medication_name","dose_text","frequency"],
            },
        ),
        types.Tool(
            name="create_observation",
            description="Create a lab result or vital-sign observation for a patient.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id":        {"type": "string"},
                    "observation_name":  {"type": "string"},
                    "value":             {"type": "number"},
                    "unit":              {"type": "string"},
                    "loinc_code":        {"type": "string"},
                    "effective_date":    {"type": "string"},
                },
                "required": ["patient_id","observation_name","value","unit"],
            },
        ),
        types.Tool(
            name="create_care_plan",
            description="Create a care plan document for a patient.",
            inputSchema={
                "type": "object",
                "properties": {
                    "patient_id":   {"type": "string"},
                    "title":        {"type": "string"},
                    "description":  {"type": "string"},
                    "activities":   {"type": "array", "items": {"type": "object"}},
                    "period_start": {"type": "string"},
                    "period_end":   {"type": "string"},
                    "author_id":    {"type": "string"},
                },
                "required": ["patient_id","title","description","activities"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(
    name: str,
    arguments: dict[str, Any],
) -> list[types.TextContent]:

    result: Any

    if name == "register_patient":
        doc = {
            "resourceType": "Patient",
            "name": [{
                "use": "official",
                "given": [arguments["given_name"]],
                "family": arguments["family_name"],
            }],
            "birthDate": arguments["birth_date"],
            "gender":    arguments["gender"],
            "createdAt": datetime.now(timezone.utc),
        }
        if arguments.get("phone"):
            doc["telecom"] = [{"system": "phone", "value": arguments["phone"], "use": "mobile"}]
        inserted = _col("patients").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    elif name == "lookup_patient":
        pid = arguments["patient_id"]
        doc = _col("patients").find_one({"_id": ObjectId(pid)})
        result = doc if doc else {"error": f"Patient {pid} not found"}

    elif name == "get_patient_context":
        pid = arguments["patient_id"]
        oid = ObjectId(pid)
        patient = _col("patients").find_one({"_id": oid})
        if not patient:
            result = {"error": f"Patient {pid} not found"}
        else:
            result = {
                "patient":      patient,
                "conditions":   list(_col("conditions").find({"patient_id": pid})),
                "medications":  list(_col("medication_requests").find({"patient_id": pid})),
                "observations": list(_col("observations").find({"patient_id": pid})),
                "allergies":    list(_col("allergies").find({"patient_id": pid})),
                "appointments": list(_col("appointments").find({"patient_id": pid})),
                "notes":        list(_col("visit_notes").find({"patient_id": pid})),
            }

    elif name == "book_appointment":
        doc = {
            "resourceType":   "Appointment",
            "patient_id":     arguments["patient_id"],
            "status":         "booked",
            "description":    arguments["description"],
            "start":          arguments["start"],
            "end":            arguments["end"],
            "createdAt":      datetime.now(timezone.utc),
        }
        if arguments.get("practitioner_id"):
            doc["practitioner_id"] = arguments["practitioner_id"]
        inserted = _col("appointments").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    elif name == "write_visit_note":
        doc = {
            "resourceType": "DocumentReference",
            "patient_id":   arguments["patient_id"],
            "note_text":    arguments["note_text"],
            "type":         "Progress Note",
            "createdAt":    datetime.now(timezone.utc),
        }
        inserted = _col("visit_notes").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    elif name == "create_condition":
        doc = {
            "resourceType":  "Condition",
            "patient_id":    arguments["patient_id"],
            "name":          arguments["condition_name"],
            "status":        arguments.get("status", "active"),
            "createdAt":     datetime.now(timezone.utc),
        }
        if arguments.get("onset_date"):
            doc["onsetDate"] = arguments["onset_date"]
        if arguments.get("note"):
            doc["note"] = arguments["note"]
        inserted = _col("conditions").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    elif name == "create_medication_request":
        doc = {
            "resourceType":    "MedicationRequest",
            "patient_id":      arguments["patient_id"],
            "medicationName":  arguments["medication_name"],
            "doseText":        arguments["dose_text"],
            "frequency":       arguments["frequency"],
            "status":          "active",
            "createdAt":       datetime.now(timezone.utc),
        }
        if arguments.get("duration_days"):
            doc["durationDays"] = arguments["duration_days"]
        if arguments.get("prescriber_id"):
            doc["prescriberId"] = arguments["prescriber_id"]
        inserted = _col("medication_requests").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    elif name == "create_observation":
        doc = {
            "resourceType":    "Observation",
            "patient_id":      arguments["patient_id"],
            "name":            arguments["observation_name"],
            "value":           arguments["value"],
            "unit":            arguments["unit"],
            "status":          "final",
            "createdAt":       datetime.now(timezone.utc),
        }
        if arguments.get("loinc_code"):
            doc["loincCode"] = arguments["loinc_code"]
        if arguments.get("effective_date"):
            doc["effectiveDate"] = arguments["effective_date"]
        inserted = _col("observations").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    elif name == "create_care_plan":
        doc = {
            "resourceType": "CarePlan",
            "patient_id":   arguments["patient_id"],
            "title":        arguments["title"],
            "description":  arguments["description"],
            "activities":   arguments.get("activities", []),
            "status":       "active",
            "periodStart":  arguments.get("period_start", datetime.now(timezone.utc).date().isoformat()),
            "createdAt":    datetime.now(timezone.utc),
        }
        if arguments.get("period_end"):
            doc["periodEnd"] = arguments["period_end"]
        if arguments.get("author_id"):
            doc["authorId"] = arguments["author_id"]
        inserted = _col("care_plans").insert_one(doc)
        doc["_id"] = inserted.inserted_id
        result = doc

    else:
        result = {"error": f"Unknown tool: {name}"}

    return [types.TextContent(type="text", text=_json(result))]


# ── Entry point ────────────────────────────────────────────────────────────────

async def main():
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="mongodb-healthcare-mcp",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=None,
                    experimental_capabilities={},
                ),
            ),
        )

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())