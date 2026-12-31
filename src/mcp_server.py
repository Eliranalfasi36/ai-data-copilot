"""MCP server: lets Claude (or any MCP client) analyse a file without seeing its rows.

Run:  COPILOT_DATA_DIR=/path/to/csvs python -m src.mcp_server

The analyst, not the AI, sets the rules through the environment (comma-separated column names):
COPILOT_OUTCOME (what to explain), COPILOT_AFTER (recorded after it), COPILOT_HIDE (not for the AI).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from mcp.server import MCPServer

from .analyst import MAX_CLAIMS, NEXT_STEPS, ReportBlocked, parse_claims, publish
from .examine import examine
from .privacy import prepare

DATA_DIR = Path(os.environ.get("COPILOT_DATA_DIR", "examples")).resolve()
MAX_BYTES = 50 * 1024 * 1024

server = MCPServer("ai-data-copilot")
_sessions: dict[tuple, dict] = {}


def _columns(setting: str) -> list[str]:
    return [c.strip() for c in os.environ.get(f"COPILOT_{setting}", "").split(",") if c.strip()]


def _load(file: str) -> dict:
    path = (DATA_DIR / str(file)).resolve()
    if path.parent != DATA_DIR or path.suffix.lower() != ".csv" or not path.is_file():
        raise ValueError("file must be the name of a CSV inside the data folder")
    info = path.stat()
    if info.st_size > MAX_BYTES:
        raise ValueError("file is too large")
    key = (path, info.st_mtime_ns)
    if key not in _sessions:
        try:
            prep = prepare(pd.read_csv(path), _columns("OUTCOME") or None, _columns("HIDE"), _columns("AFTER"))
        except Exception as err:
            raise ValueError("the file could not be read as a table") from err
        prep.labels = {}  # the client is an AI: sentences must keep the codes too
        _sessions[key] = {"prep": prep, "results": []}
    return _sessions[key]


@server.tool()
def get_brief(file: str) -> dict:
    """Group averages for one CSV. Group labels are codes; rows are never returned."""
    session = _load(file)
    return {**session["prep"].brief, "warnings": session["prep"].warnings}


@server.tool()
def examine_claims(file: str, claims: list[dict]) -> dict:
    """Cross-examine up to 12 claims. Each needs metric, segment, group, direction (higher or
    lower), stated_effect (absolute gap in means) and causal (true or false). Earlier claims on
    the same file count towards the comparisons later claims are charged for."""
    session = _load(file)
    claims = claims if isinstance(claims, list) else []
    parsed = parse_claims({"claims": claims})
    out = []
    for claim in parsed:
        claim.id = f"C{len(session['results']) + 1}"
        family = session["prep"].brief["comparisons_shown"] + len(session["results"])
        result = examine(session["prep"], claim, family)
        session["results"].append(result)
        out.append(result.to_dict())
    return {"results": out, "ignored": len(claims) - len(parsed), "max_per_call": MAX_CLAIMS}


@server.tool()
def publish_report(file: str, items: list[dict]) -> str:
    """Build the report from examined claims, in order: [{"claim": "C1", "next_step": "monitor"}]."""
    try:
        return publish(items, _load(file)["results"])
    except ReportBlocked as err:
        return f"BLOCKED: {err}. Allowed next steps: {', '.join(NEXT_STEPS)}"


if __name__ == "__main__":
    server.run()
