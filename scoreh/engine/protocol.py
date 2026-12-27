"""Line protocol between server and engine subprocess (the reference engine P0.1/P0.2).

Text lines, one message per line:
  engine -> server:  READY <json caps>          once, after model load
                     T <token_id>               one generated token
                     DONE <json stats>          generation finished
                     ERROR <message>            failure (never silent — P0.3)
                     PONG                       heartbeat reply
  server -> engine:  GEN <json request>         generate
                     STOP                       cancel in-flight generation
                     PING                       heartbeat
"""
from __future__ import annotations

import json
from typing import Any


def ready(caps: dict[str, Any]) -> str:
    return "READY " + json.dumps(caps, separators=(",", ":"))


def tok(token_id: int) -> str:
    return f"T {token_id}"


def done(stats: dict[str, Any]) -> str:
    return "DONE " + json.dumps(stats, separators=(",", ":"))


def error(message: str) -> str:
    return "ERROR " + message.replace("\n", " ")


def parse(line: str) -> tuple[str, Any]:
    """Split one protocol line into (kind, payload). payload = parsed json or str."""
    line = line.strip()
    if not line:
        return ("", None)
    kind, _, rest = line.partition(" ")
    if kind in ("GEN", "READY", "DONE") and rest:
        try:
            return (kind, json.loads(rest))
        except json.JSONDecodeError:
            return (kind, rest)
    if kind == "T" and rest:
        return (kind, int(rest))
    return (kind, rest)