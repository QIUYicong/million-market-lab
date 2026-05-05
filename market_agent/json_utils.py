"""Utilities for extracting JSON payloads from mixed LLM text."""
from __future__ import annotations

import json
from typing import Iterable, Any


def extract_first_json_object(
    raw: str,
    required_keys: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    """Find and parse the first valid JSON object in a string."""
    if not raw:
        return None
    must_have = tuple(required_keys or ())
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw[idx:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if must_have and not any(k in obj for k in must_have):
            continue
        return obj
    return None

