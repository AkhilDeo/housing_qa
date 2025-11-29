"""OpenAI API utilities for HousingQA."""

from __future__ import annotations

import json
import random
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .config import NON_TEMPERATURE_PREFIXES


def model_supports_temperature(model: str) -> bool:
    return not any(model.lower().startswith(prefix) for prefix in NON_TEMPERATURE_PREFIXES)


def temperature_kwargs(model: str, value: float) -> Dict[str, float]:
    if value is None or not model_supports_temperature(model):
        return {}
    return {"temperature": value}


def reasoning_kwargs(effort: str) -> Dict[str, Dict[str, str]]:
    if effort == "none":
        return {}
    return {"reasoning": {"effort": effort}}


def _extract_output_chunks(response: Any) -> Optional[List[Dict[str, Any]]]:
    if hasattr(response, "output"):
        return getattr(response, "output")
    if isinstance(response, dict):
        return response.get("output")
    return None


def _get_value(payload: Any, key: str, default: Any = None) -> Any:
    if isinstance(payload, dict):
        return payload.get(key, default)
    return getattr(payload, key, default)


def _response_to_jsonable(response: Any) -> Optional[Dict[str, Any]]:
    if isinstance(response, dict):
        return response
    if response is None:
        return None
    for attr in ("model_dump", "dict", "to_dict"):
        method = getattr(response, attr, None)
        if callable(method):
            try:
                data = method()
            except TypeError:
                continue
            if isinstance(data, dict):
                return data
    json_method = getattr(response, "model_dump_json", None)
    if callable(json_method):
        try:
            return json.loads(json_method())
        except (TypeError, ValueError):
            return None
    return None


def _responses_create_with_retries(client: OpenAI, max_attempts: int = 3, **kwargs):
    """Call client.responses.create with exponential backoff and jitter."""
    attempt = 0
    delay = 1.0
    last_exc: Optional[BaseException] = None
    while attempt < max_attempts:
        attempt += 1
        try:
            return client.responses.create(**kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            time.sleep(delay + random.uniform(0, 0.5))
            delay = min(delay * 2, 8.0)
    assert last_exc is not None
    raise last_exc


def collect_text(response: Any) -> str:
    chunks = _extract_output_chunks(response)
    if not chunks:
        return ""
    fragments: List[str] = []
    for chunk in chunks:
        contents = _get_value(chunk, "content", [])
        if not contents:
            continue
        for part in contents:
            if _get_value(part, "type") not in {"text", "output_text"}:
                continue
            text_value = _get_value(part, "text", "")
            if text_value:
                fragments.append(str(text_value))
    return "\n".join(fragments).strip()
