"""Helpers shared by the OpenAI wire-format mappers."""

from __future__ import annotations

import json
from typing import Any

from langtest.beta.schemas import ImageContent


def stringify(value: Any) -> str:
    """Return `value` as a string, JSON-encoding non-string values."""
    if isinstance(value, str):
        return value

    return json.dumps(value, default=str)


def parse_arguments(raw: str | None) -> dict[str, Any] | None:
    """Parse tool-call arguments, returning None if they are not a JSON object."""
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, dict) else None


def merge_parameters(
    base: dict[str, Any], model_parameters: dict[str, Any]
) -> dict[str, Any]:
    """Merge caller settings into `base`, refusing keys that `base` already sets."""
    clashes = sorted(base.keys() & model_parameters.keys())
    if clashes:
        raise ValueError(
            f"model_parameters cannot override {clashes}; set them on Request instead."
        )

    return {**base, **model_parameters}


def image_source(part: ImageContent) -> Any:
    """Return the image URL, or a base64 data URL for inline image data."""
    if part.data is None:
        return part.image_url

    return f"data:{part.media_type};base64,{part.data}"
