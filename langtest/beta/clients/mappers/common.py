"""Helpers shared by the OpenAI wire-format mappers."""

from __future__ import annotations

import json
from typing import Any

from langtest.beta.schemas import ImageContent, Message, TextContent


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


def image_source(part: ImageContent) -> Any:
    """Return the image URL, or a base64 data URL for inline image data."""
    if part.data is None:
        return part.image_url

    return f"data:{part.media_type};base64,{part.data}"


def text_projection(items: list[Any]) -> str | None:
    """Join the text parts of all assistant messages, or None if there are none."""
    chunks = [
        content.text
        for item in items
        if isinstance(item, Message) and isinstance(item.content, list)
        for content in item.content
        if isinstance(content, TextContent)
    ]
    return "".join(chunks) if chunks else None
