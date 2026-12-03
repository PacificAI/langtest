from __future__ import annotations

from typing import Any, Literal

from .content import SchemaBase


class ToolCall(SchemaBase):
    """A tool invocation requested by the model."""

    type: Literal["tool_call"] = "tool_call"

    id: str

    name: str

    arguments: dict[str, Any] = {}


class ToolResult(SchemaBase):
    """The result of a `ToolCall`, supplied back to the model."""

    type: Literal["tool_result"] = "tool_result"

    tool_call_id: str

    output: Any = None

    is_error: bool = False
