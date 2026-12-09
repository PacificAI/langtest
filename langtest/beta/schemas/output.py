from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, Union

from pydantic import Discriminator, Field, Tag

from .content import SchemaBase
from .discriminator import item_tag
from .message import Message
from .tool import (
    ToolCall,
    ToolResult,
)


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALL = "tool_call"
    CONTENT_FILTER = "content_filter"
    MAX_TOKENS = "max_tokens"
    ERROR = "error"
    OTHER = "other"


class ReasoningItem(SchemaBase):
    """
    Reasoning metadata/item.

    The actual reasoning content should remain opaque unless the provider
    explicitly exposes it.
    """

    type: Literal["reasoning"] = "reasoning"

    id: str | None = None

    summary: list[str] = Field(default_factory=list)

    encrypted_content: str | None = None


class UnknownOutputItem(SchemaBase):
    """
    Escape hatch for provider-specific output items.
    """

    type: str

    raw: dict[str, Any] = Field(default_factory=dict)


_OUTPUT_KINDS = frozenset({"message", "tool_call", "tool_result", "reasoning"})

OutputItem = Annotated[
    Union[
        Annotated[Message, Tag("message")],
        Annotated[ToolCall, Tag("tool_call")],
        Annotated[ToolResult, Tag("tool_result")],
        Annotated[ReasoningItem, Tag("reasoning")],
        Annotated[UnknownOutputItem, Tag("unknown")],
    ],
    Discriminator(item_tag(_OUTPUT_KINDS)),
]


class Output(SchemaBase):
    """
    Canonical model output.

    `items` is the authoritative representation.
    """

    items: list[OutputItem] = Field(default_factory=list)

    model: str | None = None

    finish_reason: FinishReason | str | None = None

    # Original provider response.
    raw: Any = None
