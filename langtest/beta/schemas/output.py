from __future__ import annotations

from enum import Enum
from typing import Any, Union

from pydantic import Field, model_validator

from .content import SchemaBase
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

    type: str = "reasoning"

    id: str | None = None

    summary: list[str] = Field(default_factory=list)

    encrypted_content: str | None = None


class UnknownOutputItem(SchemaBase):
    """
    Escape hatch for provider-specific output items.
    """

    type: str

    raw: dict[str, Any] = Field(default_factory=dict)


OutputItem = Union[
    Message,
    ToolCall,
    ToolResult,
    ReasoningItem,
    UnknownOutputItem,
]


class Output(SchemaBase):
    """
    Canonical model output.

    `items` is the authoritative representation.

    `text` is a convenience projection and should not be treated
    as the complete response.
    """

    items: list[OutputItem] = Field(default_factory=list)

    text: str | None = None

    model: str | None = None

    finish_reason: FinishReason | str | None = None

    # Original provider response.
    raw: Any = None

    @model_validator(mode="after")
    def validate(self) -> "Output":

        if self.text is None and not self.items:
            raise ValueError("Output requires either `text` or `items`.")

        if self.text is not None and self.items:
            raise ValueError("Output cannot contain both `text` and `items`.")

        return self
