from __future__ import annotations

from enum import Enum
from typing import Literal

from .content import Content
from .content import SchemaBase


class Role(str, Enum):
    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"


class Message(SchemaBase):
    """
    Canonical conversational message.

    Supports both simple text:

        Message(
            role="user",
            content="Hello",
        )

    and multimodal content:

        Message(
            role="user",
            content=[
                TextContent(...),
                ImageContent(...),
            ],
        )
    """

    type: Literal["message"] = "message"

    role: Role

    content: str | list[Content]

    name: str | None = None

    id: str | None = None
