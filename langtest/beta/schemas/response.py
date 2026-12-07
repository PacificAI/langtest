from typing import Any

from pydantic import BaseModel, Field
from uuid import uuid4


class Response(BaseModel):
    """The result of a `Request`, matched to it by `request_id`.

    Attributes:
        request_id: ID of the `Request` this response answers.
        output: Decoded model output, keyed by field name.
    """

    request_id: str = Field(default_factory=lambda: uuid4().urn)
    output: dict[str, Any]
