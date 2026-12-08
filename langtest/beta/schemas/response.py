from typing import Any

from pydantic import BaseModel
from langtest.beta.schemas.output import Output


class Response(BaseModel):
    """The result of a `Request`, matched to it by `request_id`.

    Attributes:
        request_id: ID of the `Request` this response answers.
        output: Decoded model output, keyed by field name.
    """

    request_id: str
    output: Output | dict[str, Any]
