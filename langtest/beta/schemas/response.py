from typing import Any

from pydantic import BaseModel, ConfigDict
from langtest.beta.schemas.output import Output


class Response(BaseModel):
    """The result of a `Request`, matched to it by `request_id`.

    Attributes:
        request_id: ID of the `Request` this response answers.
        output: Model output as a canonical `Output`.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str
    output: Output | dict[str, Any]
