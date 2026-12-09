import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .input import Input


class Request(BaseModel):
    """A single model call: the input and the settings that control generation.

    Attributes:
        request_id: Unique ID used to match a `Response` to this request.
        model: Provider model name, for example ``"gpt-4o-mini"``.
        prompt: Input sent to the model.
        output_schema: Optional Pydantic model class the output should conform to.
        metadata: LangTest-only data, never sent to the provider.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(default_factory=lambda: uuid.uuid4().urn)
    model: str
    prompt: Input
    output_schema: type[BaseModel] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
