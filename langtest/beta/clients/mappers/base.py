from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

InputType = TypeVar("InputType")
PayloadType = TypeVar("PayloadType")
ResponseType = TypeVar("ResponseType")
OutputType = TypeVar("OutputType")


class Mapper(ABC, Generic[InputType, PayloadType, ResponseType, OutputType]):
    """Converts between canonical schemas and one provider wire format."""

    @abstractmethod
    def build_request_kwargs(
        self,
        prompt: InputType,
        model: str,
        output_schema: type[BaseModel] | None,
        model_parameters: dict[str, Any],
    ) -> PayloadType:
        """Build provider request kwargs from a prompt and request settings."""

    @abstractmethod
    def to_output(self, response: ResponseType) -> OutputType:
        """Convert a provider response into the canonical output."""
