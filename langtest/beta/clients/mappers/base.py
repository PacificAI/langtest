from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

RequestType = TypeVar("RequestType")
PayloadType = TypeVar("PayloadType")
ResponseType = TypeVar("ResponseType")
OutputType = TypeVar("OutputType")


class Mapper(ABC, Generic[RequestType, PayloadType, ResponseType, OutputType]):
    """Converts between canonical schemas and one provider wire format."""

    @abstractmethod
    def build_request_kwargs(
        self, request: RequestType, model_parameters: dict[str, Any]
    ) -> PayloadType:
        """Build provider request kwargs from a canonical request."""

    @abstractmethod
    def to_output(self, response: ResponseType) -> OutputType:
        """Convert a provider response into the canonical output."""
