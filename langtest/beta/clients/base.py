from abc import ABC, abstractmethod
from typing import Any, Generic

from langtest.beta.clients.mappers.base import Mapper, PayloadType, ResponseType
from langtest.beta.schemas import Input, Output, Request, Response

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


class BaseClient(ABC, Generic[PayloadType, ResponseType]):
    """Base class for model provider clients.

    Type Parameters:
        PayloadType: Payload type accepted by the provider SDK.
        ResponseType: Raw reply type returned by the provider SDK.
    """

    def __init__(self, mapper: Mapper[Input, PayloadType, ResponseType, Output]) -> None:
        self.mapper = mapper

    @abstractmethod
    def send(self, payload: PayloadType) -> ResponseType:
        """Send a provider payload and return the raw reply.

        Args:
            payload: Payload produced by `Mapper.build_request_kwargs`.

        Returns:
            The provider's raw reply.
        """
        ...

    def generate(self, request: Request, **model_parameters: Any) -> Response:
        """Run one request end to end.

        Args:
            request: The request to run.
            **model_parameters: Provider settings such as temperature.

        Returns:
            The canonical response, matched to `request` by `request_id`.
        """
        payload = self.mapper.build_request_kwargs(
            request.prompt, request.model, request.output_schema, model_parameters
        )
        output = self.mapper.to_output(self.send(payload))
        return Response(request_id=request.request_id, output=output)
