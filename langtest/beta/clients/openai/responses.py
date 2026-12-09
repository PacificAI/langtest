import os

from openai import OpenAI

from langtest.beta.clients.base import DEFAULT_OPENAI_BASE_URL, BaseClient
from langtest.beta.clients.mappers.openai.responses import (
    ResponsesMapper,
    ResponsesReply,
    ResponsesRequestPayload,
)


class OpenAIResponses(BaseClient[ResponsesRequestPayload, ResponsesReply]):
    """Client for the OpenAI Responses API."""

    def __init__(
        self, base_url: str | None = None, api_key: str | None = None, **client_kwargs
    ) -> None:
        super().__init__(mapper=ResponsesMapper())
        self.client = OpenAI(
            base_url=base_url or DEFAULT_OPENAI_BASE_URL,
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            **client_kwargs,
        )

    def send(self, payload: ResponsesRequestPayload) -> ResponsesReply:
        response = self.client.responses.create(**payload)
        return response
