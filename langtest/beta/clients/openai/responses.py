import os

import openai

from langtest.beta.clients.base import BaseClient
from langtest.beta.clients.mappers.openai.responses import (
    ResponsesMapper,
    ResponsesReply,
    ResponsesRequestPayload,
)


class OpenAIResponses(BaseClient[ResponsesRequestPayload, ResponsesReply]):
    """Client for the OpenAI Responses API."""

    def __init__(
        self, base_url: str | None = None, api_key: str | None = None, *args, **kwargs
    ) -> None:
        super().__init__(mapper=ResponsesMapper())
        __api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = openai.Client(base_url=base_url, api_key=__api_key, *args, **kwargs)

    def send(self, payload: ResponsesRequestPayload) -> ResponsesReply:
        response = self.client.responses.create(**payload)
        return response
