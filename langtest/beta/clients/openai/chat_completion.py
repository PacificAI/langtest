import os

from openai import Client

from langtest.beta.clients.base import BaseClient
from langtest.beta.clients.mappers.openai.chat import (
    ChatMapper,
    ChatReply,
    ChatRequestPayload,
)


class OpenAIChatCompletion(BaseClient[ChatRequestPayload, ChatReply]):
    """Client for the OpenAI Chat Completions API."""

    def __init__(
        self, base_url: str = None, api_key: str = None, *args, **kwargs
    ) -> None:
        super().__init__(mapper=ChatMapper())
        __base_url = base_url or "https://api.openai.com/v1"
        __api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = Client(base_url=__base_url, api_key=__api_key, *args, **kwargs)

    def send(self, payload: ChatRequestPayload) -> ChatReply:
        completion = self.client.chat.completions.create(**payload)
        return completion
