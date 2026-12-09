from __future__ import annotations

import json
from typing import Any

from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel

from langtest.beta.clients.mappers.base import Mapper
from langtest.beta.clients.mappers.common import (
    image_source,
    merge_parameters,
    parse_arguments,
    stringify,
)
from langtest.beta.schemas import (
    FinishReason,
    ImageContent,
    Input,
    Message,
    Output,
    OutputItem,
    RefusalContent,
    TextContent,
    ToolCall,
    ToolResult,
    UnknownOutputItem,
)
from langtest.beta.schemas.content import Content
from langtest.beta.schemas.input import InputItem, UnknownInputItem

ChatRequestPayload = dict[str, Any]
ChatReply = ChatCompletion


class ChatMapper(Mapper[Input, ChatRequestPayload, ChatReply, Output]):
    """Maps canonical requests to Chat Completions kwargs and replies to `Output`."""

    _FINISH_REASONS = {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "tool_calls": FinishReason.TOOL_CALL,
        "function_call": FinishReason.TOOL_CALL,
        "content_filter": FinishReason.CONTENT_FILTER,
    }

    def build_request_kwargs(
        self,
        prompt: Input,
        model: str,
        output_schema: type[BaseModel] | None,
        model_parameters: dict[str, Any],
    ) -> ChatRequestPayload:
        kwargs: ChatRequestPayload = {
            "model": model,
            "messages": self._input_to_messages(prompt),
        }

        if output_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_schema.__name__,
                    "schema": output_schema.model_json_schema(),
                },
            }

        return merge_parameters(kwargs, model_parameters)

    def to_output(self, response: ChatReply) -> Output:
        if not response.choices:
            raise ValueError("Chat completion returned no choices.")

        choice = response.choices[0]
        items = self._message_to_items(choice.message)

        return Output(
            items=items,
            model=response.model,
            finish_reason=self._finish_reason(choice.finish_reason, items),
            raw=response.model_dump(),
        )

    def _input_to_messages(self, prompt: Input) -> list[dict[str, Any]]:
        if prompt.text is not None:
            return [{"role": "user", "content": prompt.text}]

        messages: list[dict[str, Any]] = []
        for item in prompt.items:
            self._append_input_item(messages, item)

        return messages

    def _append_input_item(self, messages: list[dict[str, Any]], item: InputItem) -> None:
        if isinstance(item, Message):
            messages.append(
                {
                    "role": item.role.value,
                    "content": self._content_to_wire(item.content),
                }
            )
        elif isinstance(item, ToolCall):
            self._append_tool_call(messages, item)
        elif isinstance(item, ToolResult):
            # Chat Completions has no error flag, so `is_error` is not sent.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": stringify(item.output),
                }
            )
        elif isinstance(item, UnknownInputItem):
            messages.append(dict(item.raw))
        else:
            raise TypeError(f"Unsupported input item: {type(item).__name__}")

    def _append_tool_call(self, messages: list[dict[str, Any]], call: ToolCall) -> None:
        # Chat Completions attaches tool calls to the assistant message that made them.
        entry = {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
        }

        if messages and messages[-1].get("role") == "assistant":
            messages[-1].setdefault("tool_calls", []).append(entry)
        else:
            messages.append({"role": "assistant", "content": None, "tool_calls": [entry]})

    def _content_to_wire(
        self, content: str | list[Content]
    ) -> str | list[dict[str, Any]]:
        if isinstance(content, str):
            return content

        return [self._content_part_to_wire(part) for part in content]

    def _content_part_to_wire(self, part: Content) -> dict[str, Any]:
        if isinstance(part, TextContent):
            return {"type": "text", "text": part.text}

        if isinstance(part, ImageContent):
            return {
                "type": "image_url",
                "image_url": {
                    "url": image_source(part),
                    "detail": part.detail or "auto",
                },
            }

        raise NotImplementedError(
            f"Content type {type(part).__name__} is not mapped for OpenAI Chat yet."
        )

    def _message_to_items(self, message: ChatCompletionMessage) -> list[OutputItem]:
        items: list[OutputItem] = []

        parts: list[TextContent | RefusalContent] = []
        if message.content:
            parts.append(TextContent(text=message.content))
        if message.refusal:
            parts.append(RefusalContent(refusal=message.refusal))
        if parts:
            items.append(Message(role=message.role, content=parts))

        for call in message.tool_calls or []:
            if not isinstance(call, ChatCompletionMessageFunctionToolCall):
                items.append(UnknownOutputItem(type=call.type, raw=call.model_dump()))
                continue

            arguments = parse_arguments(call.function.arguments)
            if arguments is None:
                items.append(
                    UnknownOutputItem(type="function_call", raw=call.model_dump())
                )
            else:
                items.append(
                    ToolCall(id=call.id, name=call.function.name, arguments=arguments)
                )

        return items

    def _finish_reason(self, reason: str | None, items: list[OutputItem]) -> FinishReason:
        if any(isinstance(item, ToolCall) for item in items):
            return FinishReason.TOOL_CALL

        return self._FINISH_REASONS.get(reason or "", FinishReason.OTHER)
