"""Map canonical beta schemas to and from OpenAI Chat Completions payloads.

The functions are pure: they take and return plain dicts, so they can be
tested without the OpenAI SDK or network access.
"""

from __future__ import annotations

import json
from typing import Any

from langtest.beta.clients.mappers.base import Mapper
from langtest.beta.clients.mappers.common import (
    image_source,
    parse_arguments,
    stringify,
    text_projection,
)
from langtest.beta.schemas import (
    FinishReason,
    ImageContent,
    Input,
    Message,
    Output,
    RefusalContent,
    Request,
    TextContent,
    ToolCall,
    ToolResult,
    UnknownOutputItem,
)
from langtest.beta.schemas.input import UnknownInputItem

ChatRequestPayload = dict[str, Any]
ChatReply = dict[str, Any]

_FINISH_REASONS = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALL,
    "function_call": FinishReason.TOOL_CALL,
    "content_filter": FinishReason.CONTENT_FILTER,
}


def _build_request_kwargs(
    request: Request, model_parameters: dict[str, Any]
) -> ChatRequestPayload:
    """Build keyword arguments for `chat.completions.create` from a `Request`.

    Args:
        request: The canonical request to convert.

    Returns:
        Keyword arguments ready to pass to the SDK call.
    """
    kwargs: dict[str, Any] = {
        "model": request.model,
        "messages": _input_to_messages(request.prompt),
        **model_parameters,
    }

    if request.output_schema is not None:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": request.output_schema.__name__,
                "schema": request.output_schema.model_json_schema(),
            },
        }

    return kwargs


def _to_output(raw: ChatReply) -> Output:
    """Convert a Chat Completions response dict into a canonical `Output`.

    Args:
        raw: The completion serialised with `model_dump()`.

    Returns:
        The canonical output, with the original payload kept in `raw`.
    """
    choices = raw.get("choices") or []
    choice = choices[0] if choices else {}
    items = _message_to_items(choice.get("message", {}))

    return Output(
        items=items,
        text=text_projection(items),
        response_id=raw.get("id"),
        model=raw.get("model"),
        provider="openai",
        finish_reason=_finish_reason(choice.get("finish_reason"), items),
        usage=raw.get("usage"),
        raw=raw,
    )


def _input_to_messages(prompt: Input) -> list[dict[str, Any]]:
    if prompt.text is not None:
        return [{"role": "user", "content": prompt.text}]

    messages: list[dict[str, Any]] = []
    for item in prompt.items:
        if isinstance(item, Message):
            messages.append(
                {"role": item.role.value, "content": _content_to_wire(item.content)}
            )
        elif isinstance(item, ToolCall):
            _append_tool_call(messages, item)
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

    return messages


def _append_tool_call(messages: list[dict[str, Any]], call: ToolCall) -> None:
    # Chat Completions attaches tool calls to the assistant message that made them.
    entry = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
    }

    if messages and messages[-1]["role"] == "assistant":
        messages[-1].setdefault("tool_calls", []).append(entry)
    else:
        messages.append({"role": "assistant", "content": None, "tool_calls": [entry]})


def _content_to_wire(content: Any) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content

    return [_content_part_to_wire(part) for part in content]


def _content_part_to_wire(part: Any) -> dict[str, Any]:
    if isinstance(part, TextContent):
        return {"type": "text", "text": part.text}

    if isinstance(part, ImageContent):
        return {
            "type": "image_url",
            "image_url": {"url": image_source(part), "detail": part.detail or "auto"},
        }

    raise NotImplementedError(
        f"Content type {type(part).__name__} is not mapped for OpenAI Chat yet."
    )


def _message_to_items(message: dict[str, Any]) -> list[Any]:
    items: list[Any] = []

    parts: list[TextContent | RefusalContent] = []
    if message.get("content"):
        parts.append(TextContent(text=message["content"]))
    if message.get("refusal"):
        parts.append(RefusalContent(refusal=message["refusal"]))
    if parts:
        items.append(Message(role=message.get("role", "assistant"), content=parts))

    for entry in message.get("tool_calls") or []:
        function = entry.get("function", {})
        arguments = parse_arguments(function.get("arguments"))
        if arguments is None:
            items.append(UnknownOutputItem(type="function_call", raw=entry))
        else:
            items.append(
                ToolCall(id=entry["id"], name=function["name"], arguments=arguments)
            )

    return items


def _finish_reason(reason: str | None, items: list[Any]) -> FinishReason:
    if any(isinstance(item, ToolCall) for item in items):
        return FinishReason.TOOL_CALL

    return _FINISH_REASONS.get(reason or "", FinishReason.ERROR)


class ChatMapper(Mapper[Request, ChatRequestPayload, ChatReply, Output]):
    """Maps canonical requests to Chat Completions kwargs and replies to `Output`."""

    def build_request_kwargs(
        self, request: Request, model_parameters: dict[str, Any]
    ) -> ChatRequestPayload:
        return _build_request_kwargs(request, model_parameters)

    def to_output(self, response: ChatReply) -> Output:
        return _to_output(response)
