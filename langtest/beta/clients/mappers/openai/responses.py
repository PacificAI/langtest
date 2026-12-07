"""Map canonical beta schemas to and from OpenAI Responses API payloads.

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
    ReasoningItem,
    RefusalContent,
    Request,
    TextContent,
    ToolCall,
    ToolResult,
    UnknownOutputItem,
)
from langtest.beta.schemas.input import UnknownInputItem

ResponsesRequestPayload = dict[str, Any]
ResponsesReply = dict[str, Any]

_KNOWN_OUTPUT_PARTS = ("output_text", "refusal")


def _build_request_kwargs(
    request: Request, model_parameters: dict[str, Any]
) -> ResponsesRequestPayload:
    """Build keyword arguments for `responses.create` from a `Request`.

    Args:
        request: The canonical request to convert.

    Returns:
        Keyword arguments ready to pass to the SDK call.
    """
    kwargs: dict[str, Any] = {
        "model": request.model,
        "input": _input_to_wire(request.prompt),
        **model_parameters,
    }

    if request.output_schema is not None:
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": request.output_schema.__name__,
                "schema": request.output_schema.model_json_schema(),
            }
        }

    return kwargs


def _to_output(raw: ResponsesReply) -> Output:
    """Convert a Responses API response dict into a canonical `Output`.

    Args:
        raw: The response serialised with `model_dump()`.

    Returns:
        The canonical output, with the original payload kept in `raw`.
    """
    items = [_output_item_from_wire(entry) for entry in raw.get("output", [])]

    return Output(
        items=items,
        text=text_projection(items),
        response_id=raw.get("id"),
        model=raw.get("model"),
        provider="openai",
        finish_reason=_finish_reason(raw, items),
        usage=raw.get("usage"),
        raw=raw,
    )


def _input_to_wire(prompt: Input) -> str | list[dict[str, Any]]:
    if prompt.text is not None:
        return prompt.text

    return [_input_item_to_wire(item) for item in prompt.items]


def _input_item_to_wire(item: Any) -> dict[str, Any]:
    if isinstance(item, Message):
        return {
            "role": item.role.value,
            "content": _message_content_to_wire(item.content),
        }

    if isinstance(item, ToolCall):
        return {
            "type": "function_call",
            "call_id": item.id,
            "name": item.name,
            "arguments": json.dumps(item.arguments),
        }

    if isinstance(item, ToolResult):
        return {
            "type": "function_call_output",
            "call_id": item.tool_call_id,
            "output": stringify(item.output),
        }

    if isinstance(item, UnknownInputItem):
        return {"type": item.type, **item.raw}

    raise TypeError(f"Unsupported input item: {type(item).__name__}")


def _message_content_to_wire(content: Any) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content

    return [_content_part_to_wire(part) for part in content]


def _content_part_to_wire(part: Any) -> dict[str, Any]:
    if isinstance(part, TextContent):
        return {"type": "input_text", "text": part.text}

    if isinstance(part, ImageContent):
        return {
            "type": "input_image",
            "image_url": image_source(part),
            "detail": part.detail or "auto",
        }

    raise NotImplementedError(
        f"Content type {type(part).__name__} is not mapped for OpenAI yet."
    )


def _output_item_from_wire(entry: dict[str, Any]) -> Any:
    kind = entry.get("type")

    if kind == "message":
        parts = [
            _output_part_from_wire(part)
            for part in entry.get("content", [])
            if part.get("type") in _KNOWN_OUTPUT_PARTS
        ]
        return Message(role=entry["role"], content=parts, id=entry.get("id"))

    if kind == "function_call":
        arguments = parse_arguments(entry.get("arguments"))
        if arguments is None:
            return UnknownOutputItem(type=kind, raw=entry)

        return ToolCall(id=entry["call_id"], name=entry["name"], arguments=arguments)

    if kind == "reasoning":
        return ReasoningItem(
            id=entry.get("id"),
            summary=[part.get("text", "") for part in entry.get("summary", [])],
            encrypted_content=entry.get("encrypted_content"),
        )

    return UnknownOutputItem(type=kind or "unknown", raw=entry)


def _output_part_from_wire(part: dict[str, Any]) -> TextContent | RefusalContent:
    if part["type"] == "output_text":
        return TextContent(text=part["text"])

    return RefusalContent(refusal=part["refusal"])


def _finish_reason(raw: dict[str, Any], items: list[Any]) -> FinishReason:
    if any(isinstance(item, ToolCall) for item in items):
        return FinishReason.TOOL_CALL

    status = raw.get("status")

    if status == "failed":
        return FinishReason.ERROR

    if status == "incomplete":
        reason = (raw.get("incomplete_details") or {}).get("reason")
        if reason == "max_output_tokens":
            return FinishReason.LENGTH
        return FinishReason.CONTENT_FILTER

    return FinishReason.STOP


class ResponsesMapper(Mapper[Request, ResponsesRequestPayload, ResponsesReply, Output]):
    """Maps canonical requests to Responses API kwargs and replies to `Output`."""

    def build_request_kwargs(
        self, request: Request, model_parameters: dict[str, Any]
    ) -> ResponsesRequestPayload:
        return _build_request_kwargs(request, model_parameters)

    def to_output(self, response: ResponsesReply) -> Output:
        return _to_output(response)
