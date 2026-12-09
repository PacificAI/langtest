from __future__ import annotations

import json
from typing import Any, Literal, cast

from openai.types.responses import (
    EasyInputMessageParam,
    Response,
    ResponseFormatTextJSONSchemaConfigParam,
    ResponseFunctionToolCall,
    ResponseFunctionToolCallParam,
    ResponseInputImageParam,
    ResponseInputItemParam,
    ResponseInputMessageContentListParam,
    ResponseInputParam,
    ResponseInputTextParam,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseTextConfigParam,
)
from openai.types.responses.response_input_param import FunctionCallOutput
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
    InputItem,
    Message,
    Output,
    OutputItem,
    ReasoningItem,
    RefusalContent,
    TextContent,
    ToolCall,
    ToolResult,
    UnknownOutputItem,
)
from langtest.beta.schemas.content import Content
from langtest.beta.schemas.input import UnknownInputItem

ResponsesRequestPayload = dict[str, Any]
ResponsesReply = Response

_EasyRole = Literal["user", "assistant", "system", "developer"]


class ResponsesMapper(Mapper[Input, ResponsesRequestPayload, ResponsesReply, Output]):
    """Maps canonical requests to Responses API kwargs and replies to `Output`."""

    def build_request_kwargs(
        self,
        prompt: Input,
        model: str,
        output_schema: type[BaseModel] | None,
        model_parameters: dict[str, Any],
    ) -> ResponsesRequestPayload:
        kwargs: ResponsesRequestPayload = {
            "model": model,
            "input": self._input_to_wire(prompt),
        }

        if output_schema is not None:
            text: ResponseTextConfigParam = {
                "format": ResponseFormatTextJSONSchemaConfigParam(
                    type="json_schema",
                    name=output_schema.__name__,
                    schema=output_schema.model_json_schema(),
                )
            }
            kwargs["text"] = text

        return merge_parameters(kwargs, model_parameters)

    def to_output(self, response: ResponsesReply) -> Output:
        items = [self._output_item(entry) for entry in response.output]

        return Output(
            items=items,
            model=response.model,
            finish_reason=self._finish_reason(response, items),
            raw=response.model_dump(),
        )

    def _input_to_wire(self, prompt: Input) -> str | ResponseInputParam:
        if prompt.text is not None:
            return prompt.text

        return [self._input_item_to_wire(item) for item in prompt.items]

    def _input_item_to_wire(self, item: InputItem) -> ResponseInputItemParam:
        if isinstance(item, Message):
            return EasyInputMessageParam(
                role=cast(_EasyRole, item.role.value),
                content=self._message_content_to_wire(item.content),
            )

        if isinstance(item, ToolCall):
            return ResponseFunctionToolCallParam(
                type="function_call",
                call_id=item.id,
                name=item.name,
                arguments=json.dumps(item.arguments),
            )

        if isinstance(item, ToolResult):
            return FunctionCallOutput(
                type="function_call_output",
                call_id=item.tool_call_id,
                output=stringify(item.output),
            )

        if isinstance(item, UnknownInputItem):
            return cast(ResponseInputItemParam, {"type": item.type, **item.raw})

        raise TypeError(f"Unsupported input item: {type(item).__name__}")

    def _message_content_to_wire(
        self, content: str | list[Content]
    ) -> str | ResponseInputMessageContentListParam:
        if isinstance(content, str):
            return content

        return [self._content_part_to_wire(part) for part in content]

    def _content_part_to_wire(
        self, part: Content
    ) -> ResponseInputTextParam | ResponseInputImageParam:
        if isinstance(part, TextContent):
            return ResponseInputTextParam(type="input_text", text=part.text)

        if isinstance(part, ImageContent):
            return ResponseInputImageParam(
                type="input_image",
                image_url=image_source(part),
                detail=part.detail or "auto",
            )

        raise NotImplementedError(
            f"Content type {type(part).__name__} is not mapped for OpenAI yet."
        )

    def _output_item(self, entry: ResponseOutputItem) -> OutputItem:
        if isinstance(entry, ResponseOutputMessage):
            parts: list[TextContent | RefusalContent] = [
                self._output_part(part)
                for part in entry.content
                if isinstance(part, (ResponseOutputText, ResponseOutputRefusal))
            ]
            return Message(role=entry.role, content=parts, id=entry.id)

        if isinstance(entry, ResponseFunctionToolCall):
            arguments = parse_arguments(entry.arguments)
            if arguments is None:
                return UnknownOutputItem(type=entry.type, raw=entry.model_dump())

            return ToolCall(id=entry.call_id, name=entry.name, arguments=arguments)

        if isinstance(entry, ResponseReasoningItem):
            return ReasoningItem(
                id=entry.id,
                summary=[part.text for part in entry.summary],
                encrypted_content=entry.encrypted_content,
            )

        return UnknownOutputItem(type=entry.type, raw=entry.model_dump())

    def _output_part(
        self, part: ResponseOutputText | ResponseOutputRefusal
    ) -> TextContent | RefusalContent:
        if isinstance(part, ResponseOutputText):
            return TextContent(text=part.text)

        return RefusalContent(refusal=part.refusal)

    def _finish_reason(
        self, response: ResponsesReply, items: list[OutputItem]
    ) -> FinishReason:
        if any(isinstance(item, ToolCall) for item in items):
            return FinishReason.TOOL_CALL

        if response.status == "failed":
            return FinishReason.ERROR

        if response.status == "incomplete":
            reason = response.incomplete_details and response.incomplete_details.reason
            if reason == "max_output_tokens":
                return FinishReason.LENGTH
            if reason == "content_filter":
                return FinishReason.CONTENT_FILTER
            return FinishReason.OTHER

        if response.status == "completed":
            return FinishReason.STOP

        return FinishReason.OTHER
