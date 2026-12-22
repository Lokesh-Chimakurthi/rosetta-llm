"""Canonical request IR — model-agnostic representation of an LLM request."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from rosetta.config import Format
from rosetta.ir.errors import UntranslatableRequest


class CacheControl(BaseModel):
    """A prompt-cache breakpoint: the prefix ending at the marked item is cached.

    Anthropic's `cache_control` object, which LiteLLM- and OpenRouter-style
    Chat Completions upstreams accept too. Keys beyond `type` (`ttl`, and any
    added later) are kept verbatim.
    """

    model_config = ConfigDict(extra="allow", frozen=True)
    type: str

    @classmethod
    def from_wire(cls, value: object) -> CacheControl | None:
        """Parse a wire `cache_control` value; absent or null means no breakpoint.

        Raises:
            UntranslatableRequest: the value is not a JSON object.
            pydantic.ValidationError: the object has no string `type`.
        """
        if value is None:
            return None
        if not isinstance(value, dict):
            raise UntranslatableRequest(
                'cache_control must be an object such as {"type": "ephemeral"}'
            )
        return cls.model_validate(value)

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump()


class _Cacheable(BaseModel):
    cache_control: CacheControl | None = None


class TextPart(_Cacheable):
    type: Literal["text"] = "text"
    text: str


class Base64Source(BaseModel):
    type: Literal["base64"] = "base64"
    media_type: str
    data: str


class UrlSource(BaseModel):
    type: Literal["url"] = "url"
    url: str


class FileSource(BaseModel):
    """A file uploaded to one vendor's Files API; the id means nothing to another's."""

    type: Literal["file"] = "file"
    file_id: str
    origin: Format


class TextSource(BaseModel):
    type: Literal["text"] = "text"
    text: str


type MediaSource = Annotated[
    Base64Source | UrlSource | FileSource | TextSource, Field(discriminator="type")
]


class ImagePart(_Cacheable):
    type: Literal["image"] = "image"
    source: MediaSource
    # OpenAI's resolution hint; Anthropic has none.
    detail: str | None = None


class DocumentPart(_Cacheable):
    type: Literal["document"] = "document"
    source: MediaSource
    filename: str | None = None
    title: str | None = None


class ToolCallPart(_Cacheable):
    type: Literal["tool_call"] = "tool_call"
    call_id: str
    name: str
    # Always a JSON-serialized string; codecs convert to/from object on the wire.
    arguments_json_text: str = "{}"


class ToolResultPart(_Cacheable):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    content_parts: list[ContentPart] = Field(default_factory=list)
    is_error: bool = False


class ReasoningPart(_Cacheable):
    """A model's reasoning; `codecs.reasoning_carrier` reads and writes every wire form of it."""

    type: Literal["reasoning"] = "reasoning"
    # The API that made it, the only one that accepts it back.
    origin: Format
    kind: Literal["thinking", "redacted", "summary", "compaction"]
    text: str = ""
    # Anthropic: a thinking block's signature, or a redacted block's `data`.
    signature: str | None = None
    # Responses: the item's `encrypted_content` and `id`.
    encrypted_content: str | None = None
    reasoning_id: str | None = None


class RefusalPart(_Cacheable):
    type: Literal["refusal"] = "refusal"
    text: str


class OpaquePart(_Cacheable):
    """Content only its own format defines (server-tool blocks, audio…).

    Requests to another format carry a short text in its place
    (`codecs.content.omitted`); responses leave it out, as streams do.
    """

    type: Literal["opaque"] = "opaque"
    block_type: str


ContentPart = Annotated[
    TextPart
    | ImagePart
    | DocumentPart
    | ToolCallPart
    | ToolResultPart
    | ReasoningPart
    | RefusalPart
    | OpaquePart,
    Field(discriminator="type"),
]


class SystemBlock(_Cacheable):
    text: str


class Message(BaseModel):
    # `system` (Chat and Responses also say `developer`) is for system text after the
    # conversation has started; what comes before it is `CanonicalRequest.system`.
    # `tool` role only appears in OpenAI Chat-style flow; Anthropic uses user-message tool_result blocks.
    role: Literal["system", "user", "assistant", "tool"]
    parts: list[ContentPart] = Field(default_factory=list)


class WebSearch(BaseModel):
    """Settings of a hosted web search tool."""

    allowed_domains: list[str] | None = None
    # Anthropic only.
    blocked_domains: list[str] | None = None
    # `{type: "approximate", city, region, country, timezone}` in both formats.
    user_location: dict[str, Any] | None = None


class Tool(_Cacheable):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    # None: the client did not say.
    strict: bool | None = None
    # The wire type of a tool the provider runs; None for the client's own functions.
    hosted_type: str | None = None
    web_search: WebSearch | None = None
    # Names of the tool's fields only its own format defines.
    untranslated: tuple[str, ...] = ()


class ToolChoice(BaseModel):
    """Which tools the model may or must call.

    `tool` forces the one named; `allowed` narrows `auto` or `required` to a
    subset of the request's tools.
    """

    mode: Literal["auto", "none", "required", "tool"]
    name: str | None = None
    allowed: tuple[str, ...] | None = None


class ReasoningConfig(BaseModel):
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    budget_tokens: int | None = None
    thinking_type: Literal["enabled", "adaptive", "disabled"] | None = None
    summary: Literal["auto", "detailed", "concise"] | None = None
    include_encrypted: bool = False


class SamplingConfig(BaseModel):
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None


class ResponseFormat(BaseModel):
    """Structured output; `json_schema` is the schema itself, set for that kind only."""

    kind: Literal["text", "json_object", "json_schema"]
    name: str | None = None
    description: str | None = None
    json_schema: dict[str, Any] | None = None
    strict: bool | None = None


class OpenAIParams(BaseModel):
    """Fields Chat Completions and Responses define identically and Anthropic does not.

    Per https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
    and https://developers.openai.com/api/reference/cli/resources/responses/methods/create.
    Anthropic's `service_tier` takes other values.
    """

    prompt_cache_options: dict[str, Any] | None = None
    prompt_cache_retention: str | None = None
    service_tier: str | None = None
    store: bool | None = None

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class CanonicalRequest(BaseModel):
    # None when Rosetta built the request itself (the auto mode classifier's).
    source_format: Format | None = None
    model: str = ""
    messages: list[Message] = Field(default_factory=list)
    system: list[SystemBlock] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)
    # None: the client did not say, which every API reads as `auto`.
    tool_choice: ToolChoice | None = None
    max_output_tokens: int | None = None
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    stop_sequences: list[str] = Field(default_factory=list)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    stream: bool = False
    response_format: ResponseFormat | None = None
    # None: the provider's default, which is to allow them.
    parallel_tool_calls: bool | None = None
    # The end user, for abuse detection.
    user_id: str | None = None
    prompt_cache_key: str | None = None
    # OpenAI's key-value tags; Anthropic's `metadata` holds only `user_id`.
    metadata: dict[str, str] = Field(default_factory=dict)
    openai: OpenAIParams = Field(default_factory=OpenAIParams)
    # Names of the request's top-level fields no IR field holds; never their values.
    untranslated: tuple[str, ...] = ()

    def has_cache_control(self) -> bool:
        """Whether any system block, tool or content part carries a breakpoint."""
        parts = [p for m in self.messages for p in m.parts]
        nested = [cp for p in parts if isinstance(p, ToolResultPart) for cp in p.content_parts]
        items = [*self.system, *self.tools, *parts, *nested]
        return any(i.cache_control is not None for i in items)

    def without_cache_control(self) -> CanonicalRequest:
        """A copy with every breakpoint removed."""
        messages = [
            m.model_copy(update={"parts": [_uncached(p) for p in m.parts]}) for m in self.messages
        ]
        return self.model_copy(
            update={
                "system": [_uncached(b) for b in self.system],
                "tools": [_uncached(t) for t in self.tools],
                "messages": messages,
            }
        )


def _uncached[T: BaseModel](item: T) -> T:
    update: dict[str, Any] = {}
    if isinstance(item, ToolResultPart):
        update["content_parts"] = [_uncached(cp) for cp in item.content_parts]
    if isinstance(item, _Cacheable):
        update["cache_control"] = None
    return item.model_copy(update=update) if update else item


# Resolve forward references for recursive ToolResultPart.content_parts.
ToolResultPart.model_rebuild()
Message.model_rebuild()
CanonicalRequest.model_rebuild()
