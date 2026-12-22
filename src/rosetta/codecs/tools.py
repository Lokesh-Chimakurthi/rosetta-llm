"""Which tools and tool choice a request may carry to a provider.

Function tools cross every format. A hosted tool (one the provider runs)
crosses only as web search, between Anthropic and Responses; any other is
dropped and recorded as `tool:<type>`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from rosetta.codecs.strict_schema import fits_openai
from rosetta.codecs.target import RenderTarget
from rosetta.ir.errors import UntranslatableRequest
from rosetta.ir.request import CanonicalRequest, Tool, ToolChoice, WebSearch

# How every format's web search tool is named in the IR, as Anthropic requires.
WEB_SEARCH = "web_search"


def hosted_name(tool_type: str, name: object) -> str:
    """The name a hosted tool goes by in `tool_choice`: its own, else its type."""
    if tool_type.startswith(WEB_SEARCH):
        return WEB_SEARCH
    return name if isinstance(name, str) and name else tool_type


def web_search(
    tool_type: str, fields: Mapping[str, Any], domains: Mapping[str, Any]
) -> WebSearch | None:
    """The search settings both formats define; None when the tool is not web search."""
    if not tool_type.startswith(WEB_SEARCH):
        return None
    return WebSearch(
        allowed_domains=domains.get("allowed_domains"),
        blocked_domains=domains.get("blocked_domains"),
        user_location=fields.get("user_location"),
    )


def unknown_fields(tool: Mapping[str, Any], known: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(k for k, v in tool.items() if v is not None and k not in set(known)))


def selected(
    ir: CanonicalRequest, target: RenderTarget, *, searches: bool
) -> tuple[list[Tool], ToolChoice | None]:
    """The tools and choice to render, recording what is dropped.

    `searches`: whether the target format has a hosted web search tool.

    Raises:
        UntranslatableRequest: the client demands a call that only a dropped tool could answer.
    """
    tools: list[Tool] = []
    lost: set[str] = set()
    for tool in ir.tools:
        if tool.hosted_type is None or (searches and tool.web_search is not None):
            target.drop(*(f"tool_field:{name}" for name in tool.untranslated))
            if (
                tool.strict
                and ir.source_format == "anthropic"
                and not fits_openai(tool.input_schema)
            ):
                tool = tool.model_copy(update={"strict": None})
                target.drop("tool_field:strict")
            tools.append(tool)
        else:
            lost.add(tool.name)
            target.drop(f"tool:{tool.hosted_type}")
    choice = ir.tool_choice
    if choice is not None:
        demanded = choice.name in lost or (choice.mode == "required" and lost and not tools)
        if demanded:
            raise UntranslatableRequest(
                f"tool_choice requires a hosted tool ({', '.join(sorted(lost))}) that provider "
                f"'{target.provider_key}' cannot run; remove it, or use a model whose provider "
                "supports it",
                param="tool_choice",
            )
        if choice.allowed is not None:
            allowed = tuple(name for name in choice.allowed if name not in lost)
            choice = choice.model_copy(update={"allowed": allowed})
    if not tools:
        # Without tools these say nothing, and OpenAI refuses them.
        if choice is not None and choice.mode != "auto":
            target.drop("tool_choice")
        if ir.parallel_tool_calls is not None:
            target.drop("parallel_tool_calls")
        return [], None
    return tools, choice


type Mode = Literal["auto", "none", "required"]
_MODES: Mapping[str, Mode] = {
    "auto": "auto",
    "none": "none",
    "required": "required",
    "any": "required",
}


def mode(value: object) -> Mode:
    """A choice's mode by any format's name for it; `auto`, the default, when unknown."""
    return _MODES.get(value, "auto") if isinstance(value, str) else "auto"
