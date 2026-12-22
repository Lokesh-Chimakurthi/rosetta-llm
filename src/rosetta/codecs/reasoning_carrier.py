"""Reasoning on the wire: whose it is, and how it survives a client of another format.

Reasoning is signed or encrypted by the vendor that made it, and only that
vendor accepts it back. So a client gets it in the opaque field its own format
has, tagged with where it came from, and returns it byte for byte:

- Responses reasoning in an Anthropic `signature`: `rs1#<encrypted_content>@<id>`,
  a compaction item `cm1#<encrypted_content>@<id>`. The id follows the last `@`.
  Before the tag, reasoning was `<encrypted_content>@<id>`; clients still
  hold such history, and Anthropic's own signatures never contain `@`.
- Anthropic reasoning in a Responses item's `encrypted_content`:
  `an1#t:<signature>` for a thinking block, `an1#r:<data>` for a redacted one.
  The item's `id` is then only a handle and never travels back.

`for_client` writes it into a reply; `for_provider` writes it into a request,
and only for the format it came from.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping
from typing import Any, NamedTuple

from rosetta.config import Format
from rosetta.ir.request import ReasoningPart

THINKING_TAG = "an1#t:"
REDACTED_TAG = "an1#r:"
_RESPONSES_TAG = "rs1#"
_COMPACTION_TAG = "cm1#"


class _Carried(NamedTuple):
    """The Responses item an Anthropic signature carries."""

    encrypted_content: str
    reasoning_id: str
    compaction: bool = False


def _carried(signature: str) -> _Carried | None:
    """What `signature` carries; None when it is Anthropic's own."""
    for tag in (_RESPONSES_TAG, _COMPACTION_TAG):
        if signature.startswith(tag):
            encrypted, _, reasoning_id = signature.removeprefix(tag).rpartition("@")
            return _Carried(encrypted, reasoning_id, compaction=tag == _COMPACTION_TAG)
    encrypted, _, reasoning_id = signature.rpartition("@")
    return _Carried(encrypted, reasoning_id) if encrypted and reasoning_id else None


def anthropic_signature(encrypted_content: str, reasoning_id: str) -> str:
    """The Anthropic signature carrying a Responses reasoning item."""
    return f"{_RESPONSES_TAG}{encrypted_content}@{reasoning_id}"


def responses_content(signature: str, *, redacted: bool) -> tuple[str, str | None]:
    """`(encrypted_content, id)` of the Responses item for an Anthropic signature.

    A signature carrying Responses reasoning gives back its own parts. An
    Anthropic one, or a redacted block's `data`, is tagged and has no id
    (None): the renderer gives the item one.
    """
    if (carried := _carried(signature)) is not None:
        return carried.encrypted_content, carried.reasoning_id
    return (REDACTED_TAG if redacted else THINKING_TAG) + signature, None


def decode(fmt: Format, fields: Mapping[str, Any]) -> ReasoningPart:
    """The reasoning in a `thinking` or `redacted_thinking` block, a `reasoning` or
    `compaction` item, or a Chat message's `reasoning_content`."""
    match fmt:
        case "anthropic":
            return _from_block(fields)
        case "openai_responses":
            return _from_item(fields)
        case "openai_chat":
            text = str(fields.get("reasoning_content") or fields.get("reasoning") or "")
            return ReasoningPart(origin="openai_chat", kind="thinking", text=text)


def _from_block(block: Mapping[str, Any]) -> ReasoningPart:
    if block.get("type") == "redacted_thinking":
        return ReasoningPart(origin="anthropic", kind="redacted", signature=block.get("data"))
    text, signature = block.get("thinking") or "", block.get("signature") or ""
    if (carried := _carried(signature)) is not None:
        return ReasoningPart(
            origin="openai_responses",
            kind="compaction" if carried.compaction else "summary",
            text=text,
            encrypted_content=carried.encrypted_content,
            reasoning_id=carried.reasoning_id,
        )
    return ReasoningPart(origin="anthropic", kind="thinking", text=text, signature=signature)


def _from_item(item: Mapping[str, Any]) -> ReasoningPart:
    encrypted = item.get("encrypted_content") or ""
    if item.get("type") == "compaction":
        return ReasoningPart(
            origin="openai_responses",
            kind="compaction",
            encrypted_content=encrypted,
            reasoning_id=item.get("id"),
        )
    # Open-weight servers put the reasoning itself in `content` and leave `summary` empty.
    text = _joined(item.get("summary")) or _joined(item.get("content"))
    if encrypted.startswith(THINKING_TAG):
        signature = encrypted.removeprefix(THINKING_TAG)
        return ReasoningPart(origin="anthropic", kind="thinking", text=text, signature=signature)
    if encrypted.startswith(REDACTED_TAG):
        data = encrypted.removeprefix(REDACTED_TAG)
        return ReasoningPart(origin="anthropic", kind="redacted", signature=data)
    return ReasoningPart(
        origin="openai_responses",
        kind="summary",
        text=text,
        encrypted_content=encrypted,
        reasoning_id=item.get("id"),
    )


def _joined(parts: object) -> str:
    return (
        "".join(p.get("text") or "" for p in parts or [] if isinstance(p, dict))
        if isinstance(parts, list)
        else ""
    )


def for_client(fmt: Format, part: ReasoningPart) -> dict[str, Any]:
    """`part` in a reply to a `fmt` client, whoever made it."""
    match fmt:
        case "anthropic":
            if part.kind == "redacted":
                return {"type": "redacted_thinking", "data": part.signature or ""}
            return {"type": "thinking", "thinking": part.text, "signature": _signature(part)}
        case "openai_responses":
            return _to_item(part)
        case "openai_chat":
            return {"reasoning_content": part.text}


def _signature(part: ReasoningPart) -> str:
    if part.origin != "openai_responses":
        return part.signature or ""
    signature = anthropic_signature(part.encrypted_content or "", part.reasoning_id or "")
    if part.kind == "compaction":
        return _COMPACTION_TAG + signature.removeprefix(_RESPONSES_TAG)
    return signature


def _to_item(part: ReasoningPart) -> dict[str, Any]:
    if part.kind == "compaction":
        return {
            "type": "compaction",
            "id": part.reasoning_id,
            "encrypted_content": part.encrypted_content,
        }
    item: dict[str, Any] = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": part.text}] if part.text else [],
    }
    if part.origin == "openai_responses":
        item["id"] = part.reasoning_id
        if part.encrypted_content:
            item["encrypted_content"] = part.encrypted_content
    elif part.signature:
        # The same signature, the same id: clients may ask for a turn twice.
        item["id"] = "rs_" + hashlib.sha256(part.signature.encode()).hexdigest()[:24]
        item["encrypted_content"], _ = responses_content(
            part.signature, redacted=part.kind == "redacted"
        )
    else:
        item["id"] = f"rs_{uuid.uuid4().hex}"
    return item


def for_provider(
    fmt: Format, part: ReasoningPart, *, stored: bool = False
) -> dict[str, Any] | None:
    """`part` in a request to a `fmt` provider; None when that provider would refuse it.

    Another vendor's reasoning, or reasoning without its proof, is a 400. The
    conversation goes on without it. Chat servers take the text of any.
    `stored`: a Responses provider keeps its responses, so an item's id is proof enough.
    """
    # `decode` sets each vendor's proof on that vendor's reasoning only.
    match fmt:
        case "openai_chat":
            return for_client(fmt, part) if part.text else None
        case "anthropic":
            proven = part.signature
        case "openai_responses":
            proven = part.encrypted_content or (stored and part.reasoning_id)
    return for_client(fmt, part) if proven else None
