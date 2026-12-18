"""Reasoning that crosses between Anthropic and Responses in the other side's opaque field.

Each format hands back only what it issued, so reasoning from one travels
through the other's field and must come back byte for byte:

- Responses reasoning inside an Anthropic `signature`: `<encrypted_content>@<id>`,
  split on the last `@` (a compaction item adds a `cm1#` prefix).
- Anthropic reasoning inside a Responses reasoning item's `encrypted_content`:
  `an1#t:<signature>` for a thinking block, `an1#r:<data>` for a redacted one.
  The item's `id` is then only a handle and never travels back.
"""

from __future__ import annotations

import hashlib

THINKING_TAG = "an1#t:"
REDACTED_TAG = "an1#r:"


def decode_signature(signature: str) -> tuple[str, str]:
    """`(encrypted_content, reasoning_id)` of an Anthropic signature.

    The id is empty when the signature carries no Responses reasoning (no
    `@` inside it): it is then Anthropic's own, returned whole.
    """
    if not signature:
        return "", ""
    idx = signature.rfind("@")
    if idx <= 0 or idx == len(signature) - 1:
        return signature, ""
    return signature[:idx], signature[idx + 1 :]


def encode_signature(encrypted_content: str, reasoning_id: str) -> str:
    """The Anthropic signature carrying a Responses reasoning item."""
    if not reasoning_id:
        return encrypted_content
    return f"{encrypted_content}@{reasoning_id}"


def to_responses(signature: str, *, redacted: bool) -> tuple[str, str | None]:
    """`(encrypted_content, id)` of the Responses reasoning item for an Anthropic signature.

    A signature carrying Responses reasoning gives back its own parts. An
    Anthropic signature, or a redacted block's `data`, is tagged and has no
    id (None): the renderer gives the item one.
    """
    encrypted, reasoning_id = decode_signature(signature)
    if reasoning_id:
        return encrypted, reasoning_id
    return (REDACTED_TAG if redacted else THINKING_TAG) + signature, None


def item_id(signature: str) -> str:
    """A stable reasoning item id for Anthropic reasoning: the same signature, the same id."""
    return "rs_" + hashlib.sha256(signature.encode()).hexdigest()[:24]


def from_responses(encrypted_content: str) -> tuple[str, bool] | None:
    """`(signature, redacted)` when `encrypted_content` carries Anthropic reasoning, else None."""
    if encrypted_content.startswith(THINKING_TAG):
        return encrypted_content.removeprefix(THINKING_TAG), False
    if encrypted_content.startswith(REDACTED_TAG):
        return encrypted_content.removeprefix(REDACTED_TAG), True
    return None
