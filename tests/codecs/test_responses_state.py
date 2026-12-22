"""What a Responses server stores: never needed, never assumed."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Format
from rosetta.ir.errors import UntranslatableRequest
from tests.support.render import translate

_HI = [{"role": "user", "content": "hi"}]
_REASONING = {"type": "thinking", "thinking": "Plan.", "signature": "rs1#gAAA@rs_1"}


@pytest.mark.parametrize(
    ("allowed", "asked", "sent", "lost"),
    [
        (False, None, False, set()),
        (True, None, True, set()),
        # The client's refusal wins over the config, its wish does not.
        (True, False, False, set()),
        (False, True, False, {"store"}),
        (True, True, True, set()),
    ],
)
def test_storage_needs_the_config_and_no_objection_from_the_client(
    allowed: bool, asked: bool | None, sent: bool, lost: set[str]
) -> None:
    request: dict[str, Any] = {"messages": _HI}
    if asked is not None:
        request["store"] = asked
    body, dropped = translate("openai_chat", "openai_responses", request, responses_store=allowed)
    assert (body["store"], dropped) == (sent, lost)


@pytest.mark.parametrize(
    ("request_body", "include"),
    [
        ({"messages": _HI, "output_config": {"effort": "low"}}, ["reasoning.encrypted_content"]),
        (
            {"messages": [*_HI, {"role": "assistant", "content": [_REASONING]}, *_HI]},
            ["reasoning.encrypted_content"],
        ),
        # GPT-4o and other models that do not reason refuse the field.
        ({"messages": _HI}, None),
        ({"messages": _HI, "thinking": {"type": "disabled"}}, None),
    ],
)
def test_encrypted_reasoning_is_asked_of_models_that_reason(
    request_body: dict[str, Any], include: list[str] | None
) -> None:
    body, _ = translate("anthropic", "openai_responses", {"max_tokens": 16, **request_body})
    assert body.get("include") == include


@pytest.mark.parametrize("stored", [True, False])
def test_reasoning_without_content_is_sent_only_to_a_server_that_stored_it(stored: bool) -> None:
    turn = {"role": "assistant", "content": [{**_REASONING, "signature": "rs1#@rs_1"}]}
    body, _ = translate(
        "anthropic",
        "openai_responses",
        {"max_tokens": 16, "messages": [*_HI, turn, *_HI]},
        responses_store=stored,
    )
    ids = [item["id"] for item in body["input"] if item["type"] == "reasoning"]
    assert ids == (["rs_1"] if stored else [])


@pytest.mark.parametrize("to", ["openai_chat", "anthropic"])
@pytest.mark.parametrize(
    ("fields", "code", "param"),
    [
        (
            {"input": "hi", "previous_response_id": "resp_1"},
            "previous_response_not_found",
            "previous_response_id",
        ),
        ({"input": "hi", "conversation": "conv_1"}, "conversation_not_supported", "conversation"),
        (
            {"input": [{"type": "item_reference", "id": "msg_1"}, *_HI]},
            "item_reference_not_supported",
            "input",
        ),
        # The API lets a reference leave out its type.
        ({"input": [{"id": "msg_1"}, *_HI]}, "item_reference_not_supported", "input"),
    ],
)
def test_a_reference_to_stored_state_is_refused(
    to: Format, fields: dict[str, Any], code: str, param: str
) -> None:
    with pytest.raises(UntranslatableRequest, match="full conversation in 'input'") as refused:
        translate("openai_responses", to, fields)
    assert (refused.value.code, refused.value.param) == (code, param)
