"""Message content in another format: the same content, or a text that says what is missing."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.codecs import anthropic as ac
from rosetta.codecs import openai_chat as oc
from rosetta.config import Format
from tests.support.render import translate

_PDF = "JVBERi0xLjQ="
_PNG = "iVBORw0KGgo="


def _user(source: Format, *parts: dict[str, Any]) -> dict[str, Any]:
    message = {"role": "user", "content": list(parts)}
    if source == "openai_responses":
        return {"input": [{"type": "message", **message}]}
    return {"max_tokens": 16, "messages": [message]}


def _content(to: Format, body: dict[str, Any]) -> Any:
    """The content of the only message `body` holds."""
    [message] = body["input" if to == "openai_responses" else "messages"]
    return message["content"]


def _gone(kind: str) -> str:
    return f"[{kind} omitted: not supported by provider 'up']"


_A: Format = "anthropic"
_C: Format = "openai_chat"
_R: Format = "openai_responses"

_PARTS: list[tuple[str, Format, Format, dict[str, Any], Any]] = [
    (
        "base64-image",
        _A,
        _C,
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG}},
        [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PNG}"}}],
    ),
    (
        "url-image",
        _A,
        _R,
        {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}},
        [{"type": "input_image", "image_url": "https://x.test/a.png", "detail": "auto"}],
    ),
    (
        "data-url-image",
        _C,
        _A,
        {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{_PNG}"}},
        [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/webp", "data": _PNG},
            }
        ],
    ),
    (
        "image-detail",
        _C,
        _R,
        {"type": "image_url", "image_url": {"url": "https://x.test/a.png", "detail": "low"}},
        [{"type": "input_image", "image_url": "https://x.test/a.png", "detail": "low"}],
    ),
    # A file id belongs to the vendor it was uploaded to.
    (
        "image-file",
        _R,
        _A,
        {"type": "input_image", "file_id": "file-1", "detail": "auto"},
        [{"type": "text", "text": _gone("image")}],
    ),
    (
        "pdf",
        _A,
        _C,
        {
            "type": "document",
            "title": "Q3 report",
            "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF},
        },
        [
            {
                "type": "file",
                "file": {
                    "filename": "Q3 report.pdf",
                    "file_data": f"data:application/pdf;base64,{_PDF}",
                },
            }
        ],
    ),
    (
        "pdf-back",
        _C,
        _A,
        {
            "type": "file",
            "file": {"filename": "a.pdf", "file_data": f"data:application/pdf;base64,{_PDF}"},
        },
        [
            {
                "type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF},
                "title": "a.pdf",
            }
        ],
    ),
    (
        "bare-base64-file",
        _R,
        _A,
        {"type": "input_file", "filename": "a.pdf", "file_data": _PDF},
        [
            {
                "type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF},
                "title": "a.pdf",
            }
        ],
    ),
    # Percent-encoded data URLs (RFC 2397) hold text; Anthropic has a text source for it.
    (
        "text-file",
        _C,
        _A,
        {"type": "file", "file": {"filename": "n.txt", "file_data": "data:text/plain,a%20b"}},
        [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": "a b"},
                "title": "n.txt",
            }
        ],
    ),
    (
        "unreadable-file",
        _C,
        _A,
        {"type": "file", "file": {"file_data": "data:application/zip;base64,UEsDBA=="}},
        [{"type": "text", "text": _gone("document")}],
    ),
    (
        "text-document",
        _A,
        _C,
        {
            "type": "document",
            "title": "Notes",
            "source": {"type": "text", "media_type": "text/plain", "data": "Buy milk."},
        },
        "Notes\n\nBuy milk.",
    ),
    (
        "content-document",
        _A,
        _R,
        {
            "type": "document",
            "source": {
                "type": "content",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            },
        },
        [{"type": "input_text", "text": "a\n\nb"}],
    ),
    (
        "url-document",
        _A,
        _R,
        {"type": "document", "source": {"type": "url", "url": "https://x.test/a.pdf"}},
        [{"type": "input_file", "file_url": "https://x.test/a.pdf"}],
    ),
    # Chat has no field for a file URL.
    (
        "url-document-to-chat",
        _A,
        _C,
        {"type": "document", "source": {"type": "url", "url": "https://x.test/a.pdf"}},
        _gone("document"),
    ),
    (
        "openai-file-id",
        _R,
        _C,
        {"type": "input_file", "file_id": "file-1"},
        [{"type": "file", "file": {"file_id": "file-1"}}],
    ),
    (
        "named-file",
        _C,
        _R,
        {"type": "file", "file": {"filename": "a.pdf", "file_data": _PDF}},
        [
            {
                "type": "input_file",
                "filename": "a.pdf",
                "file_data": f"data:application/pdf;base64,{_PDF}",
            }
        ],
    ),
    (
        "anthropic-file-id",
        _A,
        _C,
        {"type": "document", "source": {"type": "file", "file_id": "file_1"}},
        _gone("document"),
    ),
    (
        "unknown-anthropic-block",
        _A,
        _C,
        {"type": "search_result", "source": "s", "title": "t", "content": []},
        _gone("search_result"),
    ),
    (
        "audio",
        _C,
        _A,
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
        [{"type": "text", "text": _gone("input_audio")}],
    ),
]


@pytest.mark.parametrize(
    ("source", "to", "part", "expected"), [c[1:] for c in _PARTS], ids=[c[0] for c in _PARTS]
)
def test_user_content_part(
    source: Format, to: Format, part: dict[str, Any], expected: Any
) -> None:
    body, _ = translate(source, to, _user(source, part))
    assert _content(to, body) == expected


_IMAGE_RESULT = [
    {"type": "text", "text": "shot"},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG}},
]


def _chat_result(content: Any) -> dict[str, Any]:
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    return {
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": content},
        ]
    }


def _anthropic_result(content: Any) -> dict[str, Any]:
    result = {"type": "tool_result", "tool_use_id": "c1", "content": content}
    return {
        "max_tokens": 16,
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}],
            },
            {"role": "user", "content": [result]},
        ],
    }


def _responses_result(output: Any) -> dict[str, Any]:
    return {
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": output},
        ]
    }


@pytest.mark.parametrize(
    ("source", "to", "body", "expected"),
    [
        pytest.param(
            _C,
            _A,
            _chat_result([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
            [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            id="chat-parts-to-anthropic",
        ),
        pytest.param(_C, _R, _chat_result([{"type": "text", "text": "a"}]), "a", id="chat-parts"),
        pytest.param(
            _A,
            _R,
            _anthropic_result(_IMAGE_RESULT),
            [
                {"type": "input_text", "text": "shot"},
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{_PNG}",
                    "detail": "auto",
                },
            ],
            id="image-to-responses",
        ),
        pytest.param(
            _A,
            _C,
            _anthropic_result(_IMAGE_RESULT),
            f"shot\n\n{_gone('image')}",
            id="image-to-chat",
        ),
        pytest.param(
            _A,
            _R,
            _anthropic_result([{"type": "tool_reference", "tool_name": "g"}]),
            _gone("tool_reference"),
            id="unknown-block",
        ),
        pytest.param(
            _R,
            _A,
            _responses_result(
                [
                    {"type": "input_text", "text": "see"},
                    {"type": "input_file", "filename": "a.pdf", "file_data": _PDF},
                ]
            ),
            [
                {"type": "text", "text": "see"},
                {
                    "type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF},
                    "title": "a.pdf",
                },
            ],
            id="file-to-anthropic",
        ),
    ],
)
def test_tool_result_content(
    source: Format, to: Format, body: dict[str, Any], expected: Any
) -> None:
    rendered, _ = translate(source, to, body)
    if to == "openai_responses":
        got = rendered["input"][-1]["output"]
    elif to == "openai_chat":
        got = rendered["messages"][-1]["content"]
    else:
        got = rendered["messages"][-1]["content"][0]["content"]
    assert got == expected


def test_unknown_responses_items_leave_a_trace_in_the_history() -> None:
    body, _ = translate(
        _R,
        _C,
        {
            "input": [
                {"type": "message", "role": "user", "content": "patch it"},
                {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "x"},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": "done"},
            ]
        },
    )
    assert body["messages"] == [
        {"role": "user", "content": "patch it"},
        {"role": "assistant", "content": _gone("custom_tool_call")},
        {"role": "user", "content": _gone("custom_tool_call_output")},
    ]


@pytest.mark.parametrize("to", [_A, _R])
def test_empty_text_and_empty_messages_are_dropped(to: Format) -> None:
    body, _ = translate(
        _C,
        to,
        {
            "messages": [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": ""},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": ""}, {"type": "text", "text": "hi"}],
                },
            ]
        },
    )
    text = "text" if to == "anthropic" else "input_text"
    assert _content(to, body) == [{"type": text, "text": "hi"}]


def test_whitespace_only_text_is_dropped_for_anthropic() -> None:
    parts = [{"type": "text", "text": " \n"}, {"type": "text", "text": "hi"}]
    body, _ = translate(_C, _A, _user(_C, *parts))
    assert _content(_A, body) == [{"type": "text", "text": "hi"}]


def _chat_calls(*ids: str) -> dict[str, Any]:
    function = {"name": "f", "arguments": "{}"}
    return {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": i, "type": "function", "function": function} for i in ids],
            },
            *({"role": "tool", "tool_call_id": i, "content": f"r{n}"} for n, i in enumerate(ids)),
        ]
    }


def test_tool_ids_anthropic_refuses_are_replaced_the_same_way_in_call_and_result() -> None:
    body, _ = translate(_C, _A, _chat_calls("functions.f:0", "call_ok-1", "", ""))
    calls, results = (m["content"] for m in body["messages"])
    ids = [block["id"] for block in calls]
    assert ids[:2] == ["functions_f_0", "call_ok-1"]
    # The two calls without an id stay apart and match the results in order.
    assert len(set(ids)) == 4
    assert [(r["tool_use_id"], r["content"]) for r in results] == list(
        zip(ids, ["r0", "r1", "r2", "r3"], strict=True)
    )
    assert body == translate(_C, _A, _chat_calls("functions.f:0", "call_ok-1", "", ""))[0]


@pytest.mark.parametrize(
    ("arguments", "tool_input"),
    [
        ('{"a": 1}', {"a": 1}),
        ("", {}),
        ('{"a": ', {"raw_arguments": '{"a": '}),
        ("[1]", {"raw_arguments": "[1]"}),
    ],
)
def test_anthropic_tool_input_is_always_an_object(
    arguments: str, tool_input: dict[str, Any]
) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}
    body, _ = translate(_C, _A, {"messages": [{"role": "assistant", "tool_calls": [call]}]})
    assert body["messages"][0]["content"][0]["input"] == tool_input


def test_refusal_reaches_anthropic_as_text_in_history_and_reply() -> None:
    refusal = {"role": "assistant", "content": None, "refusal": "I can't."}
    history, _ = translate(_C, _A, {"messages": [refusal]})
    assert _content(_A, history) == [{"type": "text", "text": "I can't."}]

    reply = ac.render_response(
        oc.parse_response({"choices": [{"message": refusal, "finish_reason": "stop"}]})
    )
    assert reply["content"] == [{"type": "text", "text": "I can't."}]
    assert reply["stop_reason"] == "refusal"


def test_server_tool_blocks_of_a_reply_are_left_out() -> None:
    """The tool ran upstream; streams leave its blocks out too."""
    reply = oc.render_response(
        ac.parse_response(
            {
                "content": [
                    {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}},
                    {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": []},
                    {"type": "text", "text": "Sunny."},
                ],
                "stop_reason": "end_turn",
            }
        )
    )
    assert reply["choices"][0]["message"] == {"role": "assistant", "content": "Sunny."}
