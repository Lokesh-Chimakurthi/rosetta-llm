"""Output limit and sampling parameters, within what the target accepts."""

from __future__ import annotations

from collections.abc import Collection

from rosetta.codecs.target import RenderTarget
from rosetta.config import SamplingParam
from rosetta.ir.request import CanonicalRequest


def max_output_tokens(ir: CanonicalRequest, target: RenderTarget) -> int | None:
    """The client's limit, at most the model's; None when the client set none."""
    wanted, most = ir.max_output_tokens or None, target.max_output_tokens
    return min(wanted, most) if wanted is not None and most is not None else wanted


def sampling(
    ir: CanonicalRequest, target: RenderTarget, *, defined: Collection[SamplingParam]
) -> dict[str, float | int]:
    """The sampling parameters both the target's API (`defined`) and the model accept."""
    given: dict[SamplingParam, float | int | None] = {
        "temperature": ir.sampling.temperature,
        "top_p": ir.sampling.top_p,
        "top_k": ir.sampling.top_k,
        "seed": ir.sampling.seed,
    }
    sent: dict[str, float | int] = {}
    for name, value in given.items():
        if value is None:
            continue
        if name in defined and name in target.supports.sampling_params:
            sent[name] = value
        else:
            target.drop(name)
    return sent


def anthropic_sampling(
    ir: CanonicalRequest, target: RenderTarget, *, thinking: bool
) -> dict[str, float | int]:
    """Sampling as Claude takes it: https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration#sampling-parameters.

    Temperature stops at 1, where OpenAI's goes to 2. Thinking allows only
    temperature 1 and a `top_p` of 0.95 or more, and temperature and `top_p`
    exclude each other; breaking either rule is a 400.
    """
    sent = sampling(ir, target, defined=("temperature", "top_p", "top_k"))
    if "temperature" in sent:
        sent["temperature"] = min(max(sent["temperature"], 0), 1)
    refused: set[str] = set()
    if thinking:
        refused.add("top_k")
        if sent.get("temperature") != 1:
            refused.add("temperature")
        if sent.get("top_p", 1) < 0.95:
            refused.add("top_p")
    if "temperature" in sent and "temperature" not in refused:
        refused.add("top_p")
    refused &= sent.keys()
    target.drop(*refused)
    return {name: value for name, value in sent.items() if name not in refused}
