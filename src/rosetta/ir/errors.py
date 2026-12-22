"""Errors a codec raises on purpose: about a client's request, or an upstream's reply."""


class UntranslatableRequest(ValueError):
    """The request cannot be expressed in the provider's format.

    The message is shown to the client as is, so it names the field and the
    remedy and never echoes input values. `param` names the offending field
    and `code` classifies the refusal, for the formats whose errors carry them.
    """

    def __init__(self, message: str, *, code: str | None = None, param: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.param = param


class UpstreamFailed(Exception):
    """The upstream answered with a response whose status is failed or cancelled.

    `message` is the upstream's own error message, shown to the client;
    `status` the HTTP status its error code stands for.
    """

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
