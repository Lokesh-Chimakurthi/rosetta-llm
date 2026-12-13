"""Errors a codec raises on purpose about a client's request."""


class UntranslatableRequest(ValueError):
    """The request cannot be expressed in the provider's format.

    The message is shown to the client as is, so it names the field and the
    remedy and never echoes input values.
    """
