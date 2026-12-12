class ToolUnavailable(RuntimeError):
    """A tool dependency was unavailable during a request."""


class InvalidToolCall(ValueError):
    """The model requested an unknown tool or supplied invalid arguments."""
