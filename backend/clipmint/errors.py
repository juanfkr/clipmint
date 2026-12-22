"""Errors whose message is shown to the user."""


class PipelineError(Exception):
    """A stage failed for a reason the user can understand and act on."""
