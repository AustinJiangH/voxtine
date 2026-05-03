"""Mock STT — ignores audio, returns a canned transcript per
speech-end. Useful for smoke tests without a model file.
"""

from .._core import MockSTT  # noqa: F401

__all__ = ["MockSTT"]
