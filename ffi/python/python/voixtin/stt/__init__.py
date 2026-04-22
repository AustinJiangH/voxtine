"""STT backends for voixtin.

Working backends:
* :class:`~voixtin.stt.mock.MockSTT` — returns a canned transcript on
  every speech-end. Useful for smoke tests.

Stub backends:
* :mod:`voixtin.stt.whisper` — Whisper via whisper.cpp (planned).
"""

from .mock import MockSTT

__all__ = ["MockSTT"]
