"""STT backends for voxtine.

Working backends:
* :class:`~voxtine.stt.mock.MockSTT` — returns a canned transcript on
  every speech-end. Useful for smoke tests.

Stub backends:
* :mod:`voxtine.stt.whisper` — Whisper via whisper.cpp (planned).
"""

from .mock import MockSTT

__all__ = ["MockSTT"]
