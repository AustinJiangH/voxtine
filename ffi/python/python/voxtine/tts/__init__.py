"""TTS backends for voxtine.

Working backends:
* :class:`~voxtine.tts.sine.SineTTS` — emits a sine tone per sentence.
  Lets the pipeline be heard end-to-end without any model file.

Stub backends:
* :mod:`voxtine.tts.piper` — Piper (planned).
* :mod:`voxtine.tts.kokoro` — Kokoro via ONNX (planned).
"""

from .sine import SineTTS

__all__ = ["SineTTS"]
