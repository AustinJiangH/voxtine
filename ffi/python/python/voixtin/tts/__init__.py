"""TTS backends for voixtin.

Working backends:
* :class:`~voixtin.tts.sine.SineTTS` — emits a sine tone per sentence.
  Lets the pipeline be heard end-to-end without any model file.

Stub backends:
* :mod:`voixtin.tts.piper` — Piper (planned).
* :mod:`voixtin.tts.kokoro` — Kokoro via ONNX (planned).
"""

from .sine import SineTTS

__all__ = ["SineTTS"]
