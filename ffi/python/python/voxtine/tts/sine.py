"""Sine-tone TTS — emits an enveloped sine wave whose duration scales
with text length. Lets the pipeline be heard end-to-end without a
real voice model.
"""

from .._core import SineTTS  # noqa: F401

__all__ = ["SineTTS"]
