"""voxtine — local-first voice agent framework.

The compiled Rust extension lives at `voxtine._core`. Pure-Python
submodules (``voxtine.llm``, ``voxtine.stt``, ``voxtine.tts``) wrap the
extension types with ergonomic names and provide stubs for backends
that aren't implemented yet.

See the ``examples/`` directory and the design doc
"Direct and Agent Modes" for when to use each entry point.
"""

from ._core import (
    VoiceSession,
    EnergyVAD,
    MockSTT,
    MockLLM,
    SineTTS,
    version,
)

__all__ = [
    "VoiceSession",
    "EnergyVAD",
    "MockSTT",
    "MockLLM",
    "SineTTS",
    "version",
]
