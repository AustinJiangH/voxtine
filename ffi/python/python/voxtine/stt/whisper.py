"""Whisper STT backend.

Not yet wrapped in the Python SDK. The Rust ``WhisperEngine`` exists
(``voxtine_core::inference::stt::WhisperEngine``) but loading it
requires a model file and a ``VadEngine`` / model path. Wiring it into
``voxtine._core`` lands in a follow-up.
"""


class WhisperSTT:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "WhisperSTT is not yet exposed to Python. The Rust side "
            "exists — wiring + model-path handling is the open "
            "follow-up. Use voxtine.stt.MockSTT for smoke tests."
        )
