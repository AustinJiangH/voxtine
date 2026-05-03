"""Kokoro TTS backend — high-quality ONNX-backed voice.

Not yet implemented. Targets macOS Neural Engine. See the TTS design
doc and the planned ``feat/arch-kokoro-backend`` branch.
"""


class KokoroTTS:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "KokoroTTS is not yet implemented. Use voxtine.tts.SineTTS "
            "for smoke tests."
        )
