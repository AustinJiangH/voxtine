"""Agent mode smoke test — a Python generator as the brain.

Yields a filler string, then a canned answer. Same mocks as
Direct mode otherwise.

    python -m voxtine.examples.agent_mode
"""

from voxtine import VoiceSession, MockSTT, SineTTS


def brain(user_text: str):
    """Agent-mode brain: yields strings the engine speaks.

    Real brains might call multiple LLMs, query a vector DB, route
    between models, etc. This one just demonstrates the pattern.
    """
    yield "Let me think."
    yield f" You said: {user_text}."


def main() -> None:
    session = VoiceSession(
        stt=MockSTT("hello voxtine"),
        brain=brain,
        tts=SineTTS(48_000),
    )
    print("Agent mode session running. Speak to trigger a response. Ctrl-C to exit.")
    session.run()


if __name__ == "__main__":
    main()
