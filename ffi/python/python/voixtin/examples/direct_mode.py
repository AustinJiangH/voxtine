"""Direct mode smoke test.

Wait for VAD → STT → LLM → TTS → speakers, all through the mocks.
Needs nothing but a microphone and working audio output.

    python -m voixtin.examples.direct_mode
"""

from voixtin import VoiceSession, MockSTT, MockLLM, SineTTS


def main() -> None:
    session = VoiceSession(
        stt=MockSTT("hello voixtin"),
        llm=MockLLM(),
        tts=SineTTS(48_000),
    )
    print("Direct mode session running. Speak to trigger a response. Ctrl-C to exit.")
    session.run()


if __name__ == "__main__":
    main()
