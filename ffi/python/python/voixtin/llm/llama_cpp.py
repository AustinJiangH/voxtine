"""llama.cpp LLM backend — CPU / CUDA / Metal.

Not yet implemented. See the design doc
"LLM Backend Selection" and the ``feat/arch-llama-cpp-backend`` branch
(once it exists).
"""


class LlamaCppLLM:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "LlamaCppLLM is not yet implemented. The Rust llama.cpp "
            "backend (feat/arch-llama-cpp-backend) needs to ship first. "
            "Use voixtin.llm.MockLLM for smoke tests."
        )
