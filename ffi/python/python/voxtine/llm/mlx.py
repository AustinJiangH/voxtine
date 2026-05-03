"""MLX LLM backend — Apple Silicon only.

Not yet implemented. See the design doc
"LLM Backend Selection" and the ``feat/llm-mlx-backend`` branch
(once it exists).
"""


class MLXLLM:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "MLXLLM is not yet implemented. The Rust MLX backend "
            "(feat/llm-mlx-backend) needs to ship first. Use "
            "voxtine.llm.MockLLM for smoke tests, or llama_cpp once "
            "that backend lands."
        )
