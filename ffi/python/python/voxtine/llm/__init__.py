"""LLM backends for voxtine.

Working backends:
* :class:`~voxtine.llm.mock.MockLLM` — canned token stream; no model
  file required. Useful for smoke tests and CI.

Stub backends (raise ``NotImplementedError`` until the corresponding
Rust backend lands):
* :mod:`voxtine.llm.mlx` — MLX on Apple Silicon.
* :mod:`voxtine.llm.llama_cpp` — llama.cpp (CPU/CUDA/Metal).
* :mod:`voxtine.llm.openvino` — OpenVINO (Intel iGPU / VPU).

See the design doc "LLM Backend Selection" for the per-platform
selection strategy.
"""

from .mock import MockLLM

__all__ = ["MockLLM"]
