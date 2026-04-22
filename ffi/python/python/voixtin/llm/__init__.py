"""LLM backends for voixtin.

Working backends:
* :class:`~voixtin.llm.mock.MockLLM` — canned token stream; no model
  file required. Useful for smoke tests and CI.

Stub backends (raise ``NotImplementedError`` until the corresponding
Rust backend lands):
* :mod:`voixtin.llm.mlx` — MLX on Apple Silicon.
* :mod:`voixtin.llm.llama_cpp` — llama.cpp (CPU/CUDA/Metal).
* :mod:`voixtin.llm.openvino` — OpenVINO (Intel iGPU / VPU).

See the design doc "LLM Backend Selection" for the per-platform
selection strategy.
"""

from .mock import MockLLM

__all__ = ["MockLLM"]
