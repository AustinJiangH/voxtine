"""Mock LLM — emits a canned token stream. For tests and SDK smoke
verification without a real model file.
"""

from .._core import MockLLM  # noqa: F401

__all__ = ["MockLLM"]
