"""VAD backends for voxtine.

Working backends:
* :class:`~voxtine.EnergyVAD` (re-exported from the top-level package)
  — RMS-threshold; no model file required.
"""

from .._core import EnergyVAD

__all__ = ["EnergyVAD"]
