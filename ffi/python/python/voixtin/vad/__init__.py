"""VAD backends for voixtin.

Working backends:
* :class:`~voixtin.EnergyVAD` (re-exported from the top-level package)
  — RMS-threshold; no model file required.
"""

from .._core import EnergyVAD

__all__ = ["EnergyVAD"]
