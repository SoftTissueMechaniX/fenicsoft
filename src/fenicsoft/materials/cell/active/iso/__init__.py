r"""Isotropic active cell stress with a step-wise contractile power.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .law import ActivePowerConfig, Constitutive, Parameters

__all__ = [
	"ActivePowerConfig",
	"Constitutive",
	"Parameters",
]
