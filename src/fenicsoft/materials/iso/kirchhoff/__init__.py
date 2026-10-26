r"""Saint Venant-Kirchhoff law with field-valued Lamé parameters.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .law import Constitutive, Parameters

__all__ = [
	"Constitutive",
	"Parameters",
]
