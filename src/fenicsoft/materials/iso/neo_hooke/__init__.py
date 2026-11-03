r"""Neo-Hookean laws: isochoric (with a volumetric penalty) and incompressible (mixed, pressure).

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .incompressible import Incompressible, IncompressibleParameters
from .law import Constitutive, Parameters

__all__ = [
	"Constitutive",
	"Incompressible",
	"IncompressibleParameters",
	"Parameters",
]
