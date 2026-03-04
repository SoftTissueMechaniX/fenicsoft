"""Material parameter utilities for ANR ROSALY.

This sub-package provides functions to calculate and convert elastic material
properties, such as Young's modulus, Poisson's ratio, and longitudinal moduli.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .holzapfel_gasser_ogden import HolzapfelGasserOgden
from .kirchhoff import Kirchhoff
from .materials import material_factory
from .parameters import get_longitudinal_modulus_young_poisson

__all__ = [
	"get_longitudinal_modulus_young_poisson",
	"HolzapfelGasserOgden",
	"Kirchhoff",
	"material_factory",
]
