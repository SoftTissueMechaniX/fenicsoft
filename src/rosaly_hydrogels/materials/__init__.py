"""Material utilities for ANR ROSALY.

This sub-package provides functions to calculate and convert elastic material
properties, such as Young's modulus, Poisson's ratio, and longitudinal moduli and provides the
constitutive laws.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import exponential, neo_hooke, volumetric
from .holzapfel_gasser_ogden import HgoParameters, HolzapfelGasserOgden
from .kirchhoff import Kirchhoff, KirchhoffParameters
from .materials import CompositeConstitutiveLaw, CompositeParameters, ConstitutiveLaw, MaterialParameters
from .parameters_conversions import (
	bulk_modulus_from_lame,
	bulk_modulus_from_young_poisson,
	c1_from_shear_modulus,
	get_longitudinal_modulus_young_poisson,
	lame_lambda_from_young_poisson,
	lame_mu_from_young_poisson,
	poisson_from_lame,
	shear_modulus_from_c1,
	young_from_lame,
)

__all__ = [
	"bulk_modulus_from_lame",
	"bulk_modulus_from_young_poisson",
	"c1_from_shear_modulus",
	"CompositeParameters",
	"ConstitutiveLaw",
	"CompositeConstitutiveLaw",
	"exponential",
	"get_longitudinal_modulus_young_poisson",
	"HgoParameters",
	"HolzapfelGasserOgden",
	"Kirchhoff",
	"KirchhoffParameters",
	"lame_lambda_from_young_poisson",
	"lame_mu_from_young_poisson",
	"MaterialParameters",
	"neo_hooke",
	"poisson_from_lame",
	"shear_modulus_from_c1",
	"volumetric",
	"young_from_lame",
]
