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

from . import cell, iso, orientation, volumetric
from . import cell_fraction_factory_methods as cell_fraction
from .materials import CompositeConstitutiveLaw, CompositeParameters, ConstitutiveLaw, MaterialParameters
from .orientation import generic as fiber_orientation
from .orientation import planar as fiber_orientation_planar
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
	"cell",
	"cell_fraction",
	"CompositeParameters",
	"ConstitutiveLaw",
	"CompositeConstitutiveLaw",
	"fiber_orientation",
	"fiber_orientation_planar",
	"orientation",
	"get_longitudinal_modulus_young_poisson",
	"iso",
	"lame_lambda_from_young_poisson",
	"lame_mu_from_young_poisson",
	"MaterialParameters",
	"poisson_from_lame",
	"shear_modulus_from_c1",
	"volumetric",
	"young_from_lame",
]
