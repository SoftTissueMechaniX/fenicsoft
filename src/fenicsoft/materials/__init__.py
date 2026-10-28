r"""Material parameters, constitutive laws and moduli conversions.

* :mod:`iso`: isotropic hyperelastic laws (neo-Hooke, Kirchhoff, exponential).
* :mod:`volumetric`: volumetric penalties :math:`\Psi_{vol}(J)` (compaction point included).
* :mod:`~fenicsoft.materials.permeability`: hydraulic conductivity :math:`k(\phi_\ell)/\eta` and
  :math:`\mathbf K_L`.
* :mod:`~fenicsoft.materials.saturated_mixture`: mixture kinematics :math:`J_{\min}, \Phi_\ell, \phi_\ell, \phi_s`.
* :mod:`~fenicsoft.materials.domain_fields`: indicators :math:`\chi_T` (DG0) and :math:`\chi_T^{int}` (CG1) of tagged
  subdomains (piecewise data).
* :mod:`cell`: active cell stress; ``cell_fraction``: cell volume fraction fields.
* :mod:`orientation`: fiber direction :math:`\mathbf{f}_0`.
* :mod:`parameters_conversions`: :math:`E, \nu, \lambda, \mu, \kappa` conversions.

Laws sum with ``+`` into a :class:`~fenicsoft.materials.materials.CompositeConstitutiveLaw`.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import cell, domain_fields, iso, orientation, permeability, saturated_mixture, volumetric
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
	"domain_fields",
	"CompositeParameters",
	"ConstitutiveLaw",
	"CompositeConstitutiveLaw",
	"fiber_orientation",
	"fiber_orientation_planar",
	"orientation",
	"permeability",
	"get_longitudinal_modulus_young_poisson",
	"iso",
	"lame_lambda_from_young_poisson",
	"lame_mu_from_young_poisson",
	"MaterialParameters",
	"poisson_from_lame",
	"saturated_mixture",
	"shear_modulus_from_c1",
	"volumetric",
	"young_from_lame",
]
