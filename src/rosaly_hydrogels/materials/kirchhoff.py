"""Re-implementation of Kirchhoff elastic material law from dolfin_mech.

This implementation does not requires the material parameters to be constants.
"""

from dataclasses import dataclass

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.materials.elastic import ElasticMaterial

from .materials import MaterialParameters


@dataclass(slots=True, frozen=True)
class KirchhoffParameters(MaterialParameters):
	"""Material parameters for the Kirchhoff energy.

	Accepts either (young, poisson) or (lame_lambda, lame_mu).

	Attributes:
			young (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None): Young modulus.
			poisson (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None): Poisson ratio.
			lame_lambda (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None):
			   First Lamé parameter (calculated).
			lame_mu (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None):
			   Second Lamé parameter / Shear modulus (calculated).
	"""

	young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None
	poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None
	lame_lambda: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None
	lame_mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None

	def __post_init__(self) -> None:
		"""Determines Lamé coefficients based on provided inputs."""
		if self.lame_lambda is not None and self.lame_mu is not None:
			# Rien à calculer, on garde les valeurs fournies.
			# On pourrait optionnellement calculer E et nu ici si besoin.
			return

		if self.young is not None and self.poisson is not None:
			mu = self.young / (2.0 * (1.0 + self.poisson))
			lmbda = (self.young * self.poisson) / ((1.0 + self.poisson) * (1.0 - 2.0 * self.poisson))
			object.__setattr__(self, "lame_mu", mu)
			object.__setattr__(self, "lame_lambda", lmbda)
			return

		raise ValueError("You must provide either (young AND poisson) or (lame_lambda AND lame_mu).")


class Kirchhoff(ElasticMaterial):
	r"""Class representing a standard St. Venant-Kirchhoff elastic material.

	This model extends linear elasticity to large deformations by using the Green-Lagrange
	strain tensor :math:`\mathbf{E}` in the strain energy density function.

	The strain energy density is defined as:

	.. math::
	    \Psi = \frac{\lambda}{2} tr(\mathbf{E})^2 + \mu tr(\mathbf{E}^2)

	Attributes:
	    ener (UFL expression): Strain energy density.
	    pk2 (UFL expression): Second Piola-Kirchhoff stress tensor.
	    pk1 (UFL expression): First Piola-Kirchhoff stress tensor.
	    cauchy (UFL expression): Cauchy stress tensor.

	Args:
		kinematics (Kinematics): Kinematics object containing deformation tensors.
		parameters (KirchhoffParameters): Dictionary containing the parameters 'lambda' and 'mu'.
	"""

	def __init__(self, kinematics: Kinematics, parameters: KirchhoffParameters):
		"""Initializes the KirchhoffElasticMaterial."""
		lmbda = parameters.lame_lambda
		mu = parameters.lame_mu

		self.ener = (lmbda / 2) * dolfin.tr(kinematics.E) ** 2 + mu * dolfin.inner(kinematics.E, kinematics.E)

		self.pk2 = lmbda * dolfin.tr(kinematics.E) * kinematics.I + 2 * mu * kinematics.E

		self.pk1 = kinematics.F * self.pk2

		self.cauchy = self.pk1 * kinematics.F.T / kinematics.J
