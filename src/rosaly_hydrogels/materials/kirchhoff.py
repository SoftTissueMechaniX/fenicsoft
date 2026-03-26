"""Re-implementation of Kirchhoff elastic material law from dolfin_mech.

This implementation does not requires the material parameters to be constants.
"""

from dataclasses import dataclass
from functools import cached_property

import dolfin
from dolfin_mech.kinematics import Kinematics

from .materials import ConstitutiveLaw, MaterialParameters
from .parameters_conversions import (
	lame_lambda_from_young_poisson,
	lame_mu_from_young_poisson,
	poisson_from_lame,
	young_from_lame,
)


@dataclass(slots=True, frozen=True)
class KirchhoffParameters(MaterialParameters):
	"""Material parameters for the Kirchhoff energy.

	Accepts either (young, poisson) or (lame_lambda, lame_mu).

	How to use:
		- material_param = KirchhoffParameters.from_young_poisson(young=210e9, poisson=0.3)
		- material_param = KirchhoffParameters(lame_lambda=215e3, lame_mu=1356)

	Attributes:
			lame_lambda (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None):
			   First Lamé parameter.
			lame_mu (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction | None = None):
			   Second Lamé parameter / Shear modulus.
			young (read-only property): Young modulus, computed from Lamé parameters.
			poisson (read-only property): Poisson ratio, computed from Lamé parameters.
	"""

	lame_lambda: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	lame_mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

	@property
	def young(self) -> float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
		"""Calculate Young's modulus: E = mu * (3*lambda + 2*mu) / (lambda + mu)."""
		return young_from_lame(self.lame_lambda, self.lame_mu)

	@property
	def poisson(self) -> float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
		"""Calculate Poisson ratio: nu = lambda / (2 * (lambda + mu))."""
		return poisson_from_lame(self.lame_lambda, self.lame_mu)

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "KirchhoffParameters":
		"""Factory method to create parameters from Young's Modulus and Poisson ratio."""
		mu = lame_mu_from_young_poisson(young, poisson)
		lmbda = lame_lambda_from_young_poisson(young, poisson)
		return cls(lame_lambda=lmbda, lame_mu=mu)


class Kirchhoff(ConstitutiveLaw[KirchhoffParameters]):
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
		parameters (KirchhoffParameters): Data container with Lamé parameters.
		name (Optional string): precise a name for composites.
	"""

	def __init__(self, kinematics: Kinematics, parameters: KirchhoffParameters, name: str | None = None):
		"""Initializes the KirchhoffElasticMaterial."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		"""Strain energy density functional."""
		lmbda = self._parameters.lame_lambda
		mu = self._parameters.lame_mu
		gl_strain = self._kinematics.E

		return (lmbda / 2) * dolfin.tr(gl_strain) ** 2 + mu * dolfin.inner(gl_strain, gl_strain)

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor."""
		lmbda = self._parameters.lame_lambda
		mu = self._parameters.lame_mu
		gl_strain = self._kinematics.E
		identity = self._kinematics.I

		return lmbda * dolfin.tr(gl_strain) * identity + 2 * mu * gl_strain

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
