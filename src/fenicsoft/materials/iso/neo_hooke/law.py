"""Implementation of the Isochoric Neo-Hookean material law."""

from dataclasses import dataclass
from functools import cached_property

import dolfin
from dolfin_mech.kinematics import Kinematics

from ...materials import ConstitutiveLaw, MaterialParameters
from ...parameters_conversions import (
	c1_from_shear_modulus,
	lame_mu_from_young_poisson,
	shear_modulus_from_c1,
)


def _as_coefficient(
	value: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
) -> dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
	"""Helper to convert a float to a dolfin.Constant, keeping FEniCS objects unchanged."""
	if isinstance(value, (dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction)):
		return value
	return dolfin.Constant(value)


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	"""Material parameters for the Isochoric Neo-Hookean energy.

	Example:
		material_param = IsochoricParameters.from_young_poisson(young=210e9, poisson=0.3)
		material_param = IsochoricParameters.from_shear_modulus(mu=1356)
		material_param = IsochoricParameters(c1=678)

	Attributes:
		c1: The C1 material constant (equal to mu / 2).
		mu (read-only property): Shear modulus, computed from C1.
	"""

	c1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

	def __post_init__(self) -> None:
		"""Ensure c1 is strictly a UFL-compatible coefficient."""
		object.__setattr__(self, "c1", _as_coefficient(self.c1))
		# Note: 'p' is a Lagrange multiplier from the solver, it stays untouched.

	@property
	def mu(self) -> float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
		"""Calculate the shear modulus: mu = 2 * C1."""
		return shear_modulus_from_c1(self.c1)

	@classmethod
	def from_shear_modulus(
		cls,
		mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "Parameters":
		"""Factory method to create parameters directly from the shear modulus."""
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1)

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "Parameters":
		"""Factory method to create parameters from Young's Modulus and Poisson ratio."""
		# On extrait d'abord le module de cisaillement, puis on calcule C1
		mu = lame_mu_from_young_poisson(young, poisson)
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1)


class Constitutive(ConstitutiveLaw[Parameters]):
	r"""Class representing a Isochoric Neo-Hookean material.

	This formulation represents the isochoric (decoupled) part of the Neo-Hookean
	strain energy density, generalized for arbitrary spatial dimensions (d).

	The strain energy density is defined as:

	.. math::
	   \Psi = C_1 (\bar{I}_C - d)

	Where :math:`\bar{I}_C = J^{-2/d} I_C` is the first invariant of the isochoric
	right Cauchy-Green deformation tensor.
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		"""Initializes the Isochoric Neo-Hookean material."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		"""Strain energy density functional (Psi)."""
		c1 = self._parameters.c1
		dim = self._kinematics.dim
		ic_bar = self._kinematics.IC_bar

		return c1 * (ic_bar - dim)

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S)."""
		c1 = self._parameters.c1
		dim = self._kinematics.dim
		j = self._kinematics.J
		ic = self._kinematics.IC
		i_tensor = self._kinematics.I
		c_inv = self._kinematics.C_inv

		# S = 2 * C1 * J^(-2/d) * (I - (1/d) * I_c * C^-1)
		return 2 * c1 * (j ** (-2 / dim)) * (i_tensor - (1 / dim) * ic * c_inv)

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor (P)."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor (sigma)."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J

	@cached_property
	def pk2_zz(self) -> dolfin.Form | dolfin.Constant:
		"""Out-of-plane Second Piola-Kirchhoff stress (Only meaningful in 2D Plane Strain).

		This is provided as an extra property outside the base interface.
		"""
		c1 = self._parameters.c1
		dim = self._kinematics.dim
		j = self._kinematics.J
		ic = self._kinematics.IC

		if dim == 2:
			return 2 * c1 * (j ** (-2 / dim)) * (1 - (ic + 1) / 3)
		else:
			return dolfin.Constant(0.0)
