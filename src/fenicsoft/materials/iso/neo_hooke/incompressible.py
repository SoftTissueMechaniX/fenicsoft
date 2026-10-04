"""Implementation of the strictly Incompressible Neo-Hookean material law."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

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
class IncompressibleParameters(MaterialParameters):
	"""Material parameters for the strictly Incompressible Neo-Hookean energy.

	Note:
		Because this is a strictly incompressible formulation, the hydrostatic
		pressure 'p' (Lagrange multiplier) must be provided from the mixed solver space.

	Example:
	    material_param = IncompressibleParameters.from_shear_modulus(mu=1356, p=pressure_func)
	    material_param = IncompressibleParameters(c1=678, p=pressure_func)

	Attributes:
	    c1: The C1 material constant (equal to mu / 2).
	    p: The hydrostatic pressure field (Lagrange multiplier from FEniCS).
	    mu (read-only property): Shear modulus, computed from C1.
	"""

	c1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	p: Any  # FEniCS Function or Argument representing the pressure unknown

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
		p: Any,
	) -> "IncompressibleParameters":
		"""Factory method to create parameters directly from the shear modulus."""
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1, p=p)

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		p: Any,
	) -> "IncompressibleParameters":
		"""Factory method to create parameters from Young's Modulus and Poisson ratio."""
		mu = lame_mu_from_young_poisson(young, poisson)
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1, p=p)


class Incompressible(ConstitutiveLaw[IncompressibleParameters]):
	r"""Class representing a strictly Incompressible Neo-Hookean material.

	This formulation uses a Lagrange multiplier (p) to enforce the incompressibility
	constraint (J = 1). It uses the standard invariant I_C (not the isochoric one).

	The strain energy density is defined as:

	.. math::
	   \Psi = C_1 (I_C - d) - p(J - 1)

	Where :math:`I_C` is the first invariant of the right Cauchy-Green tensor,
	and :math:`p` is the hydrostatic pressure.
	"""

	def __init__(self, kinematics: Kinematics, parameters: IncompressibleParameters, name: str | None = None):
		"""Initializes the Incompressible Neo-Hookean material."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		"""Strain energy density functional (Psi)."""
		c1 = self._parameters.c1
		p = self._parameters.p
		dim = self._kinematics.dim
		ic = self._kinematics.IC
		j = self._kinematics.J

		# Psi = C1 * (I_c - d) - p * (J - 1)
		return c1 * (ic - dim) - p * (j - 1)

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S)."""
		c1 = self._parameters.c1
		p = self._parameters.p
		j = self._kinematics.J
		i_tensor = self._kinematics.I
		c_inv = self._kinematics.C_inv

		# S = 2 * C1 * I - p * J * C^-1
		return 2 * c1 * i_tensor - p * j * c_inv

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
		"""Out-of-plane Second Piola-Kirchhoff stress (Only meaningful in 2D Plane Strain)."""
		c1 = self._parameters.c1
		p = self._parameters.p
		dim = self._kinematics.dim
		j = self._kinematics.J

		# Plane deformation, C_zz = 1, donc C^-1_zz = 1.
		# S_zz = 2 * C1 * 1 - p * J * 1
		if dim == 2:
			return 2 * c1 - p * j
		else:
			return dolfin.Constant(0.0)
