r"""Incompressible neo-Hookean law :math:`\Psi = C_1(I_C - d) - p(J - 1)` (mixed formulation)."""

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
	r"""Wrap a float in a ``dolfin.Constant``; return ``dolfin`` coefficients unchanged."""
	if isinstance(value, (dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction)):
		return value
	return dolfin.Constant(value)


@dataclass(slots=True, frozen=True)
class IncompressibleParameters(MaterialParameters):
	r"""Parameter :math:`C_1 = \mu/2` and pressure :math:`p` of the incompressible neo-Hookean energy.

	:math:`p` is the Lagrange multiplier of :math:`J = 1`: pass the pressure unknown of the mixed space.

	Attributes:
	    c1: :math:`C_1` (floats become ``dolfin.Constant``).
	    p: Hydrostatic pressure :math:`p` (``Function`` or ``Argument``), left untouched.
	    mu: Read-only, shear modulus :math:`\mu = 2 C_1`.
	"""

	c1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	p: Any  # FEniCS Function or Argument representing the pressure unknown

	def __post_init__(self) -> None:
		r"""Convert a float ``c1`` to ``dolfin.Constant`` (UFL-compatible)."""
		object.__setattr__(self, "c1", _as_coefficient(self.c1))
		# Note: 'p' is a Lagrange multiplier from the solver, it stays untouched.

	@property
	def mu(self) -> float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction:
		r"""Shear modulus :math:`\mu = 2 C_1`."""
		return shear_modulus_from_c1(self.c1)

	@classmethod
	def from_shear_modulus(
		cls,
		mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		p: Any,
	) -> "IncompressibleParameters":
		r"""Build from the shear modulus, :math:`C_1 = \mu/2`."""
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1, p=p)

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		p: Any,
	) -> "IncompressibleParameters":
		r"""Build from Young's modulus and Poisson's ratio, :math:`C_1 = \frac{E}{4(1+\nu)}`."""
		mu = lame_mu_from_young_poisson(young, poisson)
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1, p=p)


class Incompressible(ConstitutiveLaw[IncompressibleParameters]):
	r"""Incompressible neo-Hookean energy on the full invariant :math:`I_C` (not the isochoric one).

	.. math::
		\Psi = C_1 (I_C - d) - p (J - 1), \qquad \mathbf{S} = 2 C_1 \mathbf{I} - p J \mathbf{C}^{-1}
	"""

	def __init__(self, kinematics: Kinematics, parameters: IncompressibleParameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		r"""Strain energy density :math:`\Psi`."""
		c1 = self._parameters.c1
		p = self._parameters.p
		dim = self._kinematics.dim
		ic = self._kinematics.IC
		j = self._kinematics.J

		# Psi = C1 * (I_c - d) - p * (J - 1)
		return c1 * (ic - dim) - p * (j - 1)

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
		c1 = self._parameters.c1
		p = self._parameters.p
		j = self._kinematics.J
		i_tensor = self._kinematics.I
		c_inv = self._kinematics.C_inv

		# S = 2 * C1 * I - p * J * C^-1
		return 2 * c1 * i_tensor - p * j * c_inv

	@cached_property
	def pk1(self) -> dolfin.Form:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J

	@cached_property
	def pk2_zz(self) -> dolfin.Form | dolfin.Constant:
		r"""Out-of-plane stress :math:`S_{zz} = 2 C_1 - p J` in 2D plane strain (:math:`C_{zz} = 1`); 0 in 3D."""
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
