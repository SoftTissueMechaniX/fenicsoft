r"""Isochoric neo-Hookean law :math:`\Psi = C_1(\bar{I}_C - d)`."""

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
	r"""Wrap a float in a ``dolfin.Constant``; return ``dolfin`` coefficients unchanged."""
	if isinstance(value, (dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction)):
		return value
	return dolfin.Constant(value)


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	r"""Parameter :math:`C_1 = \mu/2` of the isochoric neo-Hookean energy.

	Also built by :meth:`from_shear_modulus` or :meth:`from_young_poisson`.

	Attributes:
	    c1: :math:`C_1` (floats become ``dolfin.Constant``).
	    mu: Read-only, shear modulus :math:`\mu = 2 C_1`.
	"""

	c1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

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
	) -> "Parameters":
		r"""Build from the shear modulus, :math:`C_1 = \mu/2`."""
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1)

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "Parameters":
		r"""Build from Young's modulus and Poisson's ratio, :math:`C_1 = \frac{E}{4(1+\nu)}`."""
		# On extrait d'abord le module de cisaillement, puis on calcule C1
		mu = lame_mu_from_young_poisson(young, poisson)
		c1 = c1_from_shear_modulus(mu)
		return cls(c1=c1)


class Constitutive(ConstitutiveLaw[Parameters]):
	r"""Isochoric (decoupled) neo-Hookean energy in dimension :math:`d`.

	.. math::
		\Psi = C_1 (\bar{I}_C - d), \quad \bar{I}_C = J^{-2/d} I_C, \qquad
		\mathbf{S} = 2 C_1 J^{-2/d} \left(\mathbf{I} - \tfrac{1}{d} I_C \mathbf{C}^{-1}\right)

	Combine with a volumetric penalty (:mod:`fenicsoft.materials.volumetric`) for compressibility.
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		r"""Strain energy density :math:`\Psi`."""
		c1 = self._parameters.c1
		dim = self._kinematics.dim
		ic_bar = self._kinematics.IC_bar

		return c1 * (ic_bar - dim)

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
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
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J

	@cached_property
	def pk2_zz(self) -> dolfin.Form | dolfin.Constant:
		r"""Out-of-plane stress :math:`S_{zz}` in 2D plane strain (0 in 3D); extra to the base interface.

		Evaluated with the 3D isochoric energy :math:`C_1(J^{-2/3} I_C^{3D} - 3)` at :math:`C_{zz} = 1`, so
		:math:`I_C^{3D} = I_C + 1` and :math:`J^{3D} = J` (same formula as ``dolfin_mech``'s plane-strain
		``NeoHookean``):

		.. math::
			S_{zz} = 2 C_1 J^{-2/3} \left(1 - \tfrac{I_C + 1}{3}\right)

		The in-plane :attr:`pk2` uses the :math:`d = 2` isochoric energy (:math:`J^{-1}`, factor :math:`1/2`),
		which has no out-of-plane component: :math:`S_{zz}` is the plane-strain post-processing value of the 3D law
		and is not derived from the 2D energy.
		"""
		c1 = self._parameters.c1
		dim = self._kinematics.dim
		j = self._kinematics.J
		ic = self._kinematics.IC

		if dim == 2:
			return 2 * c1 * (j ** (-2 / 3)) * (1 - (ic + 1) / 3)
		else:
			return dolfin.Constant(0.0)
