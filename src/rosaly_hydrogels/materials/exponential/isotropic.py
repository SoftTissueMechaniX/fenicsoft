"""Implementation of the Isotropic Exponential (isochoric HGO) material law."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import dolfin
from dolfin_mech.kinematics import Kinematics

from ..materials import ConstitutiveLaw, MaterialParameters


@dataclass(slots=True, frozen=True)
class IsotropicExponentialParameters(MaterialParameters):
	"""Material parameters for the Isotropic Exponential energy.

	Attributes:
	    k1: Stress-like material parameter (Pa).
	    k2: Dimensionless material parameter controlling the nonlinearity.
	"""

	k1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	k2: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction


class IsotropicExponential(ConstitutiveLaw[IsotropicExponentialParameters]):
	r"""Isotropic part of the Holzapfel-Gasser-Ogden (HGO) model.

	This represents a purely isochoric material law with exponential stiffening.

	.. math::
	   \Psi = \frac{k_1}{2 k_2} \left(\exp\left(k_2 \left(\bar{I}_C - d \right) \right) - 1 \right)
	"""

	def __init__(self, kinematics: Kinematics, parameters: IsotropicExponentialParameters, name: str | None = None):
		"""Initializes the Isotropic Exponential material law."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form | Any:
		"""Strain energy density functional (Psi)."""
		k1 = self._parameters.k1
		k2 = self._parameters.k2
		dim = self._kinematics.dim
		ic_bar = self._kinematics.IC_bar

		return (k1 / (2 * k2)) * (dolfin.exp(k2 * (ic_bar - dim)) - 1)

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S)."""
		k1 = self._parameters.k1
		k2 = self._parameters.k2
		dim = self._kinematics.dim
		j = self._kinematics.J
		ic = self._kinematics.IC
		ic_bar = self._kinematics.IC_bar
		i_tensor = self._kinematics.I
		c_inv = self._kinematics.C_inv

		# S_iso = k1 * exp(k2 * (Ic_bar - d)) * J^(-2/d) * (I - (1/d) * Ic * C^-1)
		return k1 * dolfin.exp(k2 * (ic_bar - dim)) * (j ** (-2 / dim)) * (i_tensor - (1 / dim) * ic * c_inv)

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor (P)."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor (sigma)."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
