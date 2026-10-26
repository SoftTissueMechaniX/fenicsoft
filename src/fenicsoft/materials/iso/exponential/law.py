r"""Isotropic exponential law (isotropic, isochoric part of the HGO model)."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import dolfin
from dolfin_mech.kinematics import Kinematics

from ...materials import ConstitutiveLaw, MaterialParameters


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	r"""Parameters of the isotropic exponential energy.

	Attributes:
	    k1: Stress-like parameter :math:`k_1` (Pa).
	    k2: Dimensionless stiffening parameter :math:`k_2`.
	"""

	k1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	k2: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction


class Constitutive(ConstitutiveLaw[Parameters]):
	r"""Isochoric exponential stiffening energy, :math:`d` the spatial dimension.

	.. math::
		\Psi = \frac{k_1}{2 k_2} \left(e^{k_2 (\bar{I}_C - d)} - 1\right), \qquad
		\mathbf{S} = k_1 e^{k_2 (\bar{I}_C - d)} J^{-2/d} \left(\mathbf{I} - \tfrac{1}{d} I_C \mathbf{C}^{-1}\right)
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form | Any:
		r"""Strain energy density :math:`\Psi`."""
		k1 = self._parameters.k1
		k2 = self._parameters.k2
		dim = self._kinematics.dim
		ic_bar = self._kinematics.IC_bar

		return (k1 / (2 * k2)) * (dolfin.exp(k2 * (ic_bar - dim)) - 1)

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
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
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
