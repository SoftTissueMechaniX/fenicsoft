r"""Isochoric exponential law of Demiray type, :math:`\Psi = \frac{k_1}{2k_2}(e^{k_2(\bar I_C - d)} - 1)`.

Isotropic term of the Holzapfel-Ogden (2009) myocardium model; in the original HGO model (2000) the isotropic
matrix is neo-Hookean and the exponential acts on the fibre invariants only.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import cast

import dolfin
from dolfin_mech.kinematics import Kinematics
from ufl_legacy.core.expr import Expr as UflExpr

from ...materials import ConstitutiveLaw, MaterialParameters


@dataclass(slots=True, frozen=True)
class Parameters(MaterialParameters):
	r"""Parameters of the isotropic exponential (Demiray-type) energy.

	Attributes:
	    k1: Stress-like parameter :math:`k_1` (Pa); the small-strain shear modulus is :math:`\mu = k_1`.
	    k2: Dimensionless stiffening parameter :math:`k_2 > 0` (it divides :math:`\Psi`).

	Raises:
	    ValueError: If ``k2`` is a number or a scalar ``dolfin.Constant`` with :math:`k_2 \le 0`. Spatial fields
	        (``Function``/``MultiMeshFunction``) are not checked.
	"""

	k1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	k2: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

	def __post_init__(self) -> None:
		r"""Check :math:`k_2 > 0` when its value is known at construction (number or scalar ``Constant``)."""
		if isinstance(self.k2, (int, float)):
			k2_value = float(self.k2)
		elif isinstance(self.k2, dolfin.Constant) and self.k2.value_size() == 1:
			k2_value = float(self.k2)
		else:
			return
		if k2_value <= 0.0:
			raise ValueError(f"The exponential law requires k2 > 0 (got k2 = {k2_value}).")


class Constitutive(ConstitutiveLaw[Parameters]):
	r"""Isochoric exponential stiffening energy of Demiray type, :math:`d` the spatial dimension.

	Isotropic term of the Holzapfel-Ogden (2009) myocardium model. In the original Holzapfel-Gasser-Ogden (HGO, 2000)
	model the isotropic matrix is neo-Hookean and the exponential acts on the fibre invariants only (:math:`\bar{I}_4`
	in the original paper, :math:`I_4` in many later implementations). Here the exponential acts on
	:math:`\bar{I}_C`. It reduces to neo-Hooke with :math:`\mu = k_1` as :math:`k_2 \to 0`.

	.. math::
		\Psi = \frac{k_1}{2 k_2} \left(e^{k_2 (\bar{I}_C - d)} - 1\right), \qquad
		\mathbf{S} = k_1 e^{k_2 (\bar{I}_C - d)} J^{-2/d} \left(\mathbf{I} - \tfrac{1}{d} I_C \mathbf{C}^{-1}\right)
	"""

	def __init__(self, kinematics: Kinematics, parameters: Parameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> UflExpr:
		r"""Strain energy density :math:`\Psi`."""
		k1 = self._parameters.k1
		k2 = self._parameters.k2
		dim = self._kinematics.dim
		ic_bar = self._kinematics.IC_bar

		return cast(UflExpr, (k1 / (2 * k2)) * (dolfin.exp(k2 * (ic_bar - dim)) - 1))

	@cached_property
	def pk2(self) -> UflExpr:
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
		stiffening = k1 * dolfin.exp(k2 * (ic_bar - dim))
		return cast(UflExpr, stiffening * (j ** (-2 / dim)) * (i_tensor - (1 / dim) * ic * c_inv))

	@cached_property
	def pk1(self) -> UflExpr:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> UflExpr:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
