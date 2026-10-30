r"""Log-quadratic volumetric penalty :math:`\Psi_{vol} = \frac{\kappa}{2}(\ln J)^2`."""

from functools import cached_property
from typing import cast

import dolfin
from dolfin_mech.kinematics import Kinematics
from ufl_legacy.core.expr import Expr as UflExpr

from ..materials import ConstitutiveLaw
from .parameters import VolumetricPenaltyParameters


class LogQuadraticVolumetricPenalty(ConstitutiveLaw[VolumetricPenaltyParameters]):
	r"""Log-quadratic volumetric penalty for near-incompressibility.

	.. math::
		\Psi_{vol} = \frac{\kappa}{2} (\ln J)^2, \qquad \mathbf{S} = \kappa \ln J\, \mathbf{C}^{-1}
	"""

	def __init__(self, kinematics: Kinematics, parameters: VolumetricPenaltyParameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with :math:`\kappa` from ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> UflExpr:
		r"""Strain energy density :math:`\Psi_{vol}`."""
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return cast(UflExpr, (kappa / 2) * (dolfin.ln(j)) ** 2)

	@cached_property
	def pk2(self) -> UflExpr:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
		# S = 2 * dPsi/dC = dPsi/dJ * J * C^-1 = kappa * (ln(J) / J) * J * C^-1
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return cast(UflExpr, kappa * dolfin.ln(j) * self._kinematics.C_inv)

	@cached_property
	def pk1(self) -> UflExpr:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> UflExpr:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
