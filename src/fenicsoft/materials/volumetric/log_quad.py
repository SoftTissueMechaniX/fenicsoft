"""Implementation of the Logarithmic-Quadratic Volumetric Penalty material law."""

from functools import cached_property
from typing import Any

import dolfin
from dolfin_mech.kinematics import Kinematics

from ..materials import ConstitutiveLaw
from .parameters import VolumetricPenaltyParameters


class LogQuadraticVolumetricPenalty(ConstitutiveLaw[VolumetricPenaltyParameters]):
	r"""Logarithmic-Quadratic volumetric penalty for near-incompressibility.

	.. math::
	   \Psi_{vol} = \frac{\kappa}{2} (\ln J)^2
	"""

	def __init__(self, kinematics: Kinematics, parameters: VolumetricPenaltyParameters, name: str | None = None):
		"""Initializes the LogQuadratic volumetric penalty material law."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form | Any:
		"""Strain energy density functional (Psi)."""
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return (kappa / 2) * (dolfin.ln(j)) ** 2

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S)."""
		# S = 2 * dPsi/dC = dPsi/dJ * J * C^-1 = kappa * (ln(J) / J) * J * C^-1
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return kappa * dolfin.ln(j) * self._kinematics.C_inv

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor (P)."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor (sigma)."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
