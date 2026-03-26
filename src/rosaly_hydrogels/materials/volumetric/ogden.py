"""Implementation of the Ogden Volumetric Penalty material law."""

from functools import cached_property

import dolfin
from dolfin_mech.kinematics import Kinematics

from ..materials import ConstitutiveLaw
from .parameters import VolumetricPenaltyParameters


class OgdenVolumetricPenalty(ConstitutiveLaw[VolumetricPenaltyParameters]):
	r"""Ogden-type volumetric penalty for near-incompressibility.

	.. math::
	   \Psi_{vol} = \frac{\kappa}{4} (J^2 - 1 - 2\ln J)

	Note: The factor 1/4 ensures that the effective bulk modulus at J=1 is exactly kappa.
	"""

	def __init__(self, kinematics: Kinematics, parameters: VolumetricPenaltyParameters, name: str | None = None):
		"""Initializes the ogden volumetric penalty material law."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		"""Strain energy density functional (Psi)."""
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return (kappa / 4) * (j**2 - 1 - 2 * dolfin.ln(j))

	@cached_property
	def pk2(self) -> dolfin.Form:
		"""Second Piola-Kirchhoff stress tensor (S)."""
		# dPsi/dJ = (kappa/4) * (2J - 2/J) = (kappa/2) * (J - 1/J)
		# S = dPsi/dJ * J * C^-1 = (kappa/2) * (J^2 - 1) * C^-1
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return (kappa / 2) * (j**2 - 1) * self._kinematics.C_inv

	@cached_property
	def pk1(self) -> dolfin.Form:
		"""First Piola-Kirchhoff stress tensor (P)."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		"""Cauchy stress tensor (sigma)."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
