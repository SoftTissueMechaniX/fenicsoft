r"""Ogden volumetric penalty :math:`\Psi_{vol} = \frac{\kappa}{4}(J^2 - 1 - 2\ln J)`."""

from functools import cached_property

import dolfin
from dolfin_mech.kinematics import Kinematics

from ..materials import ConstitutiveLaw
from .parameters import VolumetricPenaltyParameters


class OgdenVolumetricPenalty(ConstitutiveLaw[VolumetricPenaltyParameters]):
	r"""Ogden-type volumetric penalty for near-incompressibility.

	.. math::
		\Psi_{vol} = \frac{\kappa}{4} (J^2 - 1 - 2\ln J), \qquad \mathbf{S} = \frac{\kappa}{2} (J^2 - 1) \mathbf{C}^{-1}

	The factor 1/4 makes the bulk modulus at :math:`J = 1` equal to :math:`\kappa`.
	"""

	def __init__(self, kinematics: Kinematics, parameters: VolumetricPenaltyParameters, name: str | None = None):
		r"""Build the law on ``kinematics`` with :math:`\kappa` from ``parameters``."""
		super().__init__(kinematics, parameters, name=name)

	@cached_property
	def ener(self) -> dolfin.Form:
		r"""Strain energy density :math:`\Psi_{vol}`."""
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return (kappa / 4) * (j**2 - 1 - 2 * dolfin.ln(j))

	@cached_property
	def pk2(self) -> dolfin.Form:
		r"""Second Piola-Kirchhoff stress :math:`\mathbf{S}`."""
		# dPsi/dJ = (kappa/4) * (2J - 2/J) = (kappa/2) * (J - 1/J)
		# S = dPsi/dJ * J * C^-1 = (kappa/2) * (J^2 - 1) * C^-1
		kappa = self._parameters.kappa
		j = self._kinematics.J
		return (kappa / 2) * (j**2 - 1) * self._kinematics.C_inv

	@cached_property
	def pk1(self) -> dolfin.Form:
		r"""First Piola-Kirchhoff stress :math:`\mathbf{P} = \mathbf{F}\mathbf{S}`."""
		return self._kinematics.F * self.pk2

	@cached_property
	def cauchy(self) -> dolfin.Form:
		r"""Cauchy stress :math:`\boldsymbol{\sigma} = \mathbf{P}\mathbf{F}^T / J`."""
		return self.pk1 * self._kinematics.F.T / self._kinematics.J
