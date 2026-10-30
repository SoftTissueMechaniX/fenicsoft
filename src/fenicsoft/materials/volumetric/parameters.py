r"""Bulk modulus :math:`\kappa` of the volumetric penalty laws."""

from dataclasses import dataclass

import dolfin

from ...ufl_functions import as_coefficient
from ..materials import MaterialParameters
from ..parameters_conversions import (
	bulk_modulus_from_lame,
	bulk_modulus_from_young_poisson,
)


@dataclass(slots=True, frozen=True)
class VolumetricPenaltyParameters(MaterialParameters):
	r"""Bulk modulus of a volumetric penalty, given directly or from (E, nu) / Lamé.

	Attributes:
	    kappa: Bulk modulus :math:`\kappa` (penalty parameter; floats become ``dolfin.Constant``).
	"""

	kappa: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

	def __post_init__(self) -> None:
		r"""Convert a float ``kappa`` to ``dolfin.Constant`` (UFL-compatible)."""
		object.__setattr__(self, "kappa", as_coefficient(self.kappa))

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "VolumetricPenaltyParameters":
		r"""Build from Young's modulus and Poisson's ratio, :math:`\kappa = E / (3(1-2\nu))`.

		Args:
		    young: Young's modulus :math:`E`.
		    poisson: Poisson's ratio :math:`\nu`.

		Returns:
		    Volumetric penalty parameters.
		"""
		kappa = bulk_modulus_from_young_poisson(young, poisson)
		return cls(kappa=kappa)

	@classmethod
	def from_lame(
		cls,
		lame_lambda: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		lame_mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "VolumetricPenaltyParameters":
		r"""Build from Lamé parameters, :math:`\kappa = \lambda + 2\mu/3`.

		Args:
		    lame_lambda: First Lamé parameter :math:`\lambda`.
		    lame_mu: Shear modulus :math:`\mu`.

		Returns:
		    Volumetric penalty parameters.
		"""
		kappa = bulk_modulus_from_lame(lame_lambda, lame_mu)
		return cls(kappa=kappa)
