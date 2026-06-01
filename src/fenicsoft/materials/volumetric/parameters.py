"""Material parameters for volumetric penalty laws."""

from dataclasses import dataclass

import dolfin

from ..materials import MaterialParameters
from ..parameters_conversions import (
	bulk_modulus_from_lame,
	bulk_modulus_from_young_poisson,
)


@dataclass(slots=True, frozen=True)
class VolumetricPenaltyParameters(MaterialParameters):
	"""Parameters for enforcing near-incompressibility.

	Example:
	    params = VolumetricPenaltyParameters(kappa=1e6)
	    params = VolumetricPenaltyParameters.from_young_poisson(young=210e9, poisson=0.49)
	    params = VolumetricPenaltyParameters.from_lame(lame_lambda=215e3, lame_mu=1356)

	Attributes:
	    kappa: Bulk modulus (volumetric penalty parameter).
	"""

	kappa: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction

	@classmethod
	def from_young_poisson(
		cls,
		young: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		poisson: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "VolumetricPenaltyParameters":
		"""Factory method to create parameters from Young's Modulus and Poisson ratio."""
		kappa = bulk_modulus_from_young_poisson(young, poisson)
		return cls(kappa=kappa)

	@classmethod
	def from_lame(
		cls,
		lame_lambda: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
		lame_mu: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction,
	) -> "VolumetricPenaltyParameters":
		"""Factory method to create parameters from Lamé parameters."""
		kappa = bulk_modulus_from_lame(lame_lambda, lame_mu)
		return cls(kappa=kappa)
