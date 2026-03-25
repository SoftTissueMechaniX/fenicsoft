"""Implementation of a material law following the Holzapfel–Gasser–Ogden model."""

from dataclasses import dataclass

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.materials.elastic import ElasticMaterial

from .materials import MaterialParameters


@dataclass(slots=True, frozen=True)
class HgoParameters(MaterialParameters):
	"""Material parameters for the Holzapfel-Gasser-Ogden energy.

	Attributes:
		k1 (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction): Stress-like material parameter.
		k2 (float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction): Dimensionless material parameter.
		kappa (float | dolfin.Constant | dolfin.Function|dolfin.MultiMeshFunction): Bulk modulus for volumetric penalty.
	"""

	k1: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	k2: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction
	kappa: float | dolfin.Constant | dolfin.Function | dolfin.MultiMeshFunction


class HolzapfelGasserOgden(ElasticMaterial):
	r"""Implementation of the material law for the Holzapfel-Gasser-Ogden model.

	This law is characterised by its strain density defined as

	.. math::
		\Psi = \frac{k_1}{2 k_2} \left(\exp\left(k_2 \left(\bar{I}_1 - 3 \right) \right) - 1 \right)
		+ \frac{\kappa}{2} \left(J - 1 \right)^2

	The second Piola-Kirchhoff stress tensor becomes

	.. math::
		\underline{\underline{\mathbb{S}}} = k_1 J^{-2/3} \exp\left(k_2 \left(\bar{I}_1 - 3\right)\right)
		\left(\underline{\underline{\mathbb{I}}} - \frac{1}{3} I_1 \underline{\underline{\mathbb{C}}}^{-1}\right)
		+ \kappa J \left(J - 1\right) \underline{\underline{\mathbb{C}}}^{-1}

	Attributes:
		ener (dolfin.Form): Strain energy density functional.
		pk2 (dolfin.Form): Second Piola-Kirchhoff stress tensor.
		pk1 (dolfin.Form): First Piola-Kirchhoff stress tensor.
		cauchy (dolfin.Form): Cauchy stress tensor.
	"""

	def __init__(self, kinematics: Kinematics, parameters: HgoParameters):
		"""Initialisation method of the class.

		Args:
			kinematics (Kinematics): Object kinematics.
			parameters (HgoParameters): Data container with k1, k2, and kappa values.

		"""
		k_1 = parameters.k1
		k_2 = parameters.k2
		kappa = parameters.kappa

		self.ener = (k_1 / (2 * k_2)) * (dolfin.exp(k_2 * (kinematics.IC_bar - kinematics.dim)) - 1) + (kappa / 2) * (
			kinematics.J - 1
		) ** 2

		self.pk2 = (
			k_1
			* (kinematics.J ** (-2 / kinematics.dim))
			* dolfin.exp(k_2 * (kinematics.IC_bar - kinematics.dim))
			* (kinematics.I - (1 / kinematics.dim) * kinematics.IC * kinematics.C_inv)
			+ kappa * kinematics.J * (kinematics.J - 1) * kinematics.C_inv
		)

		self.pk1 = kinematics.F * self.pk2

		self.cauchy = self.pk1 * kinematics.F.T / kinematics.J
