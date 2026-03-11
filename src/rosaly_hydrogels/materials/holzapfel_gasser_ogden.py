"""Implementation of a material law following the Holzapfel–Gasser–Ogden model."""

from typing import Dict

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.materials.elastic import ElasticMaterial


class HolzapfelGasserOgden(ElasticMaterial):
	r"""Implementation of the material law for the Holzapfel-Gasser-Ogden model.

	This law is characterised by its strain density defined as

	.. math::
		\Psi = \frac{k_1}{2 k_2} \left(\exp\left(k_2 \left(\bar{I}_1 - 3 \right)^2 \right) - 1 \right)
		+ \frac{\kappa}{2} \left(J - 1 \right)^2

	The second Piola-Kirchhoff stress tensor becomes

	.. math::
		\underline{\underline{\mathbb{S}}} = 2 k_1 J^{-2/3} \left(\bar{I}_1 - 3\right)
		\exp\left(k_2 \left(\bar{I}_1 - 3\right)^2\right)
		\left(\underline{\underline{\mathbb{I}}} - \frac{1}{3} I_1 \underline{\underline{\mathbb{C}}}^{-1}\right)
		+ \kappa J \left(J - 1\right) \underline{\underline{\mathbb{C}}}^{-1}
	"""

	def __init__(self, kinematics: Kinematics, parameters: Dict[str, float]):
		"""Initialisation method of the class.

		Args:
			kinematics (Kinematics): Object kinematics.
			parameters (Dict[str, float]): Material parameters. Has to contain the keys "k_1", "k_2" and "kappa".

		"""
		self.kinematics = kinematics

		self.k_1 = parameters["k_1"]
		self.k_2 = parameters["k_2"]
		self.kappa = parameters["kappa"]

		self.Psi = (self.k_1 / (2 * self.k_2)) * (
			dolfin.exp(self.k_2 * (self.kinematics.IC_bar - self.kinematics.dim) ** 2) - 1
		) + (self.kappa / 2) * (self.kinematics.J - 1) ** 2

		self.Sigma = (
			2
			* self.k_1
			* (self.kinematics.J ** (-2 / self.kinematics.dim))
			* (self.kinematics.IC_bar - self.kinematics.dim)
			* dolfin.exp(self.k_2 * (self.kinematics.IC_bar - self.kinematics.dim) ** 2)
			* (self.kinematics.I - (1 / self.kinematics.dim) * self.kinematics.IC * self.kinematics.C_inv)
			+ self.kappa * self.kinematics.J * (self.kinematics.J - 1) * self.kinematics.C_inv
		)

		self.P = self.kinematics.F * self.Sigma

		self.sigma = self.P * self.kinematics.F.T / self.kinematics.J
