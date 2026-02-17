"""Implementation of a material law following the Holzapfel–Gasser–Ogden model."""

from typing import Dict

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.materials.elastic import ElasticMaterial


class HolzapfelGasserOgden(ElasticMaterial):
	r"""Implementation of the material law for the Holzapfel-Gasser-Ogden model.

	This law is characterised by its strain density defined as

	.. math::
		\\Psi = \\frac{k_1}{k_2} \left( \\exp(k_2 (I_1 - 3)) - 1 \right)

	The second Piola-Kirchhoff stress tensor becomes

	.. math::
		\\mathbb{S} = \\frac{d \\Psi}{d \\mathbb{E}} = 2 k_1 \\exp(k_2 (I_1 - 3)) \\mathbb{I}
	"""

	def __init__(self, kinematics: Kinematics, parameters: Dict[str, float]):
		"""Initialisation method of the class.

		Args:
			kinematics (Kinematics): Object kinematics.
			parameters (Dict[str, float]): Material parameters. Has to contain the keys "k_1" and "k_2".

		"""
		self.kinematics = kinematics

		self.k_1 = dolfin.Constant(parameters["k_1"])
		self.k_2 = dolfin.Constant(parameters["k_2"])

		self.Psi = (self.k_1 / self.k_2) * (dolfin.exp(self.k_2 * (self.kinematics.IC - 3)) - 1)
		self.Sigma = (
			2 * self.k_1 * dolfin.exp(self.k_2 * (self.kinematics.IC - 3)) * dolfin.Identity(self.kinematics.dim)
		)
		self.P = self.kinematics.F * self.Sigma

		self.sigma = self.P * self.kinematics.F.T / self.kinematics.J
