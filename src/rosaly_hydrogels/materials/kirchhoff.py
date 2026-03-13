"""Re-implementation of Kirchhoff elastic material law from dolfin_mech.

This implementation does not requires the material parameters to be constants.
"""

from typing import Any, Dict

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.materials.elastic import ElasticMaterial

################################################################################


class Kirchhoff(ElasticMaterial):
	r"""Class representing a standard St. Venant-Kirchhoff elastic material.

	This model extends linear elasticity to large deformations by using the Green-Lagrange
	strain tensor :math:`\mathbf{E}` in the strain energy density function.

	The strain energy density is defined as:

	.. math::
	    \Psi = \frac{\lambda}{2} tr(\mathbf{E})^2 + \mu tr(\mathbf{E}^2)

	Attributes:
	    kinematics (Kinematics): Object containing kinematic variables (F, J, E, etc.).
	    lmbda (float): First Lamé parameter.
	    mu (float): Second Lamé parameter (shear modulus).
	    Psi (UFL expression): Strain energy density.
	    Sigma (UFL expression): Second Piola-Kirchhoff stress tensor.
	    P (UFL expression): First Piola-Kirchhoff stress tensor.
	    sigma (UFL expression): Cauchy stress tensor.
	"""

	def __init__(self, kinematics: Kinematics, parameters: Dict[str, Any]):
		"""Initializes the KirchhoffElasticMaterial.

		Args:
			kinematics (Kinematics): Kinematics object containing deformation tensors.
			parameters (Dict[str, Any]): Dictionary containing the parameters 'lambda' and 'mu'.
		"""
		self.kinematics = kinematics

		self.lmbda = parameters["lambda"]
		self.mu = parameters["mu"]

		self.Psi = (self.lmbda / 2) * dolfin.tr(self.kinematics.E) ** 2 + self.mu * dolfin.inner(
			self.kinematics.E, self.kinematics.E
		)

		self.Sigma = self.lmbda * dolfin.tr(self.kinematics.E) * self.kinematics.I + 2 * self.mu * self.kinematics.E

		self.P = self.kinematics.F * self.Sigma

		self.sigma = self.P * self.kinematics.F.T / self.kinematics.J
