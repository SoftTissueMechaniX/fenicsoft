"""Elasticity property calculations for ANR ROSALY.

This module provides functions to derive various mechanical properties and
elastic moduli required for finite element simulations.
"""

from typing import Union

import dolfin

DolfinType = Union[float, dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction]


def lame_lambda_from_young_poisson(young: DolfinType, poisson: DolfinType) -> DolfinType:
	r"""Calculate the first Lamé parameter (lambda) from Young's modulus and Poisson's ratio.

	The formula is given by:

	.. math::
	   \lambda = \frac{E\nu}{(1+\nu)(1-2\nu)}

	Args:
		young (DolfinType): Young's modulus (E).
		poisson (DolfinType): Poisson's ratio (nu).

	Returns:
		DolfinType: The first Lamé parameter lambda.
	"""
	return (young * poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))


def lame_mu_from_young_poisson(young: DolfinType, poisson: DolfinType) -> DolfinType:
	r"""Calculate the second Lamé parameter (mu) / Shear modulus from Young's modulus and Poisson's ratio.

	The formula is given by:

	.. math::
	   \mu = \frac{E}{2(1+\nu)}

	Args:
		young (DolfinType): Young's modulus (E).
		poisson (DolfinType): Poisson's ratio (nu).

	Returns:
		DolfinType: The second Lamé parameter mu (shear modulus).
	"""
	return young / (2.0 * (1.0 + poisson))


def young_from_lame(lame_lambda: DolfinType, lame_mu: DolfinType) -> DolfinType:
	r"""Calculate Young's modulus from Lamé parameters.

	The formula is given by:

	.. math::
	   E = \frac{\mu(3\lambda + 2\mu)}{\lambda + \mu}

	Args:
		lame_lambda (DolfinType): First Lamé parameter lambda.
		lame_mu (DolfinType): Second Lamé parameter mu.

	Returns:
		DolfinType: The Young's modulus (E).
	"""
	return lame_mu * (3.0 * lame_lambda + 2.0 * lame_mu) / (lame_lambda + lame_mu)


def poisson_from_lame(lame_lambda: DolfinType, lame_mu: DolfinType) -> DolfinType:
	r"""Calculate Poisson's ratio from Lamé parameters.

	The formula is given by:

	.. math::
	   \nu = \frac{\lambda}{2(\lambda + \mu)}

	Args:
		lame_lambda (DolfinType): First Lamé parameter lambda.
		lame_mu (DolfinType): Second Lamé parameter mu.

	Returns:
		DolfinType: The Poisson's ratio (nu).
	"""
	return lame_lambda / (2.0 * (lame_lambda + lame_mu))


def get_longitudinal_modulus_young_poisson(young: DolfinType, nu: DolfinType) -> DolfinType:
	r"""Calculate the longitudinal modulus from Young's modulus and Poisson's ratio.

	The longitudinal modulus (:math:`M`), assuming E>0 and :math:`\nu \in [0,\,0.5]` is determined
	using the following formula:

	.. math::
	   M = \frac{E(1 - \nu)}{(1 + \nu)(1 - 2\nu)}

	Args:
	    young (float): Young's modulus (:math:`E`) of the material.
	    nu (float): Poisson's ratio (:math:`\nu`) of the material.

	Returns:
	    float: The calculated longitudinal modulus.

	Note:
	    This modulus, also known as the P-wave modulus, is used in
	    linear elasticity for constrained compression.

	"""
	return (young * (1 - nu)) / ((1 + nu) * (1 - 2 * nu))


def c1_from_shear_modulus(mu: DolfinType) -> DolfinType:
	"""Calculate the Neo-Hookean C1 parameter from the shear modulus (mu)."""
	return mu / 2.0


def shear_modulus_from_c1(c1: DolfinType) -> DolfinType:
	"""Calculate the shear modulus (mu) from the Neo-Hookean C1 parameter."""
	return c1 * 2.0


def bulk_modulus_from_young_poisson(young: DolfinType, poisson: DolfinType) -> DolfinType:
	"""Calculate Bulk Modulus (kappa) from Young's modulus and Poisson's ratio."""
	return young / (3.0 * (1.0 - 2.0 * poisson))


def bulk_modulus_from_lame(lame_lambda: DolfinType, lame_mu: DolfinType) -> DolfinType:
	"""Calculate Bulk Modulus (kappa) from Lamé parameters."""
	return lame_lambda + (2.0 / 3.0) * lame_mu
