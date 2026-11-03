r"""Conversions between isotropic elastic moduli (:math:`E, \nu, \lambda, \mu, \kappa, M, C_1`).

All functions accept floats or ``dolfin`` objects (``Constant``, ``Function``, ``MultiMeshFunction``). They return
a ``float`` for float inputs, else a UFL expression (an arithmetic of ``dolfin`` coefficients is not a ``dolfin``
object).
"""

from typing import Union

import dolfin
from ufl_legacy.core.expr import Expr as UflExpr

DolfinType = Union[float, dolfin.Constant, dolfin.Function, dolfin.MultiMeshFunction]
ResultType = Union[float, UflExpr]


def lame_lambda_from_young_poisson(young: DolfinType, poisson: DolfinType) -> ResultType:
	r"""First Lamé parameter :math:`\lambda = \frac{E\nu}{(1+\nu)(1-2\nu)}`.

	Args:
	    young: Young's modulus :math:`E`.
	    poisson: Poisson's ratio :math:`\nu`.

	Returns:
	    :math:`\lambda`.
	"""
	return (young * poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))


def lame_mu_from_young_poisson(young: DolfinType, poisson: DolfinType) -> ResultType:
	r"""Shear modulus (second Lamé parameter) :math:`\mu = \frac{E}{2(1+\nu)}`.

	Args:
	    young: Young's modulus :math:`E`.
	    poisson: Poisson's ratio :math:`\nu`.

	Returns:
	    :math:`\mu`.
	"""
	return young / (2.0 * (1.0 + poisson))


def young_from_lame(lame_lambda: DolfinType, lame_mu: DolfinType) -> ResultType:
	r"""Young's modulus :math:`E = \frac{\mu(3\lambda + 2\mu)}{\lambda + \mu}`.

	Args:
	    lame_lambda: First Lamé parameter :math:`\lambda`.
	    lame_mu: Shear modulus :math:`\mu`.

	Returns:
	    :math:`E`.
	"""
	return lame_mu * (3.0 * lame_lambda + 2.0 * lame_mu) / (lame_lambda + lame_mu)


def poisson_from_lame(lame_lambda: DolfinType, lame_mu: DolfinType) -> ResultType:
	r"""Poisson's ratio :math:`\nu = \frac{\lambda}{2(\lambda + \mu)}`.

	Args:
	    lame_lambda: First Lamé parameter :math:`\lambda`.
	    lame_mu: Shear modulus :math:`\mu`.

	Returns:
	    :math:`\nu`.
	"""
	return lame_lambda / (2.0 * (lame_lambda + lame_mu))


def get_longitudinal_modulus_young_poisson(young: DolfinType, nu: DolfinType) -> ResultType:
	r"""Longitudinal (P-wave, confined compression) modulus :math:`M = \frac{E(1-\nu)}{(1+\nu)(1-2\nu)}`.

	Valid for :math:`E > 0`, :math:`\nu \in [0, 0.5)`.

	Args:
	    young: Young's modulus :math:`E`.
	    nu: Poisson's ratio :math:`\nu`.

	Returns:
	    :math:`M`.
	"""
	return (young * (1 - nu)) / ((1 + nu) * (1 - 2 * nu))


def c1_from_shear_modulus(mu: DolfinType) -> ResultType:
	r"""Neo-Hookean :math:`C_1 = \mu / 2`.

	Args:
	    mu: Shear modulus :math:`\mu`.

	Returns:
	    :math:`C_1`.
	"""
	return mu / 2.0


def shear_modulus_from_c1(c1: DolfinType) -> ResultType:
	r"""Shear modulus :math:`\mu = 2 C_1` from the neo-Hookean :math:`C_1`.

	Args:
	    c1: Neo-Hookean coefficient :math:`C_1`.

	Returns:
	    :math:`\mu`.
	"""
	return c1 * 2.0


def bulk_modulus_from_young_poisson(young: DolfinType, poisson: DolfinType) -> ResultType:
	r"""Bulk modulus :math:`\kappa = \frac{E}{3(1-2\nu)}` (3D).

	Args:
	    young: Young's modulus :math:`E`.
	    poisson: Poisson's ratio :math:`\nu`.

	Returns:
	    :math:`\kappa`.
	"""
	return young / (3.0 * (1.0 - 2.0 * poisson))


def bulk_modulus_from_lame(lame_lambda: DolfinType, lame_mu: DolfinType) -> ResultType:
	r"""Bulk modulus :math:`\kappa = \lambda + \frac{2}{3}\mu` (3D).

	Args:
	    lame_lambda: First Lamé parameter :math:`\lambda`.
	    lame_mu: Shear modulus :math:`\mu`.

	Returns:
	    :math:`\kappa`.
	"""
	return lame_lambda + (2.0 / 3.0) * lame_mu
