r"""Unit tests for the elastic parameter conversions (:mod:`fenicsoft.materials.parameters_conversions`)."""

import pytest

from fenicsoft.materials import (
	bulk_modulus_from_lame,
	bulk_modulus_from_young_poisson,
	c1_from_shear_modulus,
	get_longitudinal_modulus_young_poisson,
	lame_lambda_from_young_poisson,
	lame_mu_from_young_poisson,
	poisson_from_lame,
	shear_modulus_from_c1,
	young_from_lame,
)

# =============================================================================
# Forward Conversions: (E, Nu) -> (Lambda, Mu, etc.)
# =============================================================================


def test_lame_lambda_from_young_poisson() -> None:
	r"""E = 10, nu = 0.25 give :math:`\lambda = 4`."""
	# (10 * 0.25) / (1.25 * 0.5) = 2.5 / 0.625 = 4.0
	assert lame_lambda_from_young_poisson(10.0, 0.25) == pytest.approx(4.0, rel=1e-12, abs=0.0)


def test_lame_mu_from_young_poisson() -> None:
	r"""E = 10, nu = 0.25 give :math:`\mu = 4`."""
	# 10 / (2 * 1.25) = 10 / 2.5 = 4.0
	assert lame_mu_from_young_poisson(10.0, 0.25) == pytest.approx(4.0, rel=1e-12, abs=0.0)


def test_bulk_modulus_from_young_poisson() -> None:
	r"""E = 10, nu = 0.25 give K = 20/3."""
	# 10 / (3 * 0.5) = 10 / 1.5 = 6.666666666666667
	assert bulk_modulus_from_young_poisson(10.0, 0.25) == pytest.approx(6.666666666666667, rel=1e-12, abs=0.0)


def test_get_longitudinal_modulus_young_poisson() -> None:
	r"""E = 10, nu = 0.25 give :math:`M = \lambda + 2\mu = 12`."""
	# M = lambda + 2*mu = 4.0 + 8.0 = 12.0
	assert get_longitudinal_modulus_young_poisson(10.0, 0.25) == pytest.approx(12.0, rel=1e-12, abs=0.0)


# =============================================================================
# Reverse Conversions: (Lambda, Mu) -> (E, Nu, etc.)
# =============================================================================


def test_young_from_lame() -> None:
	r""":math:`\lambda = \mu = 4` give E = 10."""
	assert young_from_lame(4.0, 4.0) == pytest.approx(10.0, rel=1e-12, abs=0.0)


def test_poisson_from_lame() -> None:
	r""":math:`\lambda = \mu = 4` give nu = 0.25."""
	assert poisson_from_lame(4.0, 4.0) == pytest.approx(0.25, rel=1e-12, abs=0.0)


def test_bulk_modulus_from_lame() -> None:
	r""":math:`\lambda = \mu = 4` give :math:`K = \lambda + 2\mu/3 = 20/3`."""
	# K = lambda + 2/3 * mu = 4 + 2.666... = 6.666...
	assert bulk_modulus_from_lame(4.0, 4.0) == pytest.approx(6.666666666666667, rel=1e-12, abs=0.0)


# =============================================================================
# Specific Material Models (Neo-Hookean)
# =============================================================================


def test_c1_shear_modulus_conversions() -> None:
	r""":math:`C_1 = \mu/2`: mu = 4 <-> C1 = 2."""
	assert c1_from_shear_modulus(4.0) == pytest.approx(2.0, rel=1e-12, abs=0.0)
	assert shear_modulus_from_c1(2.0) == pytest.approx(4.0, rel=1e-12, abs=0.0)


# =============================================================================
# Consistency & Error Raising
# =============================================================================


def test_circular_consistency() -> None:
	r"""(E, nu) -> (lambda, mu) -> (E, nu) is the identity."""
	e_in, nu_in = 15.0, 0.3
	lam = lame_lambda_from_young_poisson(e_in, nu_in)
	mu = lame_mu_from_young_poisson(e_in, nu_in)

	assert young_from_lame(lam, mu) == pytest.approx(e_in, rel=1e-12, abs=0.0)
	assert poisson_from_lame(lam, mu) == pytest.approx(nu_in, rel=1e-12, abs=0.0)


def test_young_poisson_singularities() -> None:
	r"""Nu = 0.5 (lambda) and nu = -1 (mu) raise ZeroDivisionError."""
	# Incompressible limit
	with pytest.raises(ZeroDivisionError):
		lame_lambda_from_young_poisson(10.0, 0.5)

	# Lower thermodynamic limit
	with pytest.raises(ZeroDivisionError):
		lame_mu_from_young_poisson(10.0, -1.0)


def test_lame_singularities() -> None:
	r""":math:`\lambda + \mu = 0` raises ZeroDivisionError in young_from_lame."""
	with pytest.raises(ZeroDivisionError):
		young_from_lame(100.0, -100.0)
