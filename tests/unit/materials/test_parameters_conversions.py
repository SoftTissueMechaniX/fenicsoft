"""Unit tests for the elasticity property calculations."""

import pytest

from rosaly_hydrogels.materials import (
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
	"""Tests lambda calculation. For E=10, nu=0.25, lambda should be 4.0."""
	# (10 * 0.25) / (1.25 * 0.5) = 2.5 / 0.625 = 4.0
	assert lame_lambda_from_young_poisson(10.0, 0.25) == pytest.approx(4.0)


def test_lame_mu_from_young_poisson() -> None:
	"""Tests shear modulus calculation. For E=10, nu=0.25, mu should be 4.0."""
	# 10 / (2 * 1.25) = 10 / 2.5 = 4.0
	assert lame_mu_from_young_poisson(10.0, 0.25) == pytest.approx(4.0)


def test_bulk_modulus_from_young_poisson() -> None:
	"""Tests bulk modulus calculation. For E=10, nu=0.25, K should be 6.666..."""
	# 10 / (3 * 0.5) = 10 / 1.5 = 6.666666666666667
	assert bulk_modulus_from_young_poisson(10.0, 0.25) == pytest.approx(6.666666666666667)


def test_get_longitudinal_modulus_young_poisson() -> None:
	"""Tests longitudinal modulus. For E=10, nu=0.25, M should be 12.0."""
	# M = lambda + 2*mu = 4.0 + 8.0 = 12.0
	assert get_longitudinal_modulus_young_poisson(10.0, 0.25) == pytest.approx(12.0)


# =============================================================================
# Reverse Conversions: (Lambda, Mu) -> (E, Nu, etc.)
# =============================================================================


def test_young_from_lame() -> None:
	"""Tests E from Lame. For lambda=4, mu=4, E should be 10.0."""
	assert young_from_lame(4.0, 4.0) == pytest.approx(10.0)


def test_poisson_from_lame() -> None:
	"""Tests nu from Lame. For lambda=4, mu=4, nu should be 0.25."""
	assert poisson_from_lame(4.0, 4.0) == pytest.approx(0.25)


def test_bulk_modulus_from_lame() -> None:
	"""Tests K from Lame. For lambda=4, mu=4, K should be 6.666..."""
	# K = lambda + 2/3 * mu = 4 + 2.666... = 6.666...
	assert bulk_modulus_from_lame(4.0, 4.0) == pytest.approx(6.666666666666667)


# =============================================================================
# Specific Material Models (Neo-Hookean)
# =============================================================================


def test_c1_shear_modulus_conversions() -> None:
	"""Tests C1 (Neo-Hookean) conversion. For mu=4.0, C1 should be 2.0."""
	assert c1_from_shear_modulus(4.0) == pytest.approx(2.0)
	assert shear_modulus_from_c1(2.0) == pytest.approx(4.0)


# =============================================================================
# Consistency & Error Raising
# =============================================================================


def test_circular_consistency() -> None:
	"""Ensures a round-trip conversion returns original values."""
	e_in, nu_in = 15.0, 0.3
	lam = lame_lambda_from_young_poisson(e_in, nu_in)
	mu = lame_mu_from_young_poisson(e_in, nu_in)

	assert young_from_lame(lam, mu) == pytest.approx(e_in)
	assert poisson_from_lame(lam, mu) == pytest.approx(nu_in)


def test_young_poisson_singularities() -> None:
	"""Tests division by zero at physical limits (nu = 0.5 and nu = -1.0)."""
	# Incompressible limit
	with pytest.raises(ZeroDivisionError):
		lame_lambda_from_young_poisson(10.0, 0.5)

	# Lower thermodynamic limit
	with pytest.raises(ZeroDivisionError):
		lame_mu_from_young_poisson(10.0, -1.0)


def test_lame_singularities() -> None:
	"""Tests that lambda + mu = 0 correctly raises a division by zero error."""
	with pytest.raises(ZeroDivisionError):
		young_from_lame(100.0, -100.0)
