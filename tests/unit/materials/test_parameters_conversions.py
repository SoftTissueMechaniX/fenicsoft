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
# Parametrized Reference Data
# =============================================================================
E_REF = 10.0
NU_REF = 0.25

LAMBDA_REF = (E_REF * NU_REF) / ((1.0 + NU_REF) * (1.0 - 2.0 * NU_REF))  # Evaluates to 4.0
MU_REF = E_REF / (2.0 * (1.0 + NU_REF))  # Evaluates to 4.0
BULK_REF = E_REF / (3.0 * (1.0 - 2.0 * NU_REF))  # Evaluates to 6.66...
LONG_REF = (E_REF * (1.0 - NU_REF)) / ((1.0 + NU_REF) * (1.0 - 2.0 * NU_REF))  # Evaluates to 12.0
C1_REF = MU_REF / 2.0


# =============================================================================
# Forward Conversions: (E, Nu) -> (Lambda, Mu, etc.)
# =============================================================================


def test_lame_lambda_from_young_poisson() -> None:
	"""Tests the calculation of Lamé parameter lambda from E and nu."""
	lame_lambda = lame_lambda_from_young_poisson(E_REF, NU_REF)
	assert lame_lambda == pytest.approx(LAMBDA_REF)


def test_lame_mu_from_young_poisson() -> None:
	"""Tests the calculation of Lamé parameter mu (shear modulus) from E and nu."""
	lame_mu = lame_mu_from_young_poisson(E_REF, NU_REF)
	assert lame_mu == pytest.approx(MU_REF)


def test_bulk_modulus_from_young_poisson() -> None:
	"""Tests the calculation of bulk modulus (kappa) from E and nu."""
	bulk = bulk_modulus_from_young_poisson(E_REF, NU_REF)
	assert bulk == pytest.approx(BULK_REF)


def test_get_longitudinal_modulus_young_poisson() -> None:
	"""Tests the calculation of the longitudinal modulus from E and nu."""
	long_mod = get_longitudinal_modulus_young_poisson(E_REF, NU_REF)
	assert long_mod == pytest.approx(LONG_REF)


# =============================================================================
# Reverse Conversions: (Lambda, Mu) -> (E, Nu, etc.)
# =============================================================================


def test_young_from_lame() -> None:
	"""Tests the calculation of Young's modulus from Lamé parameters."""
	young = young_from_lame(LAMBDA_REF, MU_REF)
	assert young == pytest.approx(E_REF)


def test_poisson_from_lame() -> None:
	"""Tests the calculation of Poisson's ratio from Lamé parameters."""
	poisson = poisson_from_lame(LAMBDA_REF, MU_REF)
	assert poisson == pytest.approx(NU_REF)


def test_bulk_modulus_from_lame() -> None:
	"""Tests the calculation of bulk modulus from Lamé parameters."""
	bulk = bulk_modulus_from_lame(LAMBDA_REF, MU_REF)
	assert bulk == pytest.approx(BULK_REF)


# =============================================================================
# Specific Material Models (Neo-Hookean)
# =============================================================================


def test_c1_shear_modulus_conversions() -> None:
	"""Tests that C1 and shear modulus convert back and forth correctly."""
	c1 = c1_from_shear_modulus(MU_REF)
	assert c1 == pytest.approx(C1_REF)

	mu_recovered = shear_modulus_from_c1(c1)
	assert mu_recovered == pytest.approx(MU_REF)


# =============================================================================
# Consistency & Error Raising (Singularities)
# =============================================================================


def test_circular_consistency() -> None:
	"""Tests that converting E, nu -> Lamé -> E, nu yields the original values.

	This ensures there are no mathematical inconsistencies in the module's logic.
	"""
	lam = lame_lambda_from_young_poisson(E_REF, NU_REF)
	mu = lame_mu_from_young_poisson(E_REF, NU_REF)

	e_recovered = young_from_lame(lam, mu)
	nu_recovered = poisson_from_lame(lam, mu)

	assert e_recovered == pytest.approx(E_REF)
	assert nu_recovered == pytest.approx(NU_REF)


def test_young_poisson_incompressible_limit() -> None:
	"""Tests that the incompressible limit (nu = 0.5) raises ZeroDivisionError.

	The denominator (1 - 2*nu) goes to zero for lambda, longitudinal, and bulk moduli.
	"""
	with pytest.raises(ZeroDivisionError):
		lame_lambda_from_young_poisson(E_REF, 0.5)

	with pytest.raises(ZeroDivisionError):
		get_longitudinal_modulus_young_poisson(E_REF, 0.5)

	with pytest.raises(ZeroDivisionError):
		bulk_modulus_from_young_poisson(E_REF, 0.5)


def test_young_poisson_lower_limit() -> None:
	"""Tests that the lower thermodynamic limit (nu = -1.0) raises ZeroDivisionError.

	The denominator (1 + nu) goes to zero for lambda, longitudinal, and shear moduli.
	Note: Bulk modulus does not have a singularity at -1.0.
	"""
	with pytest.raises(ZeroDivisionError):
		lame_lambda_from_young_poisson(E_REF, -1.0)

	with pytest.raises(ZeroDivisionError):
		get_longitudinal_modulus_young_poisson(E_REF, -1.0)

	# We check shear modulus (mu) here instead of bulk modulus
	with pytest.raises(ZeroDivisionError):
		lame_mu_from_young_poisson(E_REF, -1.0)


def test_lame_singularities() -> None:
	"""Tests that lambda + mu = 0 correctly raises a division by zero error."""
	lame_lam = 100.0
	lame_mu = -100.0

	with pytest.raises(ZeroDivisionError):
		young_from_lame(lame_lam, lame_mu)

	with pytest.raises(ZeroDivisionError):
		poisson_from_lame(lame_lam, lame_mu)
