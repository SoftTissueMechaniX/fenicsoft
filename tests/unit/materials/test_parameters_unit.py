"""Unit tests for material parameter conversions.

This module validates the calculation of the longitudinal modulus (P-wave modulus)
from Young's modulus and Poisson's ratio.
"""

import pytest

from rosaly_hydrogels.materials.parameters import get_longitudinal_modulus_young_poisson


def test_get_longitudinal_modulus_standard_values() -> None:
	"""Verify calculation for standard elastic materials (e.g., steel).

	For E=200e9, nu=0.3, M should be ~269.23e9.
	"""
	young = 200e9
	nu = 0.3
	expected = (young * (1 - nu)) / ((1 + nu) * (1 - 2 * nu))

	result = get_longitudinal_modulus_young_poisson(young, nu)
	assert pytest.approx(result) == expected


@pytest.mark.parametrize(
	"young, nu, expected",
	[
		(100.0, 0.0, 100.0),  # Nu = 0: M should equal Young's modulus
		(10.0, 0.25, 12.0),  # Simple fractional check
	],
)
def test_get_longitudinal_modulus_parametrized(young: float, nu: float, expected: float) -> None:
	"""Verify specific known ratios for the longitudinal modulus.

	Args:
	    young: Input Young's modulus.
	    nu: Input Poisson's ratio.
	    expected: The expected result.
	"""
	assert pytest.approx(get_longitudinal_modulus_young_poisson(young, nu)) == expected


def test_get_longitudinal_modulus_incompressible_limit() -> None:
	"""Verify that the function raises ZeroDivisionError near nu = 0.5.

	The longitudinal modulus tends to infinity as the material becomes
	perfectly incompressible.
	"""
	with pytest.raises(ZeroDivisionError):
		get_longitudinal_modulus_young_poisson(100.0, 0.5)
