"""Unit tests for material parameter conversions.

This module validates the calculation of the longitudinal modulus (P-wave modulus)
from Young's modulus and Poisson's ratio.
"""

import pytest

from rosaly_hydrogels.materials.parameters_conversions import get_longitudinal_modulus_young_poisson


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
	assert pytest.approx(get_longitudinal_modulus_young_poisson(young, nu), rel=1e-12) == expected


def test_get_longitudinal_modulus_incompressible_limit() -> None:
	"""Verify that the function raises ZeroDivisionError near nu = 0.5.

	The longitudinal modulus tends to infinity as the material becomes
	perfectly incompressible.
	"""
	with pytest.raises(ZeroDivisionError):
		get_longitudinal_modulus_young_poisson(100.0, 0.5)


def test_derivation_to_dict_workflow() -> None:
	"""Verify the function's utility in creating a parameter map for solvers."""
	raw_input = {"E": 5000.0, "nu": 0.25}

	# For nu = 0.25, M = 1.2 * E = 6000.0
	derived_params = {
		"M": get_longitudinal_modulus_young_poisson(raw_input["E"], raw_input["nu"]),
		"original_E": raw_input["E"],
	}

	assert "M" in derived_params
	assert derived_params["M"] == pytest.approx(6000.0, rel=1e-12)
	assert derived_params["original_E"] == pytest.approx(5000.0, rel=1e-12)
