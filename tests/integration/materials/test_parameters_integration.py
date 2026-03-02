"""Integration tests for parameter derivation workflows.

Ensures that derived parameters are numerically stable and suitable for
injection into material property dictionaries.
"""

import pytest

from rosaly_hydrogels.materials.parameters import get_longitudinal_modulus_young_poisson


def test_parameter_integration_stability() -> None:
	"""Check numerical stability across a range of realistic hydrogel properties."""
	e_hydrogel = 1e4
	nu_hydrogel = 0.49

	m_modulus = get_longitudinal_modulus_young_poisson(e_hydrogel, nu_hydrogel)

	# Analytical value: 171140.93959731543
	assert m_modulus == pytest.approx(171140.939597, rel=1e-9)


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


def test_parameter_integration_easy_math() -> None:
	"""Test using simplified inputs where E = 10 * (1 - 2*nu)."""
	nu = 0.25
	# E = 10 * (1 - 0.5) = 5.0
	e_hydrogel = 5.0

	# M = 10 * (1 - 0.25) / (1 + 0.25) = 7.5 / 1.25 = 6.0
	m_modulus = get_longitudinal_modulus_young_poisson(e_hydrogel, nu)

	assert m_modulus == pytest.approx(6.0, rel=1e-12)
