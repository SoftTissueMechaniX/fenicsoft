"""Integration tests for parameter derivation workflows.

Ensures that derived parameters are numerically stable and suitable for
injection into material property dictionaries.
"""

from rosaly_hydrogels.materials.parameters import get_longitudinal_modulus_young_poisson


def test_parameter_integration_stability() -> None:
	"""Check numerical stability across a range of realistic hydrogel properties.

	Hydrogels are often nearly incompressible (nu ~ 0.45 to 0.49). We ensure
	the function handles these high-nu values without overflow for typical ranges.
	"""
	# Typical soft hydrogel values
	e_hydrogel = 1e4  # 10 kPa
	nu_hydrogel = 0.49

	m_modulus = get_longitudinal_modulus_young_poisson(e_hydrogel, nu_hydrogel)

	# Ensure result is a valid float and physically meaningful (M > E)
	assert isinstance(m_modulus, float)
	assert m_modulus > e_hydrogel
	assert m_modulus < 1e10  # Sanity bound


def test_derivation_to_dict_workflow() -> None:
	"""Verify the function's utility in creating a parameter map for solvers."""
	raw_input = {"E": 5000, "nu": 0.4}

	# Deriving the P-wave modulus for a specific operator
	derived_params = {
		"M": get_longitudinal_modulus_young_poisson(raw_input["E"], raw_input["nu"]),
		"original_E": raw_input["E"],
	}

	assert "M" in derived_params
	assert derived_params["M"] > 5000
