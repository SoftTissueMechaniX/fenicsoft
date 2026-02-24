"""Integration tests for the material factory workflow.

Validates the end-to-end process of creating a material via the factory
using real kinematics and verifying the resulting UFL expressions.
"""

import dolfin
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.materials.materials import material_factory


def test_factory_to_ufl_integration() -> None:
	"""Verify that a factory-created material generates valid UFL expressions.

	This test checks if the material produced by the factory can be used
	in a standard FEniCS assembly, ensuring all internal constants are set.
	"""
	# 1. Setup real FEniCS environment
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	kin = Kinematics(u)

	# 2. Use factory to create material
	params = {"k_1": 2.0, "k_2": 0.5}
	material = material_factory(kin, "HGO", params)

	# 3. Test viability by assembling the total energy
	# If the factory failed to pass kinematics or params, this will fail.
	energy = dolfin.assemble(material.Psi * dolfin.dx)

	assert isinstance(energy, float)
	assert energy >= 0.0


def test_factory_parameter_propagation() -> None:
	"""Verify that parameters passed to the factory reach the material instance."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	kin = Kinematics(u)

	expected_k1 = 7.5
	material = material_factory(kin, "HGO", {"k_1": expected_k1, "k_2": 1.0})

	assert float(material.k_1) == expected_k1
