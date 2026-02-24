"""Integration tests for the Holzapfel-Gasser-Ogden material.

Validates the material behavior under identity deformation and ensures
compatibility with dolfin_mech kinematics and FEniCS assembly.
"""

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.materials.holzapfel_gasser_ogden import HolzapfelGasserOgden


def test_hgo_identity_deformation_stress() -> None:
	"""Verify that Cauchy stress is zero (or identity-based) at zero strain.

	In the HGO model, if I_C = 3 and F = I, the stress should align with
	the mathematical definition provided in the docstrings.
	"""
	# 1. Setup real FEniCS objects
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	usp = dolfin.VectorFunctionSpace(mesh, "Lagrange", 1)
	u = dolfin.Function(usp)  # Zero displacement field

	kinematics = Kinematics(u)
	params = {"k_1": 1.0, "k_2": 2.0}

	# 2. Initialize Material
	material = HolzapfelGasserOgden(kinematics, params)

	# 3. Project Cauchy stress to verify values
	# At zero displacement, F = I, IC = 3, exp(k2*(3-3)) = 1.
	# Sigma = 2 * k1 * 1 * I = 2.0 * I
	# sigma = (I * Sigma * I) / 1 = 2.0 * I

	stress_space = dolfin.TensorFunctionSpace(mesh, "DG", 0)
	sigma_proj = dolfin.project(material.sigma, stress_space)

	# Check the (0,0) component of the Cauchy stress tensor
	val = sigma_proj(0.5, 0.5, 0.5)[0]  # type: ignore
	assert pytest.approx(val) == 2.0


def test_hgo_energy_density_at_rest() -> None:
	"""Verify that the strain energy density is zero at rest (I_C = 3)."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	kinematics = Kinematics(u)

	params = {"k_1": 5.0, "k_2": 0.5}
	material = HolzapfelGasserOgden(kinematics, params)

	# Psi = (k1/k2) * (exp(k2 * (3-3)) - 1) = (k1/k2) * (1 - 1) = 0
	energy = dolfin.assemble(material.Psi * dolfin.dx)
	assert pytest.approx(energy) == 0.0
