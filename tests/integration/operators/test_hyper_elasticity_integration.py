"""Integration tests for the HyperElasticity operator.

Validates the numerical equivalence of the energy, PK1, and PK2
formulations using a real material model and kinematics.
"""

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.operators.hyper_elasticity import HyperElasticity


def test_formulation_equivalence_integration() -> None:
	"""Verify that PK1, PK2, and 'ener' formulations produce identical residuals.

	We apply a non-zero displacement to a unit cube and compare the l2-norm
	of the assembled residual vectors for each formulation.
	"""
	# 1. Setup
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	# Apply a dummy displacement: u = [0.1*x, 0, 0]
	u.interpolate(dolfin.Expression(("0.1*x[0]", "0", "0"), degree=1))

	v = dolfin.TestFunction(vec)
	dx = dolfin.Measure("dx", domain=mesh)
	kin = Kinematics(u)

	params = {"k_1": 1.0, "k_2": 2.0}
	model = "HGO"

	# 2. Assemble the three formulations
	op_ener = HyperElasticity(u, v, kin, model, params, dx, formulation="ener")
	op_pk1 = HyperElasticity(u, v, kin, model, params, dx, formulation="PK1")
	op_pk2 = HyperElasticity(u, v, kin, model, params, dx, formulation="PK2")

	res_ener = dolfin.assemble(op_ener.res_form).norm("l2")
	res_pk1 = dolfin.assemble(op_pk1.res_form).norm("l2")
	res_pk2 = dolfin.assemble(op_pk2.res_form).norm("l2")

	# 3. Assertions (with float tolerance for JIT/numerical noise)
	assert pytest.approx(res_ener) == res_pk1
	assert pytest.approx(res_pk1) == res_pk2
	assert res_ener > 0.0  # Ensure we actually have internal work


def test_hyper_elasticity_with_hgo_physics() -> None:
	"""Verify the operator works with the custom HGO material model.

	Ensures that the material factory successfully injects the HGO
	expressions into the operator's residual form.
	"""
	mesh = dolfin.UnitSquareMesh(2, 2)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	kin = Kinematics(u)
	dx = dolfin.Measure("dx", domain=mesh)

	# High stiffness parameters
	params = {"k_1": 1e6, "k_2": 10.0}
	op = HyperElasticity(u, dolfin.TestFunction(vec), kin, "HGO", params, dx)

	# Basic check: form can be compiled
	try:
		dolfin.assemble(op.res_form)
	except Exception as e:
		pytest.fail(f"Form assembly failed with HGO material: {e}")
