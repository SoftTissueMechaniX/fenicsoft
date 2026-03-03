"""Unit tests for the HyperElasticity operator.

This module validates that the HyperElasticity operator correctly dispatches
different variational formulations and handles material initialization.
Validates the numerical equivalence of the energy, PK1, and PK2
formulations using a real material model and kinematics.
"""

from unittest.mock import MagicMock

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.operators.hyper_elasticity import HyperElasticity


@pytest.fixture
def dummy_setup() -> tuple:  # type:ignore
	"""Create basic FEniCS objects for operator initialization."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	v = dolfin.TestFunction(vec)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = MagicMock()
	kin.IC = dolfin.Constant(3.0)
	kin.F = dolfin.Identity(3)
	kin.E = dolfin.Identity(3)
	kin.dim = 3

	return u, v, kin, dx


@pytest.mark.parametrize("formulation", ["PK1", "PK2", "ener"])
def test_hyper_elasticity_formulations(dummy_setup: tuple, formulation: str) -> None:  # type:ignore
	"""Verify that all supported formulations initialize without error.

	Args:
		dummy_setup: Basic FEniCS setup objects.
		formulation: The string key for the variational formulation.
	"""
	u, v, kin, dx = dummy_setup
	params = {"k_1": 1.0, "k_2": 1.0}

	op = HyperElasticity(u, v, kin, "HGO", params, dx, formulation=formulation)
	assert hasattr(op.res_form, "integrals")


def test_hyper_elasticity_invalid_formulation(dummy_setup: tuple) -> None:  # type:ignore
	"""Verify that an invalid formulation string raises a ValueError."""
	u, v, kin, dx = dummy_setup
	params = {"k_1": 1.0, "k_2": 1.0}
	with pytest.raises(ValueError, match="should be"):
		HyperElasticity(u, v, kin, "HGO", params, dx, formulation="Cauchy")


def test_formulation_equivalence_integration() -> None:
	"""Verify that PK1, PK2, and 'ener' formulations produce identical residuals.

	We apply a non-zero displacement to a unit cube and compare the l2-norm
	of the assembled residual vectors for each formulation.
	"""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	u.interpolate(dolfin.Expression(("0.1*x[0]", "0", "0"), degree=1))

	v = dolfin.TestFunction(vec)
	dx = dolfin.Measure("dx", domain=mesh)
	kin = Kinematics(u)

	params = {"k_1": 1.0, "k_2": 2.0}
	model = "HGO"

	op_ener = HyperElasticity(u, v, kin, model, params, dx, formulation="ener")
	op_pk1 = HyperElasticity(u, v, kin, model, params, dx, formulation="PK1")
	op_pk2 = HyperElasticity(u, v, kin, model, params, dx, formulation="PK2")

	res_ener = dolfin.assemble(op_ener.res_form).norm("l2")
	res_pk1 = dolfin.assemble(op_pk1.res_form).norm("l2")
	res_pk2 = dolfin.assemble(op_pk2.res_form).norm("l2")

	assert pytest.approx(res_ener) == res_pk1
	assert pytest.approx(res_pk1) == res_pk2
	assert res_ener > 0.0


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

	params = {"k_1": 1e6, "k_2": 10.0}
	op = HyperElasticity(u, dolfin.TestFunction(vec), kin, "HGO", params, dx)

	try:
		dolfin.assemble(op.res_form)
	except Exception as e:
		pytest.fail(f"Form assembly failed with HGO material: {e}")
