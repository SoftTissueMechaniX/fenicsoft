"""Unit tests for the HyperElasticity operator.

This module validates that the HyperElasticity operator correctly dispatches
different variational formulations and handles material initialization.
"""

from unittest.mock import MagicMock

import dolfin
import pytest

from rosaly_hydrogels.operators.hyper_elasticity import HyperElasticity


@pytest.fixture
def dummy_setup() -> tuple:  # type:ignore
	"""Create basic FEniCS objects for operator initialization."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	v = dolfin.TestFunction(vec)
	dx = dolfin.Measure("dx", domain=mesh)

	# Mock kinematics but provide REAL FEniCS constants for math operations
	kin = MagicMock()
	# We use dolfin.Constant(3.0) so that (kin.IC - 3)
	# results in a valid UFL object that dolfin.exp() can handle.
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
