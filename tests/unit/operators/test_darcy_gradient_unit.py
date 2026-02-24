"""Unit tests for the DarcyGradient operator.

This module validates the construction of the Darcy flux residual form
and ensures dependency on the conductivity tensor and measure.
"""

import dolfin
import pytest

from rosaly_hydrogels.operators.darcy_gradient import DarcyGradient


@pytest.fixture
def darcy_setup() -> tuple:  # type:ignore
	"""Provide a minimal FEniCS setup for Darcy operator testing.

	Returns:
	    tuple: (pressure, test_pressure, conductivity, measure)
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	vec = dolfin.FunctionSpace(mesh, "CG", 1)
	p = dolfin.Function(vec)
	q = dolfin.TestFunction(vec)
	# Isotropic conductivity tensor
	k_val = 1e-3
	perm = dolfin.Constant(((k_val, 0), (0, k_val)))
	dx = dolfin.Measure("dx", domain=mesh)
	return p, q, perm, dx


def test_darcy_gradient_initialization(darcy_setup: tuple) -> None:  # type:ignore
	"""Verify that the residual form is a valid dolfin Form.

	Args:
	    darcy_setup: Fixture providing FEniCS objects.
	"""
	p, q, perm, dx = darcy_setup
	op = DarcyGradient(p, q, perm, dx=dx)

	assert hasattr(op.res_form, "integrals")
	assert op.measure == dx


def test_darcy_gradient_missing_dx(darcy_setup: tuple) -> None:  # type:ignore
	"""Verify that an assertion error is raised if dx is not provided."""
	p, q, perm, _ = darcy_setup
	with pytest.raises(AssertionError, match="You must provide a global measure dx"):
		DarcyGradient(p, q, perm, dx=None)
