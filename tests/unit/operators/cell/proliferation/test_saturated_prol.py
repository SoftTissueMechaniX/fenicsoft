r"""Unit tests for :class:`~fenicsoft.operators.cell.SaturatedProliferation` (requires ``dolfin``)."""

from typing import Any
from unittest.mock import MagicMock

import dolfin
import pytest

from fenicsoft.operators.cell import SaturatedProliferation

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dolfin_objects() -> dict[str, MagicMock]:
	r"""Mocked ``phi_c``, test function and measure, with ``r = 2`` and ``phi_c_max = 1``."""
	return {
		"phi_c": MagicMock(),
		"r": 2.0,
		"phi_c_max": 1.0,
		"test_c": MagicMock(),
		"measure": MagicMock(),
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


def test_saturated_proliferation_construction(mock_dolfin_objects: dict[str, Any]) -> None:
	r"""Logistic residual :math:`-r (1 - \phi_c/\phi_{c,max}) \phi_c \delta\phi` builds from mocks."""
	op = SaturatedProliferation(
		phi_c=mock_dolfin_objects["phi_c"],
		r=mock_dolfin_objects["r"],
		phi_c_max=mock_dolfin_objects["phi_c_max"],
		test_c=mock_dolfin_objects["test_c"],
		measure=mock_dolfin_objects["measure"],
	)

	assert op.measure is mock_dolfin_objects["measure"]
	assert op.res_form is not None
	assert isinstance(op.res_form, MagicMock)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_saturated_proliferation_assembly_active_growth() -> None:
	r"""Unit cube, :math:`\phi_c = 0.5`, :math:`\phi_{c,max} = 1`, :math:`r = 2`, :math:`\delta\phi = 4`: -2."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	# Initialize Constants and linear fields
	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx)  # type: ignore

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-2.0)


def test_saturated_proliferation_assembly_fully_saturated() -> None:
	r"""At :math:`\phi_c = \phi_{c,max}` the residual is 0."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	# DANGER STATE: Local cell concentration exactly at maximum
	phi_c = dolfin.interpolate(dolfin.Constant(1.0), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx)  # type: ignore

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(0.0)


def test_saturated_proliferation_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: same setup gives the unscaled residual -2."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx)  # type: ignore
	assert op.scale_factor == pytest.approx(1.0)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-2.0)


def test_saturated_proliferation_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`-2 k`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 3.3e-5

	op = SaturatedProliferation(phi_c=phi_c, r=r, phi_c_max=phi_c_max, test_c=test_c, measure=dx, scale_factor=k)  # type: ignore
	assert op.scale_factor == pytest.approx(k)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(k * -2.0)
