r"""Unit tests for :class:`~fenicsoft.operators.cell.Proliferation` (requires ``dolfin``)."""

from typing import Any
from unittest.mock import MagicMock

import dolfin
import pytest

from fenicsoft.operators.cell import Proliferation

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dolfin_objects() -> dict[str, MagicMock]:
	r"""Mocked ``phi_c``, test function and measure, with ``r = 2.5``."""
	return {
		"phi_c": MagicMock(),
		"r": 2.5,  # Proliferation rate
		"test_c": MagicMock(),
		"measure": MagicMock(),
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


def test_proliferation_construction(mock_dolfin_objects: dict[str, Any]) -> None:
	r"""The residual :math:`-r \phi_c \delta\phi\, dx` builds from mocks."""
	op = Proliferation(
		phi_c=mock_dolfin_objects["phi_c"],
		r=mock_dolfin_objects["r"],
		test_c=mock_dolfin_objects["test_c"],
		measure=mock_dolfin_objects["measure"],
	)

	# Verify attributes
	assert op.measure is mock_dolfin_objects["measure"]
	assert op.res_form is not None

	# Since res_form is built via MagicMock operator overloading, it evaluates
	# to a new Mock object if the syntax (-r * phi_c * test_c * measure) is valid.
	assert isinstance(op.res_form, MagicMock)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_proliferation_assembly_value() -> None:
	r"""Unit cube, :math:`\phi_c = 3`, :math:`r = 2`, :math:`\delta\phi = 4`: :math:`-r \phi_c \delta\phi = -24`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(3.0), v_scalar)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = Proliferation(phi_c=phi_c, r=r, test_c=test_c, measure=dx)  # type: ignore

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-24.0, rel=1e-12, abs=0.0)


def test_proliferation_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: same setup gives the unscaled residual -24."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(3.0), v_scalar)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = Proliferation(phi_c=phi_c, r=r, test_c=test_c, measure=dx)  # type: ignore
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-24.0, rel=1e-12, abs=0.0)


def test_proliferation_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`-24 k`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_c = dolfin.interpolate(dolfin.Constant(3.0), v_scalar)
	r = dolfin.Constant(2.0)

	test_c = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 1.2e-4

	op = Proliferation(phi_c=phi_c, r=r, test_c=test_c, measure=dx, scale_factor=k)  # type: ignore
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(k * -24.0, rel=1e-12, abs=0.0)
