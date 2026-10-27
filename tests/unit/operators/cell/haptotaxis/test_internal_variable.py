r"""Unit tests for :class:`~fenicsoft.operators.cell.SubstrateProjection` (requires ``dolfin``)."""

from typing import Any
from unittest.mock import MagicMock

import dolfin
import pytest

from fenicsoft.operators.cell import SubstrateProjection

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dolfin_objects() -> dict[str, Any]:
	r"""Mocked trial/test functions, :math:`J`, measure, and ``phi_s0 = 0.5``."""
	return {
		"phi_s_func": MagicMock(),  # Continuous trial function
		"test_phi_s": MagicMock(),  # Test function
		"kin_j": MagicMock(),  # Jacobian
		"phi_s0": 0.5,  # Reference volume fraction (float or Constant)
		"measure": MagicMock(),  # dx measure
	}


# =============================================================================
# Tests: Initialization and UFL Graph Construction
# =============================================================================


def test_substrate_projection_construction(mock_dolfin_objects: dict[str, Any]) -> None:
	r"""The residual :math:`(\phi_s - \phi_{s0}/J)\,\delta\phi_s\,dx` builds from mocks."""
	operator = SubstrateProjection(
		phi_s_func=mock_dolfin_objects["phi_s_func"],
		test_phi_s=mock_dolfin_objects["test_phi_s"],
		kin_j=mock_dolfin_objects["kin_j"],
		phi_s0=mock_dolfin_objects["phi_s0"],
		measure=mock_dolfin_objects["measure"],
	)

	# Verify attributes
	assert operator.measure is mock_dolfin_objects["measure"]
	assert operator.res_form is not None

	# Since res_form is built via MagicMock operator overloading, it evaluates
	# to a new Mock object if the syntax (phi_s_func - (phi_s0 / kin_j)) * test * dx is valid.
	assert isinstance(operator.res_form, MagicMock)


# =============================================================================
# Tests: Singularities / Edge Cases
# =============================================================================


def test_substrate_projection_jacobian_singularity(mock_dolfin_objects: dict[str, Any]) -> None:
	r"""A division error in :math:`\phi_{s0} / J` (collapsed element) propagates."""
	# Force the mocked Jacobian to raise a ZeroDivisionError when it is
	# placed in the denominator (using the right-side division dunder method).
	mock_kin_j = mock_dolfin_objects["kin_j"]
	mock_kin_j.__rtruediv__.side_effect = ZeroDivisionError("Jacobian J cannot be zero")

	with pytest.raises(ZeroDivisionError, match="Jacobian J cannot be zero"):
		SubstrateProjection(
			phi_s_func=mock_dolfin_objects["phi_s_func"],
			test_phi_s=mock_dolfin_objects["test_phi_s"],
			kin_j=mock_kin_j,
			phi_s0=mock_dolfin_objects["phi_s0"],
			measure=mock_dolfin_objects["measure"],
		)


def test_substrate_projection_assembly_value() -> None:
	r"""Unit cube, :math:`\phi_s = 5`, :math:`\phi_{s0} = 1.5`, :math:`J = 0.5`, :math:`\delta\phi_s = 2`: 4."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_s_func = dolfin.interpolate(dolfin.Constant(5.0), fs)
	phi_s0 = dolfin.Constant(1.5)
	kin_j = dolfin.Constant(0.5)

	test_phi_s = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SubstrateProjection(phi_s_func=phi_s_func, test_phi_s=test_phi_s, kin_j=kin_j, phi_s0=phi_s0, measure=dx)  # type:ignore

	delta_phi_s = dolfin.interpolate(dolfin.Constant(2.0), fs)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi_s))

	# 5. Assert the assembled math matches our manual calculation exactly
	assert scalar_residual == pytest.approx(4.0, rel=1e-12, abs=0.0)


def test_substrate_projection_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: same setup gives the unscaled residual 4."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_s_func = dolfin.interpolate(dolfin.Constant(5.0), fs)
	phi_s0 = dolfin.Constant(1.5)
	kin_j = dolfin.Constant(0.5)

	test_phi_s = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SubstrateProjection(phi_s_func=phi_s_func, test_phi_s=test_phi_s, kin_j=kin_j, phi_s0=phi_s0, measure=dx)  # type:ignore
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_phi_s = dolfin.interpolate(dolfin.Constant(2.0), fs)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi_s))

	assert scalar_residual == pytest.approx(4.0, rel=1e-12, abs=0.0)


def test_substrate_projection_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`4 k`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	phi_s_func = dolfin.interpolate(dolfin.Constant(5.0), fs)
	phi_s0 = dolfin.Constant(1.5)
	kin_j = dolfin.Constant(0.5)

	test_phi_s = dolfin.TestFunction(fs)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 9.4e-2

	op = SubstrateProjection(
		phi_s_func=phi_s_func, test_phi_s=test_phi_s, kin_j=kin_j, phi_s0=phi_s0, measure=dx, scale_factor=k
	)  # type:ignore
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_phi_s = dolfin.interpolate(dolfin.Constant(2.0), fs)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi_s))

	assert scalar_residual == pytest.approx(k * 4.0, rel=1e-12, abs=0.0)
