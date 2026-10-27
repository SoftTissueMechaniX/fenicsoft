r"""Unit tests for the PK2 ``HyperElasticity`` operator.

:class:`~fenicsoft.operators.hyper_elasticity.pk2.HyperElasticity` (requires ``dolfin``, ``dolfin_mech``).
"""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.hyper_elasticity.pk2 import HyperElasticity

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_dependencies() -> dict[str, MagicMock]:
	r"""Mocked material (kinematics, ``pk2``, step/time setters), fields, measure, ``k_step = 2``."""
	material = MagicMock()
	kin = MagicMock()
	kin.C = MagicMock()
	material.kinematics = kin
	material.pk2 = MagicMock()

	# Explicitly mock the methods required by the ConstitutiveLaw interface
	material.set_k_step = MagicMock()
	material.update_time = MagicMock()

	return {
		"disp": MagicMock(),
		"disp_test": MagicMock(),
		"material": material,
		"measure": MagicMock(),
		"k_step": 2,
	}


# =============================================================================
# Tests: UFL Graph Construction
# =============================================================================


@patch("fenicsoft.operators.hyper_elasticity.pk2.residual.dolfin.inner")
@patch("fenicsoft.operators.hyper_elasticity.pk2.residual.dolfin.derivative")
def test_hyperelasticity_pk2_construction(
	mock_derivative: MagicMock,
	mock_inner: MagicMock,
	mock_dependencies: dict[str, Any],
) -> None:
	r"""The residual calls ``derivative`` and ``inner`` once each."""
	mock_dc_test = MagicMock()
	mock_derivative.return_value = mock_dc_test
	mock_inner.return_value = MagicMock()

	op = HyperElasticity(**mock_dependencies)

	assert op.res_form is not None
	mock_derivative.assert_called_once()
	mock_inner.assert_called_once()


# =============================================================================
# Tests: Time and Step Updates
# =============================================================================


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_value_at_t_step(mock_init: MagicMock, mock_dependencies: dict[str, Any]) -> None:
	r"""``set_value_at_t_step(0.75)`` calls ``material.set_k_step(2)`` and ``material.update_time(0.75)``."""
	op = HyperElasticity(**mock_dependencies)
	op.material = mock_dependencies["material"]
	op.k_step = mock_dependencies["k_step"]

	op.set_value_at_t_step(0.75)

	op.material.set_k_step.assert_called_once_with(2)
	op.material.update_time.assert_called_once_with(0.75)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


class MockMaterialPK2:
	r"""Material with constant PK2 stress :math:`10\,\mathbf{I}`."""

	def __init__(self, kinematics: Kinematics) -> None:
		r"""Stores the kinematics and sets ``pk2 = 10 I``."""
		self.kinematics = kinematics
		# Mock PK2 stress as a constant 10.0 * Identity matrix
		self.pk2 = dolfin.Constant(((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)))

	def set_k_step(self, k_step: int) -> None:
		r"""No-op."""
		pass

	def update_time(self, t_step: float) -> None:
		r"""No-op."""
		pass


def test_hyperelasticity_pk2_assembly_value() -> None:
	r"""Unit cube, u = 0, :math:`\mathbf{S} = 10\mathbf{I}`, :math:`\delta\mathbf{u} = (x, y, z)`: residual 30."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = Kinematics(u)
	dummy_material = MockMaterialPK2(kin)

	op = HyperElasticity(
		disp=u,
		disp_test=test_u,
		material=dummy_material,  # type: ignore
		measure=dx,
	)

	# Apply a controlled test field (delta_u = [x, y, z])
	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)

	# action() resolves the weak form into a computable scalar
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(30.0, rel=1e-12, abs=0.0)


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_dt_with_attribute(mock_init: MagicMock, mock_dependencies: dict[str, Any]) -> None:
	r"""``set_dt`` forwards ``dt`` to ``material.set_dt``."""
	op = HyperElasticity(**mock_dependencies)
	op.material = mock_dependencies["material"]

	# Explicitly mock the set_dt method
	op.material.set_dt = MagicMock()

	op.set_dt(0.05)

	# Verify the dt value was correctly delegated
	op.material.set_dt.assert_called_once_with(0.05)


@patch.object(HyperElasticity, "__init__", return_value=None)
def test_set_dt_without_attribute(mock_init: MagicMock, mock_dependencies: dict[str, Any]) -> None:
	r"""``set_dt`` is a no-op for a material without ``set_dt``."""
	op = HyperElasticity(**mock_dependencies)

	# Use a standard object to guarantee it does not have the mock methods attached
	class BasicMaterial:
		pass

	op.material = BasicMaterial()

	try:
		op.set_dt(0.05)
	except AttributeError:
		pytest.fail("set_dt raised AttributeError; the hasattr check failed to protect missing attributes.")


def test_hyperelasticity_pk2_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: unscaled residual 30."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = Kinematics(u)
	dummy_material = MockMaterialPK2(kin)

	op = HyperElasticity(disp=u, disp_test=test_u, material=dummy_material, measure=dx)  # type: ignore
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(30.0, rel=1e-12, abs=0.0)


def test_hyperelasticity_pk2_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`30 k`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = Kinematics(u)
	dummy_material = MockMaterialPK2(kin)
	k = 1.9e-2

	op = HyperElasticity(disp=u, disp_test=test_u, material=dummy_material, measure=dx, scale_factor=k)  # type: ignore
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * 30.0, rel=1e-12, abs=0.0)
