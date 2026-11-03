r"""Unit tests for ``DarcyGradient``, residual :math:`\int \nabla q \cdot (\mathbf{K} \nabla p)\, dx`.

:class:`~fenicsoft.operators.darcy_gradient.DarcyGradient` (requires ``dolfin``).
"""

import dolfin
import pytest

from fenicsoft.operators.darcy_gradient import DarcyGradient


@pytest.fixture
def darcy_setup() -> tuple:  # type:ignore
	r"""``(p, q, K, dx)`` on CG1 over ``UnitSquareMesh(1, 1)``, :math:`\mathbf{K} = 10^{-3}\mathbf{I}`."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	vec = dolfin.FunctionSpace(mesh, "CG", 1)
	p = dolfin.Function(vec)
	q = dolfin.TestFunction(vec)
	k_val = 1e-3
	perm = dolfin.Constant(((k_val, 0), (0, k_val)))
	dx = dolfin.Measure("dx", domain=mesh)
	return p, q, perm, dx


def test_darcy_gradient_initialization(darcy_setup: tuple) -> None:  # type:ignore
	r"""The residual is a form and ``measure`` is stored."""
	p, q, perm, dx = darcy_setup
	op = DarcyGradient(p, q, perm, dx=dx)

	assert hasattr(op.res_form, "integrals")
	assert op.measure == dx


def test_darcy_flux_assembly_value() -> None:
	r"""Unit square, :math:`p = w = x`, :math:`\mathbf{K} = 2\mathbf{I}`: residual 2."""
	mesh = dolfin.UnitSquareMesh(10, 10)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	perm = dolfin.Constant(((2.0, 0.0), (0.0, 2.0)))

	op = DarcyGradient(p, q, perm, dx=dx)

	# action(L, w) replaces the TestFunction in L with the Function w
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_darcy_anisotropy_integration() -> None:
	r"""With :math:`p = w = y` and :math:`\mathbf{K} = \mathrm{diag}(100, 0)` the residual is 0."""
	mesh = dolfin.UnitSquareMesh(5, 5)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[1]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[1]", degree=1), press)

	perm = dolfin.Constant(((100.0, 0.0), (0.0, 0.0)))

	op = DarcyGradient(p, q, perm, dx=dx)
	val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert pytest.approx(val, abs=1e-12) == 0.0


def test_darcy_gradient_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: unscaled residual 2."""
	mesh = dolfin.UnitSquareMesh(10, 10)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	perm = dolfin.Constant(((2.0, 0.0), (0.0, 2.0)))

	op = DarcyGradient(p, q, perm, dx=dx)

	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_darcy_gradient_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`2 k`."""
	mesh = dolfin.UnitSquareMesh(10, 10)
	press = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	p = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	q = dolfin.TestFunction(press)
	w = dolfin.interpolate(dolfin.Expression("x[0]", degree=1), press)
	perm = dolfin.Constant(((2.0, 0.0), (0.0, 2.0)))
	k = 0.37

	op = DarcyGradient(p, q, perm, dx=dx, scale_factor=k)

	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 2.0, rel=1e-12)
