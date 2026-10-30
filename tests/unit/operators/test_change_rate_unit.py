r"""Unit tests for ``ChangeRate``, residual :math:`\int q\, (f - f_{old}) / \Delta t\, dx`.

:class:`~fenicsoft.operators.change_rate.ChangeRate` (requires ``dolfin``, ``dolfin_mech``).
"""

import dolfin
import pytest
from dolfin_mech import core

from fenicsoft.operators.change_rate import ChangeRate


@pytest.fixture
def basic_setup() -> tuple:  # type: ignore
	r"""``(f, f_old, q, dx)`` on CG1 over ``UnitSquareMesh(1, 1)``."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	vec = dolfin.FunctionSpace(mesh, "CG", 1)
	f = dolfin.Function(vec)
	f_old = dolfin.Function(vec)
	q = dolfin.TestFunction(vec)
	dx = dolfin.Measure("dx", domain=mesh)
	return f, f_old, q, dx


def test_change_rate_initialization(basic_setup: tuple) -> None:  # type: ignore
	r"""The residual is a form and ``tv_dt`` a ``TimeVaryingConstant`` initialized to 0."""
	f, f_old, q, dx = basic_setup
	op = ChangeRate(f, f_old, q, dx=dx)

	assert hasattr(op.res_form, "integrals")
	assert isinstance(op.tv_dt, core.TimeVaryingConstant)
	assert float(op.tv_dt.val) == pytest.approx(0.0, abs=1e-12)


def test_change_rate_set_dt(basic_setup: tuple) -> None:  # type: ignore
	r"""``set_dt(0.5)`` sets ``tv_dt`` to 0.5."""
	f, f_old, q, dx = basic_setup
	op = ChangeRate(f, f_old, q, dx=dx)

	new_dt = 0.5
	op.set_dt(new_dt)

	assert float(op.tv_dt.val) == pytest.approx(new_dt, abs=1e-12)


def test_change_rate_missing_dx(basic_setup: tuple) -> None:  # type: ignore
	r"""``dx`` is a required argument: omitting it raises ``TypeError``."""
	f, f_old, q, _ = basic_setup
	with pytest.raises(TypeError, match="dx"):
		ChangeRate(f, f_old, q)  # type: ignore[call-arg]


def test_change_rate_assembly_value() -> None:
	r"""Unit square, :math:`f = 2`, :math:`f_{old} = 1`, :math:`\Delta t = 0.5`, unit weight: residual 2."""
	mesh = dolfin.UnitSquareMesh(5, 5)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	f = dolfin.interpolate(dolfin.Constant(2.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(1.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = ChangeRate(f, f_old, q, dx=dx)
	op.set_dt(0.5)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))

	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_change_rate_zero_residual() -> None:
	r"""With :math:`f = f_{old}` the residual vector is 0."""
	mesh = dolfin.UnitSquareMesh(4, 4)
	dx = dolfin.Measure("dx", domain=mesh)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)

	f = dolfin.interpolate(dolfin.Constant(5.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(5.0), fs)
	q = dolfin.TestFunction(fs)

	op = ChangeRate(f, f_old, q, dx=dx)
	op.set_dt(0.1)

	res_vector = dolfin.assemble(op.res_form)

	assert res_vector.norm("l2") == pytest.approx(0.0, abs=1e-15)


def test_change_rate_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: unscaled residual 2."""
	mesh = dolfin.UnitSquareMesh(5, 5)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	f = dolfin.interpolate(dolfin.Constant(2.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(1.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)

	op = ChangeRate(f, f_old, q, dx=dx)
	op.set_dt(0.5)

	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(2.0, rel=1e-12)


def test_change_rate_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`2 k`."""
	mesh = dolfin.UnitSquareMesh(5, 5)
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)

	f = dolfin.interpolate(dolfin.Constant(2.0), fs)
	f_old = dolfin.interpolate(dolfin.Constant(1.0), fs)
	q = dolfin.TestFunction(fs)
	w = dolfin.interpolate(dolfin.Constant(1.0), fs)
	k = 4.2

	op = ChangeRate(f, f_old, q, dx=dx, scale_factor=k)
	op.set_dt(0.5)

	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)
	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 2.0, rel=1e-12)
