r"""Unit tests of :mod:`fenicsoft.operators.fluid_stress` (PK1 and PK2 ``FluidStress``).

Manufactured case: unit cube, homogeneous stretch :math:`\mathbf F = \mathrm{diag}(a, b, c)`, uniform :math:`p` and
:math:`\Phi_c`, test field :math:`\delta\mathbf u = (x, y, z)` so that :math:`\nabla\delta\mathbf u = \mathbf I`:

.. math::
	R = -s\, p\,(J - \Phi_c)\, \mathbf F^{-T} : \mathbf I = -s\, p\,(abc - \Phi_c)\Big(\frac1a + \frac1b + \frac1c\Big)

PK1 and PK2 must give the same value (:math:`\mathbf P : \delta\mathbf F = \mathbf S : \delta\mathbf E`).
"""

from typing import Any

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.fluid_stress import pk1, pk2

FORMS = [pk1.FluidStress, pk2.FluidStress]
PRESSURE = 10.0


def assemble_residual(
	operator_class: Any, stretches: tuple[float, float, float], phi_c: float | None, scale_factor: float | None
) -> float:
	r"""Assemble :math:`R` for :math:`\mathbf F = \mathrm{diag}(a, b, c)` and :math:`\delta\mathbf u = (x, y, z)`.

	Args:
	    operator_class: ``pk1.FluidStress`` or ``pk2.FluidStress``.
	    stretches: :math:`(a, b, c)`.
	    phi_c: :math:`\Phi_c`; ``None`` keeps the default (biphasic).
	    scale_factor: :math:`s`; ``None`` keeps the default.

	Returns:
	    The assembled residual.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	a, b, c = stretches
	u = dolfin.interpolate(
		dolfin.Expression(("(a-1)*x[0]", "(b-1)*x[1]", "(c-1)*x[2]"), a=a, b=b, c=c, degree=1), v_vec
	)
	kwargs: dict[str, Any] = {
		"kinematics": Kinematics(u),
		"function": dolfin.Constant(PRESSURE),
		"test": dolfin.TestFunction(v_vec),
		"measure": dolfin.Measure("dx", domain=mesh),
	}
	if phi_c is not None:
		kwargs["phi_c"] = dolfin.Constant(phi_c)
	if scale_factor is not None:
		kwargs["scale_factor"] = scale_factor
	operator = operator_class(**kwargs)
	delta_u = dolfin.interpolate(dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1), v_vec)
	return dolfin.assemble(dolfin.action(operator.res_form, delta_u))


def expected_residual(stretches: tuple[float, float, float], phi_c: float, scale_factor: float) -> float:
	r""":math:`-s\, p\,(abc - \Phi_c)(1/a + 1/b + 1/c)`."""
	a, b, c = stretches
	return -scale_factor * PRESSURE * (a * b * c - phi_c) * (1 / a + 1 / b + 1 / c)


@pytest.mark.parametrize("operator_class", FORMS)
def test_default_is_biphasic_and_unscaled(operator_class: Any) -> None:
	r"""Defaults :math:`\Phi_c = 0`, :math:`s = 1`; at :math:`\mathbf u = 0`: :math:`R = -3p = -30`."""
	residual = assemble_residual(operator_class, (1.0, 1.0, 1.0), phi_c=None, scale_factor=None)
	assert residual == pytest.approx(-30.0, rel=1e-12)


@pytest.mark.parametrize("operator_class", FORMS)
def test_cells_reduce_the_pressure(operator_class: Any) -> None:
	r"""At :math:`\mathbf u = 0`, :math:`\Phi_c = 0.2`: :math:`R = -3p(1 - 0.2) = -24`."""
	residual = assemble_residual(operator_class, (1.0, 1.0, 1.0), phi_c=0.2, scale_factor=None)
	assert residual == pytest.approx(-24.0, rel=1e-12)


@pytest.mark.parametrize("operator_class", FORMS)
@pytest.mark.parametrize("phi_c", [0.0, 0.2])
@pytest.mark.parametrize("scale_factor", [1.0, 2.5e-2])
def test_finite_stretch(operator_class: Any, phi_c: float, scale_factor: float) -> None:
	r"""Finite stretch :math:`(1.2, 0.9, 1.1)`: analytical value (module docstring)."""
	stretches = (1.2, 0.9, 1.1)
	residual = assemble_residual(operator_class, stretches, phi_c=phi_c, scale_factor=scale_factor)
	assert residual == pytest.approx(expected_residual(stretches, phi_c, scale_factor), rel=1e-12)


@pytest.mark.parametrize("operator_class", FORMS)
def test_attributes(operator_class: Any) -> None:
	"""``measure`` and ``scale_factor`` are stored."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	dx = dolfin.Measure("dx", domain=mesh)
	operator = operator_class(
		kinematics=Kinematics(dolfin.Function(v_vec)),
		function=dolfin.Constant(1.0),
		test=dolfin.TestFunction(v_vec),
		measure=dx,
		scale_factor=3.0,
	)
	assert operator.measure is dx
	assert operator.scale_factor == 3.0
