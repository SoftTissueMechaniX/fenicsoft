r"""Unit tests for :class:`~fenicsoft.operators.cell.SaturatedProliferation` (requires ``dolfin``)."""

import dolfin
import pytest

from fenicsoft.operators.cell import SaturatedProliferation

R, PHI_C_MAX = 2.0, 0.1


def _residual_sum(phi_c_value: float) -> float:
	r"""Sum of the assembled residual on the unit cube for a uniform :math:`\Phi_c`.

	Args:
	    phi_c_value: Uniform :math:`\Phi_c`.

	Returns:
	    :math:`-r \langle 1 - \Phi_c/\Phi_c^{max} \rangle_+ \Phi_c` (unit volume).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	space = dolfin.FunctionSpace(mesh, "CG", 1)
	phi_c = dolfin.interpolate(dolfin.Constant(phi_c_value), space)
	op = SaturatedProliferation(phi_c, R, PHI_C_MAX, dolfin.TestFunction(space), dolfin.dx(domain=mesh))
	return float(dolfin.assemble(op.res_form).sum())


# =============================================================================
# Tests: clip at Phi_c,max
# =============================================================================


@pytest.mark.parametrize("phi_c", [0.0, 0.05, 0.099])
def test_saturated_proliferation_logistic_below_max(phi_c: float) -> None:
	r"""Below :math:`\Phi_c^{max}`: :math:`-r \Phi_c (1 - \Phi_c/\Phi_c^{max})`."""
	expected = -R * phi_c * (1.0 - phi_c / PHI_C_MAX)
	assert _residual_sum(phi_c) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("phi_c", [0.1, 0.15])
def test_saturated_proliferation_no_sink_at_or_above_max(phi_c: float) -> None:
	r"""At and above :math:`\Phi_c^{max}`: zero source (the unclipped term would be a sink above)."""
	assert _residual_sum(phi_c) == pytest.approx(0.0, rel=0.0, abs=1e-14)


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

	assert scalar_residual == pytest.approx(-2.0, rel=1e-12, abs=0.0)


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

	assert scalar_residual == pytest.approx(0.0, rel=0.0, abs=1e-14)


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
	assert op.scale_factor == pytest.approx(1.0, rel=1e-15, abs=0.0)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(-2.0, rel=1e-12, abs=0.0)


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
	assert op.scale_factor == pytest.approx(k, rel=1e-15, abs=0.0)

	delta_phi = dolfin.interpolate(dolfin.Constant(4.0), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(k * -2.0, rel=1e-12, abs=0.0)
