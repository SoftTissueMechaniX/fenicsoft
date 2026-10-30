r"""Unit tests for ``SaturatedHaptotaxisFlux`` and ``SaturatedHaptotaxisFluxSmooth``.

:class:`~fenicsoft.operators.cell.SaturatedHaptotaxisFlux`,
:class:`~fenicsoft.operators.cell.SaturatedHaptotaxisFluxSmooth` (requires ``dolfin``, ``dolfin_mech``).

Manufactured case: unit cube, :math:`\mathbf u = \mathbf 0` (:math:`J = 1`, :math:`\mathbf C^{-1} = \mathbf I`),
:math:`\phi_{c,max} = 1`, :math:`h_\phi = 2`, :math:`\rho_s = 1`, substrate :math:`3x`, test :math:`4x`:

.. math::
	\mathbf Q = \langle 1 - \phi_c/\phi_{c,max}\rangle_+\, h_\phi \phi_c \mathbf{C}^{-1} \nabla(\rho_s \phi_s)
	= (6\langle 1 - \phi_c\rangle_+\phi_c, 0, 0), \qquad
	R = -s\,\mathbf Q \cdot \nabla\delta = -24 s\,\langle 1 - \phi_c\rangle_+\phi_c

(:math:`-6` at :math:`\phi_c = 0.5`, :math:`-4.5` at :math:`\phi_c = 0.75`, 0 from :math:`\phi_c = \phi_{c,max}` on).
"""

from types import SimpleNamespace
from typing import Any

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.cell import (
	SaturatedHaptotaxisFlux,
	SaturatedHaptotaxisFluxSmooth,
)

#: Keyword of the substrate fraction of each flux (raw :math:`\phi_{s0}` or projected :math:`\tilde\phi_s`).
SUBSTRATE_KEYWORD = {SaturatedHaptotaxisFlux: "phi_s_0", SaturatedHaptotaxisFluxSmooth: "phi_s_smooth"}
FLUXES = [SaturatedHaptotaxisFlux, SaturatedHaptotaxisFluxSmooth]


def _manufactured(flux_cls: type, phi_c_value: float, **kwargs: Any) -> tuple[Any, float]:
	r"""Build ``flux_cls`` on the manufactured case (module docstring) and assemble :math:`R(\delta = 4x)`.

	Args:
	    flux_cls: :class:`SaturatedHaptotaxisFlux` or :class:`SaturatedHaptotaxisFluxSmooth`.
	    phi_c_value: Uniform :math:`\phi_c`.
	    **kwargs: Extra constructor arguments (``scale_factor``).

	Returns:
	    The operator and the assembled residual.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	substrate = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)
	op = flux_cls(
		phi_c=dolfin.interpolate(dolfin.Constant(phi_c_value), v_scalar),
		rho_s=dolfin.Constant(1.0),
		problem=SimpleNamespace(kinematics=Kinematics(u)),
		h_phi=dolfin.Constant(2.0),
		phi_c_max=dolfin.Constant(1.0),
		test=dolfin.TestFunction(v_scalar),
		measure=dolfin.Measure("dx", domain=mesh),
		**{SUBSTRATE_KEYWORD[flux_cls]: substrate},
		**kwargs,
	)
	delta = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	return op, dolfin.assemble(dolfin.action(op.res_form, delta))


@pytest.mark.parametrize("flux_cls", FLUXES)
@pytest.mark.parametrize(
	("phi_c", "expected"),
	[
		(0.5, -6.0),  # half saturated
		(0.75, -4.5),  # factor <1 - phi_c>_+ = 0.25
		(1.0, 0.0),  # phi_c = phi_c_max: switched off
		(1.5, 0.0),  # phi_c > phi_c_max: clipped at 0, no reversed flux
	],
)
def test_saturated_flux_residual(flux_cls: type, phi_c: float, expected: float) -> None:
	r""":math:`R = -24\,\langle 1 - \phi_c\rangle_+\phi_c` (module docstring)."""
	op, residual = _manufactured(flux_cls, phi_c)
	assert op.scale_factor == pytest.approx(1.0, rel=0.0, abs=0.0)
	assert residual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("flux_cls", FLUXES)
def test_saturated_flux_scale_factor(flux_cls: type) -> None:
	r"""``scale_factor = s`` multiplies the residual: :math:`-6 s` at :math:`\phi_c = 0.5`."""
	scale = 5.7e-3
	op, residual = _manufactured(flux_cls, 0.5, scale_factor=scale)
	assert op.scale_factor == pytest.approx(scale, rel=0.0, abs=0.0)
	assert residual == pytest.approx(-6.0 * scale, rel=1e-12, abs=0.0)
