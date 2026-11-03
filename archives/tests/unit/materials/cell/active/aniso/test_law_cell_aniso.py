"""Unit tests for the Hill-type Anisotropic Active Stress law.

This module validates the initialisation, time-dependent activation, and
explicit tensor assemblies (PK2, PK1, Cauchy) of the active muscle cell
constitutive law.
"""

import math
from unittest.mock import MagicMock

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

# Archived law: import it from the repository root (archives/ is not installed).
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
_REPO_ROOT = str(Path(__file__).resolve().parents[7])
if _REPO_ROOT not in sys.path:
	sys.path.insert(0, _REPO_ROOT)
from archives.src.fenicsoft.materials.cell.active.aniso.law import Constitutive, Parameters  # noqa: E402
from fenicsoft.materials.cell.active.iso.law import ActivePowerConfig

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def unit_cube_kinematics() -> Kinematics:
	"""Provides a Kinematics object based on a 1x1x1 FEniCS UnitCubeMesh.

	The displacement is initialized to zero by default.

	Returns:
	    Kinematics: The kinematics tracker linked to a vector function space.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(v_vec)
	return Kinematics(U=u)


@pytest.fixture
def dummy_simulation_steps() -> list[MagicMock]:
	"""Provides mocked simulation step configurations for time updates.

	Returns:
	    list[MagicMock]: A list containing one step representing
	    time :math:`t` from 0.0 to 1.0.
	"""
	step = MagicMock()
	step.t_ini = 0.0
	step.t_fin = 1.0
	return [step]


# =============================================================================
# Tests: Logic & Edge Cases
# =============================================================================


def test_missing_config_early_return(
	unit_cube_kinematics: Kinematics,
	dummy_simulation_steps: list[MagicMock],
) -> None:
	"""Forces the coverage of the early return branch in update_time.

	By switching to a non-existent step (e.g., 99), `_current_config`
	becomes None. Calling `update_time` must then safely hit the early
	`return` statement without crashing.
	"""
	cfg = ActivePowerConfig.constant(k_step=0, value=1.0)

	params = Parameters(
		phi_c=dolfin.Constant(0.2),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[cfg],
		f_max=50.0,
		simulation_steps=dummy_simulation_steps,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)

	# Force a switch to an unknown step
	law.set_k_step(99)

	# Verify that the internal config was indeed nullified
	assert law._current_config is None  # type: ignore

	# This triggers `if self._current_config is None: return`
	try:
		law.update_time(0.5)
	except Exception as e:
		pytest.fail(f"update_time crashed instead of returning early: {e}")


# =============================================================================
# Tests: Time Integration & Activation Logic
# =============================================================================


def test_update_time_with_manager(
	unit_cube_kinematics: Kinematics,
	dummy_simulation_steps: list[MagicMock],
) -> None:
	"""Tests that a standard manager (ramp/constant) correctly updates the active power."""
	# A ramp from 0.0 to 10.0
	cfg = ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=10.0)

	params = Parameters(
		phi_c=dolfin.Constant(0.2),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[cfg],
		f_max=50.0,
		simulation_steps=dummy_simulation_steps,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)

	# Trigger time update at 50% of the step
	law.update_time(0.5)

	# The ramp goes from 0 to 10. At 50%, it should be 5.0
	assert law.current_activation == pytest.approx(5.0)


def test_time_update_with_function(
	unit_cube_kinematics: Kinematics,
	dummy_simulation_steps: list[MagicMock],
) -> None:
	r"""Verifies that a functional activation config updates the active power.

	Given an ActivePowerConfig defined by a mathematical function:

	.. math::
	    \alpha(t) = 0.5 + 0.25 t

	When the global time is updated to :math:`t_{step} = 0.4` (which corresponds to
	:math:`t_{glob} = 0.4` in a 0.0 to 1.0 step),

	Then the internal current_activation property must equal exactly:

	.. math::
	    \alpha(0.4) = 0.5 + 0.25 \times 0.4 = 0.6
	"""

	def activation_func(t: float) -> float:
		return 0.5 + 0.25 * t

	cfg = ActivePowerConfig.function(k_step=0, func=activation_func)

	params = Parameters(
		phi_c=dolfin.Constant(0.2),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[cfg],
		f_max=50.0,
		simulation_steps=dummy_simulation_steps,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)

	# Trigger time update at 40% of the step
	law.update_time(0.4)

	assert law.current_activation == pytest.approx(0.6)


def test_f_force_length_floors_non_positive_inv4(
	unit_cube_kinematics: Kinematics,
	dummy_simulation_steps: list[MagicMock],
) -> None:
	r"""Verifies f_force_length floors I4 instead of propagating an unguarded sqrt.

	Prescribes a degenerate displacement field that makes the fiber-direction
	stretch invariant :math:`I_4 = \mathbf{f}_0 \cdot \mathbf{C} \cdot \mathbf{f}_0`
	come out to exactly 0 -- below the :math:`10^{-6}` floor in
	:attr:`Constitutive.f_force_length` -- reproducing, as a single deterministic
	evaluation, the kind of at-or-below-zero :math:`I_4` a not-yet-converged Newton
	trial iterate can transiently produce (see that property's own ``.. warning::``
	for the real devcontainer crash -- ``Warning! Residual is NaN!``, both in a
	Stage A force ramp and a Stage B release step -- this floor fixes; a plain
	``inv4 + dolfin.DOLFIN_EPS`` guard reproduced the identical crash and was
	replaced by this floor).

	.. math::
	    \mathbf{u}(x, y, z) = [-x, 0, 0]^T \implies F_{xx} = 1 + \partial u_x/\partial x = 0

	With fibers aligned along x (:math:`\mathbf{f}_0 = [1,0,0]^T`):

	.. math::
	    I_4 = C_{xx} = F_{xx}^2 = 0

	Floored to :math:`10^{-6}`, giving :math:`\lambda_c = \sqrt{10^{-6}} = 10^{-3}`
	-- a finite, well-defined value -- rather than an unguarded ``sqrt(0)`` (whose
	*derivative*, not its value, is singular at 0; the floor exists precisely
	because a not-yet-converged Newton trial iterate can push the raw argument to a
	genuinely *negative* value elsewhere in the mesh, where the pre-floor expression
	would be invalid, not merely non-differentiable).
	"""
	mesh = unit_cube_kinematics.U.function_space().mesh()
	u_expr = dolfin.Expression(("-1.0*x[0]", "0.0", "0.0"), degree=1)
	unit_cube_kinematics.U.assign(dolfin.interpolate(u_expr, unit_cube_kinematics.U.function_space()))

	cfg = ActivePowerConfig.constant(k_step=0, value=1.0)
	params = Parameters(
		phi_c=dolfin.Constant(0.2),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[cfg],
		f_max=50.0,
		simulation_steps=dummy_simulation_steps,
		use_force_length=True,
		lmbda_opt=1.05,
		W=0.2,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)

	dx = dolfin.dx(domain=mesh)
	assembled_f_fl = dolfin.assemble(law.f_force_length * dx)

	floored_lmbda_c = math.sqrt(1.0e-6)
	expected_f_fl = math.exp(-(((floored_lmbda_c - 1.05) / 0.2) ** 2))

	assert math.isfinite(assembled_f_fl)
	assert assembled_f_fl == pytest.approx(expected_f_fl, rel=1e-6)


def test_f_force_length_disabled(
	unit_cube_kinematics: Kinematics,
	dummy_simulation_steps: list[MagicMock],
) -> None:
	"""Verifies that disabling the force-length relationship yields a factor of 1.0.

	When use_force_length is set to False in the parameters, the property
	f_force_length must return a UFL Constant strictly equal to 1.0, bypassing
	the stretch invariant calculations.
	"""
	cfg = ActivePowerConfig.constant(k_step=0, value=1.0)

	params = Parameters(
		phi_c=dolfin.Constant(0.2),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[cfg],
		f_max=50.0,
		simulation_steps=dummy_simulation_steps,
		use_force_length=False,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)

	assert float(law.f_force_length) == pytest.approx(1.0)


# =============================================================================
# Tests: Explicit Assembly (Manufactured Solutions)
# =============================================================================


def test_active_stress_tensors_assembly_exact(
	unit_cube_kinematics: Kinematics,
	dummy_simulation_steps: list[MagicMock],
) -> None:
	r"""Tests the exact evaluation of the active stress tensors (PK2, PK1, Cauchy).

	This test prescribes a specific non-trivial displacement on a 1x1x1 cube:

	.. math::
	    \mathbf{u}(x, y, z) = [0.1x, 0.0, 0.0]^T

	This yields the following macroscopic kinematics:

	.. math::
	    \mathbf{F} &= \text{diag}(1.1, 1.0, 1.0) \\
	    J &= 1.1 \\
	    \mathbf{C} &= \text{diag}(1.21, 1.0, 1.0)

	Fibers are aligned strictly along the X-axis:

	.. math::
	    \mathbf{f}_0 &= [1, 0, 0]^T \\
	    \mathbf{M} &= \mathbf{f}_0 \otimes \mathbf{f}_0 = \text{diag}(1, 0, 0) \\
	    I_4 &= \mathbf{f}_0 \cdot \mathbf{C} \cdot \mathbf{f}_0 = 1.21 \\
	    \lambda_c &= \sqrt{I_4} = 1.1

	Given the biological material parameters:

	.. math::
	    \phi_{c,ref} &= 0.22 \implies \phi_{c,euler} = \frac{0.22}{1.1} = 0.2 \\
	    P_{max} &= 50.0 \\
	    \alpha(t) &= 0.5 \\
	    \lambda_{opt} &= 1.05 \\
	    W &= 0.2

	The Force-Length Gaussian factor :math:`f_{FL}` becomes:

	.. math::
	    f_{FL} &= \exp\left(-\left(\frac{\lambda_c - \lambda_{opt}}{W}\right)^2\right) \\
               &= \exp\left(-\left(\frac{1.1 - 1.05}{0.2}\right)^2\right) \\
               &= \exp(-0.0625) \approx 0.9394130628

	The active PK2 stress :math:`\mathbf{S}_{act}` is:

	.. math::
	    \mathbf{S}_{act} &= \phi_{c,euler} P_{max} \alpha(t) f_{FL} \mathbf{M} \\
	    &= 0.2 \times 50.0 \times 0.5 \times f_{FL} \text{diag}(1, 0, 0) \\
	    S_{xx} &\approx 4.69706531

	The active PK1 stress :math:`\mathbf{P}_{act}` is (:math:`\mathbf{P} = \mathbf{F} \mathbf{S}`):

	.. math::
	    P_{xx} = F_{xx} S_{xx} = 1.1 \times 4.69706531 \approx 5.16677184

	The active Cauchy stress :math:`\boldsymbol{\sigma}_{act}= J^{-1} \mathbf{P} \mathbf{F}^T`:

	.. math::
	    \sigma_{xx} = \frac{P_{xx} F_{xx}}{J} = \frac{5.16677184 \times 1.1}{1.1} = P_{xx} \approx 5.16677184

	The test assembles the (0,0) component of each stress tensor integrated
	over the unit volume to verify mathematical exactness.
	"""
	# Prescribe the exact displacement field u = [0.1*x, 0, 0]
	mesh = unit_cube_kinematics.U.function_space().mesh()
	u_expr = dolfin.Expression(("0.1*x[0]", "0.0", "0.0"), degree=1)
	unit_cube_kinematics.U.assign(dolfin.interpolate(u_expr, unit_cube_kinematics.U.function_space()))

	cfg = ActivePowerConfig.constant(k_step=0, value=0.5)

	params = Parameters(
		phi_c=dolfin.Constant(0.22),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[cfg],
		f_max=50.0,
		simulation_steps=dummy_simulation_steps,
		use_force_length=True,
		lmbda_opt=1.05,
		W=0.2,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)
	law.update_time(0.0)  # Applies the 0.5 activation

	expected_f_fl = math.exp(-0.0625)
	expected_s_xx = 5.0 * expected_f_fl
	expected_p_xx = 1.1 * expected_s_xx
	expected_cauchy_xx = expected_p_xx  # Due to F_xx / J canceling out (1.1 / 1.1)

	extract_xx = dolfin.Constant(((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
	dx = dolfin.dx(domain=mesh)

	pk2_form = dolfin.inner(law.pk2, extract_xx) * dx
	assembled_s_xx = dolfin.assemble(pk2_form)
	assert assembled_s_xx == pytest.approx(expected_s_xx, rel=1e-6)

	pk1_form = dolfin.inner(law.pk1, extract_xx) * dx
	assembled_p_xx = dolfin.assemble(pk1_form)
	assert assembled_p_xx == pytest.approx(expected_p_xx, rel=1e-6)

	cauchy_form = dolfin.inner(law.cauchy, extract_xx) * dx
	assembled_cauchy_xx = dolfin.assemble(cauchy_form)
	assert assembled_cauchy_xx == pytest.approx(expected_cauchy_xx, rel=1e-6)
