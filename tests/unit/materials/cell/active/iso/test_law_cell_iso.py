r"""Unit tests for the isotropic active cell law (:mod:`fenicsoft.materials.cell.active.iso`). Requires ``dolfin``."""

import math
from typing import Any, Callable
from unittest.mock import MagicMock

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.cell.active.iso import (
	ActivePowerConfig,
	Constitutive,
	Parameters,
)

# =============================================================================
# Fixtures
# =============================================================================


class MockStep:
	r"""Fake step with ``t_ini`` and ``t_fin`` (global time reconstruction)."""

	def __init__(self, t_ini: float, t_fin: float):
		r"""Store the step bounds."""
		self.t_ini = t_ini
		self.t_fin = t_fin


@pytest.fixture
def standard_parameters() -> Parameters:
	r"""Parameters with a constant step 0 and a ramp step 1, :math:`\lambda = 50`."""
	phi_c_mock = MagicMock()
	steps_mock = [MagicMock(), MagicMock()]
	configs = [
		ActivePowerConfig.constant(k_step=0, value=1.0),
		ActivePowerConfig.ramp(k_step=1, ini=1.0, fin=5.0),
	]
	return Parameters(phi_c=phi_c_mock, power_configs=configs, simulation_steps=steps_mock, lmbda=50.0)


@pytest.fixture
def empty_parameters() -> Parameters:
	r"""Parameters without power configs or steps."""
	return Parameters(
		phi_c=MagicMock(),
		power_configs=[],
		simulation_steps=[],
	)


# =============================================================================
# Tests: Constitutive Law Logic and Branching
# =============================================================================


def test_constitutive_power_is_schedule_constant(mock_kinematics: MagicMock, standard_parameters: Parameters) -> None:
	r"""``p_cell`` is the schedule's ``p_act`` (one UFL constant) and starts at 0."""
	law = Constitutive(mock_kinematics, standard_parameters)

	assert law.p_cell is law.schedule.p_act
	assert law.current_power == 0.0


def test_constitutive_delegates_to_the_schedule(mock_kinematics: MagicMock, standard_parameters: Parameters) -> None:
	r"""``set_k_step``/``update_time`` drive the schedule: step 1 ramp 1 -> 5 gives 3 at mid-step."""
	law = Constitutive(mock_kinematics, standard_parameters)

	law.set_k_step(1)
	law.update_time(0.5)

	assert law.current_power == pytest.approx(3.0, rel=1e-12, abs=0.0)
	assert law.current_power == law.schedule.value


def test_constitutive_empty_configs(mock_kinematics: MagicMock, empty_parameters: Parameters) -> None:
	r"""Without configs ``update_time`` leaves :math:`p_{cell} = 0`."""
	law = Constitutive(mock_kinematics, empty_parameters)
	law.update_time(0.5)

	assert law.current_power == 0.0


# =============================================================================
# Tests: Mathematical Formulations
# =============================================================================


PHI_C, POWER, LMBDA = 0.22, 50.0, 10.0
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


def test_constitutive_stress_tensors(
	deform: Callable[..., tuple[Any, Any]], ref_kin: Callable[..., Any], tensor_mean: Callable
) -> None:
	r"""Full tensors on :data:`GRAD_DEF` (:math:`\phi_{c0} = 0.22`, :math:`p = 50`, :math:`\lambda = 10`).

	.. math::
		\sigma_{act} = \frac{p\,\phi_{c0}/J}{1 + \lambda\phi_{c0}/J}, \quad
		\mathbf S = J\sigma_{act}\mathbf C^{-1}, \quad \mathbf P = \mathbf F\mathbf S, \quad
		\boldsymbol\sigma = \sigma_{act}\mathbf I
	"""
	kin, mesh = deform(GRAD_DEF)
	params = Parameters(
		phi_c=dolfin.Constant(PHI_C),  # type: ignore
		power_configs=[ActivePowerConfig.constant(k_step=0, value=POWER)],
		simulation_steps=[MockStep(0.0, 1.0)],  # type: ignore
		lmbda=LMBDA,
	)
	law = Constitutive(kinematics=kin, parameters=params)
	law.update_time(0.0)
	ref = ref_kin(GRAD_DEF)
	phi_c_euler = PHI_C / ref.J
	sigma_act = POWER * phi_c_euler / (1.0 + LMBDA * phi_c_euler)
	pk2 = ref.J * sigma_act * ref.C_inv

	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), ref.F @ pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), sigma_act * ref.I, rtol=1e-12, atol=1e-12)


def test_constitutive_stress_vanishes_without_power(
	deform: Callable[..., tuple[Any, Any]], tensor_mean: Callable
) -> None:
	r"""Before any ``update_time``, :math:`p_{cell} = 0`: :math:`\mathbf S = \mathbf 0`."""
	kin, mesh = deform(GRAD_DEF)
	params = Parameters(
		phi_c=dolfin.Constant(PHI_C),  # type: ignore
		power_configs=[ActivePowerConfig.constant(k_step=0, value=POWER)],
		simulation_steps=[MockStep(0.0, 1.0)],  # type: ignore
		lmbda=LMBDA,
	)
	law = Constitutive(kinematics=kin, parameters=params)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), np.zeros((3, 3)), rtol=0.0, atol=1e-14)


def test_constitutive_update_time(mock_kinematics: MagicMock) -> None:
	r"""A ramp 10 -> 30 gives power 10, 20, 30 at t_step = 0, 0.5, 1."""
	# We use a real ramp config: 10.0 at the start, 30.0 at the end
	configs = [ActivePowerConfig.ramp(k_step=0, ini=10.0, fin=30.0)]

	params = Parameters(
		phi_c=dolfin.Constant(1.0),  # type: ignore
		power_configs=configs,
		simulation_steps=[],
		lmbda=50.0,
	)

	law = Constitutive(mock_kinematics, params)

	law.update_time(0.0)
	assert law.current_power == 10.0

	law.update_time(0.5)
	assert law.current_power == 20.0

	law.update_time(1.0)
	assert law.current_power == 30.0


def test_constitutive_update_time_function(mock_kinematics: MagicMock) -> None:
	r"""A function config is evaluated at global time :math:`t_{ini} + t_{step}(t_{fin} - t_{ini})`."""
	steps = [
		MockStep(0.0, 2.0),  # Duration 2.0
		MockStep(2.0, 5.0),  # Duration 3.0
	]

	def sin_func(t: float) -> float:
		return math.sin(t)

	configs = [ActivePowerConfig.function(k_step=0, func=sin_func), ActivePowerConfig.function(k_step=1, func=sin_func)]

	params = Parameters(
		phi_c=dolfin.Constant(1.0),  # type: ignore
		power_configs=configs,
		simulation_steps=steps,  # type: ignore
		lmbda=50.0,
	)

	law = Constitutive(mock_kinematics, params)

	# --- Test Step 0 (t_ini=0.0, t_fin=2.0) ---
	law.set_k_step(0)

	law.update_time(0.0)  # t_glob = 0.0
	assert law.current_power == pytest.approx(math.sin(0.0), abs=1e-9)

	law.update_time(0.5)  # t_glob = 1.0 (mi-chemin)
	assert law.current_power == pytest.approx(math.sin(1.0), abs=1e-9)

	law.update_time(1.0)  # t_glob = 2.0
	assert law.current_power == pytest.approx(math.sin(2.0), abs=1e-9)

	# --- Test Step 1 (t_ini=2.0, t_fin=5.0) ---
	law.set_k_step(1)

	law.update_time(0.0)  # t_glob = 2.0
	assert law.current_power == pytest.approx(math.sin(2.0), abs=1e-9)

	law.update_time(0.5)  # t_glob = 3.5 (mi-chemin entre 2 et 5)
	assert law.current_power == pytest.approx(math.sin(3.5), abs=1e-9)


def test_active_stress_tensors_assembly_exact(deform: Callable[..., tuple[Any, Any]]) -> None:
	r"""Assembled S, P, sigma match the closed form for F = diag(1.1, 1, 1), phi_c0 = 0.22, p = 50, lambda = 10.

	Expected: :math:`\sigma_{act} = p\phi_c/(1 + \lambda\phi_c) = 10/3` with :math:`\phi_c = 0.22/J = 0.2`,
	:math:`S_{xx} = J\sigma_{act}/1.21`, :math:`P_{xx} = 1.1 S_{xx}`, :math:`\sigma_{xx} = \sigma_{act}`.
	"""
	kinematics, mesh = deform(np.diag([1.1, 1.0, 1.0]))

	cfg = ActivePowerConfig.constant(k_step=0, value=50.0)

	params = Parameters(
		phi_c=dolfin.Constant(0.22),  # type: ignore
		power_configs=[cfg],
		simulation_steps=[MockStep(0.0, 1.0)],  # type: ignore
		lmbda=10.0,
	)

	law = Constitutive(kinematics=kinematics, parameters=params)
	law.update_time(0.0)  # Applies the 50.0 activation

	# Expected Analytical Values
	expected_sigma_act = 10.0 / 3.0
	expected_s_xx = 1.1 * expected_sigma_act * (1.0 / 1.21)
	expected_p_xx = 1.1 * expected_s_xx
	expected_cauchy_xx = expected_p_xx  # F_xx / J cancels out -> pure spherical tensor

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


# ==========================================
# Tests pour Parameters
# ==========================================
@pytest.fixture
def base_parameters_kwargs() -> dict[str, Any]:
	r"""Baseline Parameters kwargs (:math:`\phi_c = 0.2`, no configs, no steps)."""
	return {"phi_c": dolfin.Constant(0.2), "power_configs": [], "simulation_steps": []}


def test_parameters_lmbda_conversion_from_float(base_parameters_kwargs: dict[str, Any]) -> None:
	r"""A float ``lmbda`` becomes a dolfin.Constant of the same value."""
	params = Parameters(**base_parameters_kwargs, lmbda=20.0)

	assert isinstance(params.lmbda, dolfin.Constant)
	assert float(params.lmbda) == 20.0


def test_parameters_lmbda_conversion_from_constant(base_parameters_kwargs: dict[str, Any]) -> None:
	r"""A dolfin.Constant ``lmbda`` is kept."""
	const = dolfin.Constant(30.0)
	params = Parameters(**base_parameters_kwargs, lmbda=const)

	assert isinstance(params.lmbda, dolfin.Constant)
	assert float(params.lmbda) == 30.0


def test_parameters_lmbda_conversion_with_function(base_parameters_kwargs: dict[str, Any]) -> None:
	r"""A dolfin.Function ``lmbda`` is kept unchanged."""
	mock_function = MagicMock(spec=dolfin.Function)

	params = Parameters(**base_parameters_kwargs, lmbda=mock_function)

	assert params.lmbda is mock_function
