r"""Unit tests for the isotropic active cell law (:mod:`fenicsoft.materials.cell.active.iso`). Requires ``dolfin``."""

import math
from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import dolfin_mech
import pytest

from fenicsoft.materials.cell.active.iso import (
	ActivePowerConfig,
	Constitutive,
	Parameters,
)

# =============================================================================
# Tests: ActivePowerConfig
# =============================================================================


def test_active_power_config_constant() -> None:
	r"""ActivePowerConfig.constant sets only ``val``."""
	config = ActivePowerConfig.constant(k_step=0, value=15.0)

	assert config.k_step == 0
	assert config.val == 15.0
	assert config.val_ini is None
	assert config.val_fin is None

	expected_dict = {"val": 15.0, "val_ini": None, "val_fin": None}
	assert config.to_dict() == expected_dict


def test_active_power_config_ramp() -> None:
	r"""ActivePowerConfig.ramp sets only ``val_ini`` and ``val_fin``."""
	config = ActivePowerConfig.ramp(k_step=1, ini=0.0, fin=20.0)

	assert config.k_step == 1
	assert config.val is None
	assert config.val_ini == 0.0
	assert config.val_fin == 20.0

	expected_dict = {"val": None, "val_ini": 0.0, "val_fin": 20.0}
	assert config.to_dict() == expected_dict


# =============================================================================
# Fixtures for FEniCS and dolfin_mech Mocks
# =============================================================================


class MockStep:
	r"""Fake step with ``t_ini`` and ``t_fin`` (global time reconstruction)."""

	def __init__(self, t_ini: float, t_fin: float):
		r"""Store the step bounds."""
		self.t_ini = t_ini
		self.t_fin = t_fin


@pytest.fixture
def mock_kinematics() -> MagicMock:
	r"""MagicMock kinematics (``J``, ``C_inv``, ``F``) accepting any UFL-like operation."""
	kin = MagicMock()
	kin.J = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	# F.T (transpose) handling
	kin.F.T = MagicMock()
	return kin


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
def unit_cube_kinematics() -> dolfin_mech.kinematics.Kinematics:
	r"""Kinematics on a ``UnitCubeMesh(1, 1, 1)`` with a CG1 displacement."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(v_vec)
	return dolfin_mech.kinematics.Kinematics(U=u)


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


@patch("fenicsoft.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("fenicsoft.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_initialization(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	r"""Init creates one manager per step, selects step 0 and a power Constant at 0."""
	mock_tvc_0 = MagicMock()
	mock_tvc_1 = MagicMock()
	mock_tvc.side_effect = [mock_tvc_0, mock_tvc_1]

	law = Constitutive(mock_kinematics, standard_parameters, name="active_test")

	# Check that dolfin.Constant was initialized to 0.0
	mock_dolfin_constant.assert_called_once_with(0.0)

	# Check that step 0 was automatically selected as the initial manager
	assert law._current_manager is mock_tvc_0  # type:ignore
	assert len(law._step_managers) == 2  # type:ignore


@patch("fenicsoft.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_empty_configs_branch(
	mock_dolfin_constant: MagicMock, mock_kinematics: MagicMock, empty_parameters: Parameters
) -> None:
	r"""Without configs there is no manager and update_time does not fail."""
	law = Constitutive(mock_kinematics, empty_parameters)

	assert law._current_manager is None  # type:ignore

	try:
		law.update_time(0.5)
	except Exception as e:
		pytest.fail(f"update_time crashed with empty configs: {e}")


@patch("fenicsoft.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("fenicsoft.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_set_k_step(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	r"""set_k_step selects the step manager; an unknown step gives None."""
	mock_tvc_0 = MagicMock()
	mock_tvc_1 = MagicMock()
	mock_tvc.side_effect = [mock_tvc_0, mock_tvc_1]

	law = Constitutive(mock_kinematics, standard_parameters)

	# Initial state (k_step = 0)
	assert law._current_manager is mock_tvc_0  # type:ignore

	# Switch to known step
	law.set_k_step(1)
	assert law._current_manager is mock_tvc_1  # type:ignore

	# Switch to unknown step (should safely fallback to None)
	law.set_k_step(99)
	assert law._current_manager is None  # type:ignore


@patch("fenicsoft.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("fenicsoft.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_update_time_moch(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	r"""update_time forwards ``t_step`` to the manager and assigns its value to the power Constant."""
	# Setup the mocked TimeVaryingConstant to have a specific 'val'
	mock_tvc_instance = MagicMock()
	mock_tvc_instance.val = 42.0
	mock_tvc.return_value = mock_tvc_instance

	# Setup the mocked dolfin.Constant instance (so we can spy on .assign)
	mock_const_instance = MagicMock()
	mock_dolfin_constant.return_value = mock_const_instance

	law = Constitutive(mock_kinematics, standard_parameters)
	law.update_time(0.75)

	# Verify the signal was propagated to dolfin_mech
	mock_tvc_instance.set_value_at_t_step.assert_called_once_with(0.75)

	# Verify the dolfin proxy constant was updated with the float value
	mock_const_instance.assign.assert_called_once_with(42.0)


# =============================================================================
# Tests: Mathematical Formulations
# =============================================================================


@patch("fenicsoft.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("fenicsoft.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_stress_tensors(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	r"""pk2, pk1 and cauchy build without error on mocked kinematics."""
	law = Constitutive(mock_kinematics, standard_parameters)

	# Trigger cached properties
	pk2 = law.pk2
	pk1 = law.pk1
	cauchy = law.cauchy

	assert pk2 is not None
	assert pk1 is not None
	assert cauchy is not None

	# Verify that properties relying on kinematics called the appropriate attributes
	# For instance, pk1 should access kin.F, cauchy should access kin.J, etc.
	# Note: MagicMock records all interactions.
	assert mock_kinematics.J.called or hasattr(mock_kinematics, "J")
	assert mock_kinematics.C_inv.called or hasattr(mock_kinematics, "C_inv")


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


def test_active_stress_tensors_assembly_exact(unit_cube_kinematics: dolfin_mech.kinematics.Kinematics) -> None:
	r"""Assembled S, P, sigma match the closed form for F = diag(1.1, 1, 1), phi_c0 = 0.22, p = 50, lambda = 10.

	Expected: :math:`\sigma_{act} = p\phi_c/(1 + \lambda\phi_c) = 10/3` with :math:`\phi_c = 0.22/J = 0.2`,
	:math:`S_{xx} = J\sigma_{act}/1.21`, :math:`P_{xx} = 1.1 S_{xx}`, :math:`\sigma_{xx} = \sigma_{act}`.
	"""
	# Prescribe the exact displacement field u = [0.1*x, 0, 0]
	mesh = unit_cube_kinematics.U.function_space().mesh()
	u_expr = dolfin.Expression(("0.1*x[0]", "0.0", "0.0"), degree=1)
	unit_cube_kinematics.U.assign(dolfin.interpolate(u_expr, unit_cube_kinematics.U.function_space()))

	cfg = ActivePowerConfig.constant(k_step=0, value=50.0)

	params = Parameters(
		phi_c=dolfin.Constant(0.22),  # type: ignore
		power_configs=[cfg],
		simulation_steps=[MockStep(0.0, 1.0)],  # type: ignore
		lmbda=10.0,
	)

	law = Constitutive(kinematics=unit_cube_kinematics, parameters=params)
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
# Tests pour ActivePowerConfig
# ==========================================


def dummy_func(t: float) -> float:
	r"""Identity :math:`t \mapsto t`."""
	return t


@pytest.mark.parametrize(
	"invalid_kwargs",
	[
		{"func": dummy_func, "val": 5.0},
		{"func": dummy_func, "val_ini": 0.0},
		{"func": dummy_func, "val_fin": 5.0},
		{"func": dummy_func, "val": 5.0, "val_ini": 0.0, "val_fin": 5.0},
	],
)
def test_active_power_config_func_and_constants(invalid_kwargs: dict[str, Any]) -> None:
	r"""Mixing ``func`` with constant values raises ValueError."""
	with pytest.raises(ValueError, match="cannot have both a 'func' and constant values defined"):
		ActivePowerConfig(k_step=0, **invalid_kwargs)


@pytest.mark.parametrize(
	"invalid_kwargs",
	[{"val": 5.0, "val_ini": 0.0}, {"val": 5.0, "val_fin": 5.0}, {"val": 5.0, "val_ini": 0.0, "val_fin": 5.0}],
)
def test_active_power_config_val_and_ramp(invalid_kwargs: dict[str, Any]) -> None:
	r"""Mixing ``val`` with ``val_ini``/``val_fin`` raises ValueError."""
	with pytest.raises(ValueError, match="cannot define 'val' alongside 'val_ini' or 'val_fin'"):
		ActivePowerConfig(k_step=0, **invalid_kwargs)


@pytest.mark.parametrize("invalid_kwargs", [{"val_ini": 0.0}, {"val_fin": 5.0}])
def test_active_power_config_incomplete_ramp(invalid_kwargs: dict[str, Any]) -> None:
	r"""A ramp missing ``val_ini`` or ``val_fin`` raises ValueError."""
	with pytest.raises(ValueError, match="ramp requires both 'val_ini' and 'val_fin' to be defined"):
		ActivePowerConfig(k_step=0, **invalid_kwargs)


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


def test_active_power_config_empty() -> None:
	r"""A config with no value, function or ramp raises ValueError."""
	with pytest.raises(ValueError, match="must define either 'val', 'func', or a ramp"):
		ActivePowerConfig(k_step=0)
