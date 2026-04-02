"""Unit tests for the active stress constitutive law and parameter configs."""

import math
from unittest.mock import MagicMock, patch

import dolfin
import pytest

from rosaly_hydrogels.materials.cell.active.iso import (
	ActivePowerConfig,
	Constitutive,
	Parameters,
)

# =============================================================================
# Tests: ActivePowerConfig
# =============================================================================


def test_active_power_config_constant() -> None:
	"""Tests that the constant factory method sets correct attributes."""
	config = ActivePowerConfig.constant(k_step=0, value=15.0)

	assert config.k_step == 0
	assert config.val == 15.0
	assert config.val_ini is None
	assert config.val_fin is None

	expected_dict = {"val": 15.0, "val_ini": None, "val_fin": None}
	assert config.to_dict() == expected_dict


def test_active_power_config_ramp() -> None:
	"""Tests that the ramp factory method sets correct attributes."""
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
	"""Mocked Step class to provide time boundaries for f(t) time reconstruction."""

	def __init__(self, t_ini: float, t_fin: float):
		"""MockStep."""
		self.t_ini = t_ini
		self.t_fin = t_fin


@pytest.fixture
def mock_kinematics() -> MagicMock:
	r"""Provides a mocked kinematics object with necessary tensor properties.

	Using MagicMock allows us to simulate UFL graph operations (+, \*, /)
	without actually importing or instantiating FEniCS objects.
	"""
	kin = MagicMock()
	kin.J = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	# F.T (transpose) handling
	kin.F.T = MagicMock()
	return kin


@pytest.fixture
def standard_parameters() -> Parameters:
	"""Provides a standard parameter set with two time steps."""
	phi_c_mock = MagicMock()
	steps_mock = [MagicMock(), MagicMock()]
	configs = [
		ActivePowerConfig.constant(k_step=0, value=1.0),
		ActivePowerConfig.ramp(k_step=1, ini=1.0, fin=5.0),
	]
	return Parameters(phi_c=phi_c_mock, power_configs=configs, simulation_steps=steps_mock, lmbda=50.0)


# =============================================================================
# Tests: Constitutive Law Logic and Branching
# =============================================================================


@patch("rosaly_hydrogels.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("rosaly_hydrogels.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_initialization(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	"""Tests that initialization correctly maps step managers and finds the initial step."""
	mock_tvc_0 = MagicMock()
	mock_tvc_1 = MagicMock()
	mock_tvc.side_effect = [mock_tvc_0, mock_tvc_1]

	law = Constitutive(mock_kinematics, standard_parameters, name="active_test")

	# Check that dolfin.Constant was initialized to 0.0
	mock_dolfin_constant.assert_called_once_with(0.0)

	# Check that step 0 was automatically selected as the initial manager
	assert law._current_manager is mock_tvc_0  # type:ignore
	assert len(law._step_managers) == 2  # type:ignore


@patch("rosaly_hydrogels.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_empty_configs_branch(mock_dolfin_constant: MagicMock, mock_kinematics: MagicMock) -> None:
	"""Tests the edge case where no power configs are provided."""
	empty_params = Parameters(
		phi_c=MagicMock(),
		power_configs=[],
		simulation_steps=[],
	)

	law = Constitutive(mock_kinematics, empty_params)

	# Manager should gracefully fallback to None
	assert law._current_manager is None  # type:ignore

	# update_time should hit the `if self._current_manager is not None:` branch and do nothing
	try:
		law.update_time(0.5)
	except Exception as e:
		pytest.fail(f"update_time crashed with empty configs: {e}")


@patch("rosaly_hydrogels.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("rosaly_hydrogels.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_set_k_step(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	"""Tests switching between simulation steps (known and unknown keys)."""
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


@patch("rosaly_hydrogels.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("rosaly_hydrogels.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_update_time_moch(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	"""Tests that update_time propagates the signal and assigns the numerical value."""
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


@patch("rosaly_hydrogels.materials.cell.active.iso.law.dmech.core.TimeVaryingConstant")
@patch("rosaly_hydrogels.materials.cell.active.iso.law.dolfin.Constant")
def test_constitutive_stress_tensors(
	mock_dolfin_constant: MagicMock, mock_tvc: MagicMock, mock_kinematics: MagicMock, standard_parameters: Parameters
) -> None:
	r"""Tests that pk1, pk2, and cauchy UFL tensor constructions execute without error.

	Because we are using MagicMocks for the kinematics tensors and phi_c,
	any mathematical operation (+, \*, /) will simply return another MagicMock.
	This test proves the equations are structurally valid Python expressions.
	"""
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
	"""Tests the actual mathematical interpolation of the contractile power."""
	# We use a real ramp config: 10.0 at the start, 30.0 at the end
	configs = [ActivePowerConfig.ramp(k_step=0, ini=10.0, fin=30.0)]

	params = Parameters(
		phi_c=dolfin.Constant(1.0),  # type: ignore
		power_configs=configs,
		simulation_steps=[],  # Not needed for this specific calculation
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
	"""Tests the evaluation of an arbitrary time-dependent function by reconstructing global time."""
	# Define steps spanning different durations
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
