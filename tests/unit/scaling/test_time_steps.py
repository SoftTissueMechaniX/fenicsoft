r"""Unit tests for :mod:`fenicsoft.scaling.time_steps` (steps, write period included, in :math:`\hat t = t/t_0`)."""

import numpy as np
import pytest

from fenicsoft import integration
from fenicsoft.integration import TimeInterval
from fenicsoft.materials.cell.active.activation import ActivatedStep, ActivePowerConfig
from fenicsoft.scaling import CharacteristicScales, nondimensionalize_step

T0 = 4.0
SCALES = CharacteristicScales(length=1.0, stress=1.0, time=T0, density=1.0)


def test_every_time_field_of_a_step_is_divided_by_t0() -> None:
	"""duration, init_dt, min_dt, max_dt and min_simu_seconds: t / t0."""
	step = integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0, max_dt=20.0, min_simu_seconds=40.0)
	scaled = nondimensionalize_step(step, SCALES)
	for name in ("duration", "init_dt", "min_dt", "max_dt", "min_simu_seconds"):
		assert getattr(scaled, name) == pytest.approx(getattr(step, name) / T0, rel=1e-12), name


def test_optional_fields_left_at_none() -> None:
	"""max_dt and min_simu_seconds not given: still None."""
	scaled = nondimensionalize_step(integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0), SCALES)
	assert scaled.max_dt is None
	assert scaled.min_simu_seconds is None
	assert scaled.duration == pytest.approx(25.0, rel=1e-12)


def test_activated_step_keeps_its_activation() -> None:
	"""ActivatedStep: times divided by t0, type and activation (dimensionless) unchanged."""
	activation = ActivePowerConfig.ramp(ini=0.0, fin=1.0)
	step = ActivatedStep(duration=100.0, init_dt=8.0, min_dt=2.0, activation=activation)
	scaled = nondimensionalize_step(step, SCALES)
	assert isinstance(scaled, ActivatedStep)
	assert scaled.activation is activation
	assert scaled.duration == pytest.approx(25.0, rel=1e-12)


def test_write_period() -> None:
	"""TimeInterval write_period divided by t0, substep count unchanged, default 1 kept."""
	step = integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0, write_period=TimeInterval(40.0))
	assert nondimensionalize_step(step, SCALES).write_period.seconds == pytest.approx(10.0, rel=1e-12)
	step = integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0, write_period=3)
	assert nondimensionalize_step(step, SCALES).write_period == 3
	assert nondimensionalize_step(integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0), SCALES).write_period == 1


def test_activated_step_write_period_scaled() -> None:
	"""ActivatedStep: TimeInterval write_period divided by t0, activation kept."""
	activation = ActivePowerConfig.ramp(ini=0.0, fin=1.0)
	step = ActivatedStep(duration=100.0, init_dt=8.0, min_dt=2.0, write_period=TimeInterval(8.0), activation=activation)
	scaled = nondimensionalize_step(step, SCALES)
	assert scaled.write_period.seconds == pytest.approx(2.0, rel=1e-12)
	assert scaled.activation is activation


def test_numpy_t0_gives_python_floats() -> None:
	"""t0 as numpy.float64: Python floats out (TimeVaryingConstant.set_value ignores NumPy scalars)."""
	scales = CharacteristicScales(length=1.0, stress=1.0, time=np.float64(T0), density=1.0)
	scaled = nondimensionalize_step(integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0, max_dt=20.0), scales)
	for name in ("duration", "init_dt", "min_dt", "max_dt"):
		value = getattr(scaled, name)
		assert isinstance(value, float) and not isinstance(value, np.generic), name  # np.float64 subclasses float
	step = integration.Step(duration=100.0, init_dt=8.0, min_dt=2.0, write_period=TimeInterval(8.0))
	seconds = nondimensionalize_step(step, scales).write_period.seconds
	assert isinstance(seconds, float) and not isinstance(seconds, np.generic)
