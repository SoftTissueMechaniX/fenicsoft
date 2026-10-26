r"""Unit tests for the ``Step`` configuration dataclass."""

import pytest

from fenicsoft.integration.step import Step


def test_step_max_dt_defaults_to_none() -> None:
	r"""max_dt defaults to None (dolfin_mech then uses ``dt_max = dt_ini``)."""
	step = Step(duration=600.0, min_dt=5.0, init_dt=30.0)
	assert step.max_dt is None
	assert step.duration == 600.0
	assert step.min_dt == 5.0
	assert step.init_dt == 30.0


def test_step_max_dt_explicit_value_is_stored() -> None:
	r"""An explicit max_dt is stored as-is."""
	step = Step(duration=42000.0, min_dt=5.0, init_dt=30.0, max_dt=500.0)
	assert step.max_dt == 500.0


def test_step_is_frozen() -> None:
	r"""Step is frozen: reassigning a field raises AttributeError."""
	step = Step(duration=1.0, min_dt=1.0, init_dt=1.0)
	with pytest.raises(AttributeError):
		step.max_dt = 2.0  # type: ignore[misc]


def test_step_min_simu_seconds_defaults_to_none() -> None:
	r"""min_simu_seconds defaults to None (plateau early-exit disabled)."""
	step = Step(duration=600.0, min_dt=5.0, init_dt=30.0)
	assert step.min_simu_seconds is None


def test_step_min_simu_seconds_explicit_value_is_stored() -> None:
	r"""A positive min_simu_seconds is stored as-is."""
	step = Step(duration=600.0, min_dt=5.0, init_dt=30.0, min_simu_seconds=120.0)
	assert step.min_simu_seconds == 120.0


def test_step_min_simu_seconds_rejects_zero() -> None:
	r"""min_simu_seconds = 0 raises ValueError."""
	with pytest.raises(ValueError):
		Step(duration=600.0, min_dt=5.0, init_dt=30.0, min_simu_seconds=0.0)


def test_step_min_simu_seconds_rejects_negative() -> None:
	r"""A negative min_simu_seconds raises ValueError."""
	with pytest.raises(ValueError):
		Step(duration=600.0, min_dt=5.0, init_dt=30.0, min_simu_seconds=-10.0)
