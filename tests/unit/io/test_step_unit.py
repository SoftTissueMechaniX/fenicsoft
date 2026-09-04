"""Unit tests for the ``Step`` configuration dataclass."""

import pytest

from fenicsoft.io.step import Step


def test_step_max_dt_defaults_to_none() -> None:
	"""Confirm max_dt defaults to None, preserving every existing caller's behavior.

	Every call site across the repo predating ``max_dt`` constructs ``Step`` with just
	``duration``/``min_dt``/``init_dt``: this must keep working unchanged, and the resulting
	``max_dt`` must be the sentinel (``None``) that tells
	``dolfin_mech.core.step.Step.__init__`` to fall back to its own ``dt_max = dt_ini`` default.
	"""
	step = Step(duration=600.0, min_dt=5.0, init_dt=30.0)
	assert step.max_dt is None
	assert step.duration == 600.0
	assert step.min_dt == 5.0
	assert step.init_dt == 30.0


def test_step_max_dt_explicit_value_is_stored() -> None:
	"""An explicit max_dt strictly above init_dt is stored as-is, for the accel ceiling."""
	step = Step(duration=42000.0, min_dt=5.0, init_dt=30.0, max_dt=500.0)
	assert step.max_dt == 500.0


def test_step_is_frozen() -> None:
	"""Step is immutable: every field, max_dt included, cannot be reassigned after construction."""
	step = Step(duration=1.0, min_dt=1.0, init_dt=1.0)
	with pytest.raises(AttributeError):
		step.max_dt = 2.0  # type: ignore[misc]


def test_step_min_simu_seconds_defaults_to_none() -> None:
	"""min_simu_seconds defaults to None, disabling the plateau early-exit for every existing caller.

	Every call site predating this field constructs ``Step`` with none of the newer keyword-only
	fields: this must keep working unchanged, and the resulting ``min_simu_seconds`` must be the
	sentinel (``None``) that ``DecimatedTimeIntegrator.integrate`` reads (via ``getattr``, see that
	module's own docstring) to skip the plateau check entirely.
	"""
	step = Step(duration=600.0, min_dt=5.0, init_dt=30.0)
	assert step.min_simu_seconds is None


def test_step_min_simu_seconds_explicit_value_is_stored() -> None:
	"""A strictly positive min_simu_seconds is stored as-is, opting this step into the plateau check."""
	step = Step(duration=600.0, min_dt=5.0, init_dt=30.0, min_simu_seconds=120.0)
	assert step.min_simu_seconds == 120.0


def test_step_min_simu_seconds_rejects_zero() -> None:
	"""min_simu_seconds=0 would let the plateau check fire on the very first substep and must raise."""
	with pytest.raises(ValueError):
		Step(duration=600.0, min_dt=5.0, init_dt=30.0, min_simu_seconds=0.0)


def test_step_min_simu_seconds_rejects_negative() -> None:
	"""A negative min_simu_seconds is meaningless (elapsed simulated time is never negative) and must raise."""
	with pytest.raises(ValueError):
		Step(duration=600.0, min_dt=5.0, init_dt=30.0, min_simu_seconds=-10.0)
