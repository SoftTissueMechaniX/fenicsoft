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
