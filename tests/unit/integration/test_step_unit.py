r"""Unit tests for ``Step`` (with its ``write_period``), ``check_write_period`` and ``add_step`` / ``add_steps``."""

from types import SimpleNamespace
from typing import Any

import pytest

from fenicsoft.integration.step import Step, TimeInterval, add_step, add_steps, check_write_period
from fenicsoft.materials.cell.active.activation import ActivatedStep, ActivePowerConfig


class _FakeProblem:
	r"""Stand-in for ``dolfin_mech``'s ``Problem.add_step``: chained :math:`[t_{ini}, t_{fin}]`, returns the index."""

	def __init__(self) -> None:
		"""Start without steps."""
		self.steps: list[Any] = []

	def add_step(self, Deltat: float, **kwargs: Any) -> int:  # noqa: N803 (dolfin_mech keyword)
		"""Append a step after the last one and return its index."""
		t_ini = self.steps[-1].t_fin if self.steps else 0.0
		self.steps.append(SimpleNamespace(t_ini=t_ini, t_fin=t_ini + Deltat, **kwargs))
		return len(self.steps) - 1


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


def test_add_step_forwards_dt_and_sets_min_simu_seconds() -> None:
	r"""add_step: Deltat, dt_ini, dt_min, dt_max forwarded; min_simu_seconds copied on the created step."""
	problem = _FakeProblem()
	k_step = add_step(problem, Step(duration=10.0, min_dt=1.0, init_dt=2.0, max_dt=5.0, min_simu_seconds=3.0))
	created = problem.steps[k_step]
	assert k_step == 0
	assert (created.t_ini, created.t_fin) == (0.0, 10.0)
	assert (created.dt_ini, created.dt_min, created.dt_max) == (2.0, 1.0, 5.0)
	assert created.min_simu_seconds == 3.0


def test_add_step_without_optional_fields_sets_none() -> None:
	r"""max_dt and min_simu_seconds not given: None on the created step (dolfin_mech default, plateau exit off)."""
	problem = _FakeProblem()
	add_step(problem, Step(duration=1.0, min_dt=0.1, init_dt=0.5))
	assert problem.steps[0].dt_max is None
	assert problem.steps[0].min_simu_seconds is None
	assert problem.steps[0].write_period == 1


def test_add_steps_chains_in_order() -> None:
	r"""add_steps: indices 0..n-1, step k starts at the end of step k-1, each keeps its own min_simu_seconds."""
	problem = _FakeProblem()
	indices = add_steps(
		problem,
		[
			Step(duration=1.0, min_dt=0.1, init_dt=0.5),
			Step(duration=4.0, min_dt=0.1, init_dt=1.0, min_simu_seconds=2.0),
		],
	)
	assert indices == [0, 1]
	assert (problem.steps[1].t_ini, problem.steps[1].t_fin) == (1.0, 5.0)
	assert [step.min_simu_seconds for step in problem.steps] == [None, 2.0]


def test_step_write_period_defaults_to_one() -> None:
	r"""write_period defaults to 1 (every substep written)."""
	assert Step(duration=1.0, min_dt=0.1, init_dt=0.5).write_period == 1


@pytest.mark.parametrize("write_period", [3, TimeInterval(60.0)])
def test_step_write_period_explicit_value_is_stored(write_period: Any) -> None:
	r"""An int :math:`\ge 1` or a TimeInterval is stored as-is."""
	assert Step(duration=1.0, min_dt=0.1, init_dt=0.5, write_period=write_period).write_period == write_period


@pytest.mark.parametrize("write_period", [0, -2])
def test_step_write_period_rejects_non_positive_int(write_period: int) -> None:
	r"""An int write_period :math:`< 1` raises ValueError."""
	with pytest.raises(ValueError, match="positive integer"):
		Step(duration=1.0, min_dt=0.1, init_dt=0.5, write_period=write_period)


@pytest.mark.parametrize("write_period", [2.0, "every 100 s", None, True])
def test_step_write_period_rejects_wrong_type(write_period: Any) -> None:
	r"""A write_period neither int (bool excluded) nor TimeInterval raises TypeError."""
	with pytest.raises(TypeError, match="int or a TimeInterval"):
		Step(duration=1.0, min_dt=0.1, init_dt=0.5, write_period=write_period)


def test_check_write_period_accepts_valid_periods() -> None:
	r"""check_write_period accepts an int :math:`\ge 1` and a TimeInterval (returns None)."""
	assert check_write_period(1) is None
	assert check_write_period(TimeInterval(0.5)) is None


def test_time_interval_rejects_non_positive_seconds() -> None:
	r"""TimeInterval with seconds :math:`\le 0` raises ValueError."""
	with pytest.raises(ValueError):
		TimeInterval(seconds=0.0)


def test_add_steps_copies_each_write_period_on_its_own_step() -> None:
	r"""add_steps: each ``dolfin_mech`` step gets the write_period of its own Step, whatever the order."""
	ramp = Step(duration=1.0, min_dt=0.1, init_dt=0.5, write_period=1)
	hold = Step(duration=4.0, min_dt=0.1, init_dt=1.0, write_period=TimeInterval(2.0))
	for steps in ([ramp, hold], [hold, ramp]):
		problem = _FakeProblem()
		add_steps(problem, steps)
		assert [created.write_period for created in problem.steps] == [step.write_period for step in steps]


def test_activated_step_inherits_write_period() -> None:
	r"""ActivatedStep (subclass) carries write_period next to its activation."""
	step = ActivatedStep(
		duration=1.0,
		min_dt=0.1,
		init_dt=0.5,
		write_period=TimeInterval(3.0),
		activation=ActivePowerConfig.constant(1.0),
	)
	assert step.write_period == TimeInterval(3.0)
	with pytest.raises(ValueError, match="positive integer"):
		ActivatedStep(duration=1.0, min_dt=0.1, init_dt=0.5, write_period=0)
