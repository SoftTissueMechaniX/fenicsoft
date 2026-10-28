r"""Unit tests for :mod:`fenicsoft.materials.cell.active.activation` (constant, ramp and :math:`g(t)` schedules)."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from fenicsoft.integration import Step
from fenicsoft.materials.cell.active.activation import (
	ActivatedStep,
	ActivationSchedule,
	ActivePowerConfig,
	configs_from_steps,
)

# =============================================================================
# ActivePowerConfig
# =============================================================================


def test_config_constant() -> None:
	"""``constant`` sets only ``val``."""
	config = ActivePowerConfig.constant(k_step=0, value=15.0)

	assert config.k_step == 0
	assert config.to_dict() == {"val": 15.0, "val_ini": None, "val_fin": None}
	assert config.func is None


def test_config_ramp() -> None:
	"""``ramp`` sets only ``val_ini`` and ``val_fin``."""
	config = ActivePowerConfig.ramp(k_step=1, ini=0.0, fin=20.0)

	assert config.k_step == 1
	assert config.to_dict() == {"val": None, "val_ini": 0.0, "val_fin": 20.0}
	assert config.func is None


def test_config_function() -> None:
	"""``function`` sets only ``func``."""
	config = ActivePowerConfig.function(k_step=2, func=abs)

	assert config.func is abs
	assert config.to_dict() == {"val": None, "val_ini": None, "val_fin": None}


@pytest.mark.parametrize(
	("kwargs", "message"),
	[
		({"func": abs, "val": 5.0}, "cannot have both a 'func' and constant values defined"),
		({"func": abs, "val_ini": 0.0}, "cannot have both a 'func' and constant values defined"),
		({"func": abs, "val_fin": 5.0}, "cannot have both a 'func' and constant values defined"),
		({"func": abs, "val": 5.0, "val_ini": 0.0, "val_fin": 5.0}, "cannot have both a 'func' and constant values"),
		({"val": 5.0, "val_ini": 0.0}, "cannot define 'val' alongside 'val_ini' or 'val_fin'"),
		({"val": 5.0, "val_fin": 5.0}, "cannot define 'val' alongside 'val_ini' or 'val_fin'"),
		({"val": 5.0, "val_ini": 0.0, "val_fin": 5.0}, "cannot define 'val' alongside 'val_ini' or 'val_fin'"),
		({"val_ini": 0.0}, "ramp requires both 'val_ini' and 'val_fin' to be defined"),
		({"val_fin": 5.0}, "ramp requires both 'val_ini' and 'val_fin' to be defined"),
		({}, "must define either 'val', 'func', or a ramp"),
	],
)
def test_config_rejects_ambiguous_definitions(kwargs: dict[str, Any], message: str) -> None:
	"""Exactly one of ``val``, (``val_ini``, ``val_fin``) or ``func``, else ValueError."""
	with pytest.raises(ValueError, match=message):
		ActivePowerConfig(k_step=0, **kwargs)


# =============================================================================
# ActivationSchedule
# =============================================================================


def test_schedule_ramp_constant_function() -> None:
	"""Ramp: alpha_ini + t_step (alpha_fin - alpha_ini); func: g(t_ini + t_step (t_fin - t_ini))."""
	steps = [MagicMock(t_ini=0.0, t_fin=2.0), MagicMock(t_ini=2.0, t_fin=4.0), MagicMock(t_ini=4.0, t_fin=6.0)]
	schedule = ActivationSchedule(
		[
			ActivePowerConfig.ramp(k_step=0, ini=0.2, fin=1.0),
			ActivePowerConfig.constant(k_step=1, value=0.7),
			ActivePowerConfig.function(k_step=2, func=lambda t: t / 10.0),
		],
		steps,
	)
	assert schedule.value == 0.0
	schedule.update_time(0.5)
	assert schedule.value == pytest.approx(0.6, rel=1e-12, abs=0.0)
	schedule.set_k_step(1)
	schedule.update_time(0.3)
	assert schedule.value == pytest.approx(0.7, rel=1e-12, abs=0.0)
	schedule.set_k_step(2)
	schedule.update_time(0.5)
	assert schedule.value == pytest.approx(0.5, rel=1e-12, abs=0.0)


def test_schedule_starts_on_first_non_function_step() -> None:
	"""Before any ``set_k_step``, the first constant/ramp step is active (function steps skipped)."""
	steps = [MagicMock(t_ini=0.0, t_fin=1.0), MagicMock(t_ini=1.0, t_fin=2.0)]
	schedule = ActivationSchedule(
		[ActivePowerConfig.function(k_step=0, func=lambda t: 9.0), ActivePowerConfig.constant(k_step=1, value=0.7)],
		steps,
	)
	schedule.update_time(0.5)
	assert schedule.value == pytest.approx(0.7, rel=1e-12, abs=0.0)
	assert schedule.time == pytest.approx(1.5, rel=1e-12, abs=0.0)


def test_schedule_without_any_config() -> None:
	"""No config: alpha stays 0, the time still follows step 0."""
	schedule = ActivationSchedule([], [MagicMock(t_ini=0.0, t_fin=4.0)])
	schedule.update_time(0.25)
	assert schedule.value == 0.0
	assert schedule.time == pytest.approx(1.0, rel=1e-12, abs=0.0)


def test_schedule_without_config_keeps_value() -> None:
	"""A step without config (here beyond the last step) leaves alpha and the time unchanged."""
	schedule = ActivationSchedule([ActivePowerConfig.constant(k_step=0, value=1.0)], [MagicMock(t_ini=0.0, t_fin=1.0)])
	schedule.update_time(0.1)
	schedule.set_k_step(3)
	schedule.update_time(0.9)
	assert schedule.value == 1.0
	assert schedule.time == pytest.approx(0.1, rel=1e-12, abs=0.0)


def test_schedule_tracks_global_time() -> None:
	"""Global time = t_ini + t_step (t_fin - t_ini) of the current step."""
	steps = [MagicMock(t_ini=0.0, t_fin=2.0), MagicMock(t_ini=2.0, t_fin=6.0)]
	schedule = ActivationSchedule([ActivePowerConfig.constant(k_step=0, value=1.0)], steps)
	schedule.update_time(0.5)
	assert schedule.time == pytest.approx(1.0, rel=1e-12, abs=0.0)
	schedule.set_k_step(1)
	schedule.update_time(0.25)
	assert schedule.time == pytest.approx(3.0, rel=1e-12, abs=0.0)


def test_function_on_missing_step_raises_index_error() -> None:
	"""A ``func`` config whose step does not exist fails at ``update_time``."""
	steps = [MagicMock(t_ini=0.0, t_fin=1.0)]
	schedule = ActivationSchedule([ActivePowerConfig.function(k_step=3, func=lambda t: t)], steps)
	schedule.set_k_step(3)
	with pytest.raises(IndexError):
		schedule.update_time(0.5)


def test_schedule_rejects_config_without_k_step() -> None:
	"""A config without ``k_step`` (meant for an ``ActivatedStep``) is refused."""
	with pytest.raises(ValueError, match="without k_step"):
		ActivationSchedule([ActivePowerConfig.constant(value=1.0)], [MagicMock(t_ini=0.0, t_fin=1.0)])


# =============================================================================
# ActivatedStep, configs_from_steps
# =============================================================================


def test_config_k_step_defaults_to_none() -> None:
	"""Factories without ``k_step``: ``None`` (to be set from the step position)."""
	assert ActivePowerConfig.ramp(ini=0.0, fin=1.0).k_step is None


def test_activated_step_keeps_step_fields_and_checks() -> None:
	"""``ActivatedStep`` is a ``Step``: same fields, same ``min_simu_seconds`` check."""
	step = ActivatedStep(duration=10.0, min_dt=0.25, init_dt=1.0, activation=ActivePowerConfig.constant(value=1.0))
	assert isinstance(step, Step)
	assert step.duration == 10.0
	with pytest.raises(ValueError, match="min_simu_seconds"):
		ActivatedStep(duration=1.0, min_dt=1.0, init_dt=1.0, min_simu_seconds=0.0)


def test_activated_step_rejects_k_step() -> None:
	"""``k_step`` inside an ``ActivatedStep`` is refused (it is the step position)."""
	with pytest.raises(ValueError, match="must not set k_step"):
		ActivatedStep(duration=1.0, min_dt=1.0, init_dt=1.0, activation=ActivePowerConfig.constant(value=1.0, k_step=0))


def test_configs_from_steps_sets_k_step_from_position() -> None:
	"""k_step = position; steps without activation (plain ``Step`` or ``activation=None``) give no config."""
	steps = [
		ActivatedStep(duration=1.0, min_dt=1.0, init_dt=1.0, activation=ActivePowerConfig.ramp(ini=0.0, fin=1.0)),
		Step(duration=1.0, min_dt=1.0, init_dt=1.0),
		ActivatedStep(duration=1.0, min_dt=1.0, init_dt=1.0),
		ActivatedStep(duration=1.0, min_dt=1.0, init_dt=1.0, activation=ActivePowerConfig.constant(value=0.5)),
	]
	configs = configs_from_steps(steps)
	assert [config.k_step for config in configs] == [0, 3]
	assert configs[0].to_dict() == {"val": None, "val_ini": 0.0, "val_fin": 1.0}
	assert configs[1].val == 0.5


def test_configs_from_steps_feed_the_schedule() -> None:
	"""Ramp on step 0 then constant on step 1, built from the steps only."""
	steps = [
		ActivatedStep(duration=2.0, min_dt=1.0, init_dt=1.0, activation=ActivePowerConfig.ramp(ini=0.0, fin=1.0)),
		ActivatedStep(duration=2.0, min_dt=1.0, init_dt=1.0, activation=ActivePowerConfig.constant(value=0.7)),
	]
	schedule = ActivationSchedule(
		configs_from_steps(steps), [MagicMock(t_ini=0.0, t_fin=2.0), MagicMock(t_ini=2.0, t_fin=4.0)]
	)
	schedule.update_time(0.5)
	assert schedule.value == pytest.approx(0.5, rel=1e-12, abs=0.0)
	schedule.set_k_step(1)
	schedule.update_time(0.5)
	assert schedule.value == pytest.approx(0.7, rel=1e-12, abs=0.0)
