r"""Tests of the demo helpers: measurement times, steps, scales, reference curves and objective :math:`J` (no solve)."""

import math
from pathlib import Path
from typing import Dict

import numpy
import pytest
from main import identified_parameters
from reference import MEASUREMENTS_FILE, make_cost, read_curves, reference_curves, terzaghi_case, write_curves
from terzaghi_inputs import MEASURED, FloatArray, UserInputs


def test_times_and_steps() -> None:
	r""":math:`t_j = t_n (j/n)^2`; the steps tile :math:`[0, t_n]`, one per interval, constant increments."""
	inputs = UserInputs()
	times = inputs.times
	assert times[0] == 0.0
	assert times[-1] == pytest.approx(inputs.end_time, rel=1e-14)
	assert times.size == inputs.n_times + 1
	steps = inputs.segments(times)
	assert len(steps) == inputs.n_times
	numpy.testing.assert_allclose(numpy.cumsum([s.duration for s in steps]), times[1:], rtol=1e-12, atol=0.0)
	for step in steps:
		assert step.init_dt == step.max_dt == pytest.approx(step.duration / inputs.increments_per_segment, rel=1e-14)
		assert isinstance(step.duration, float)


def test_model_scales_follow_the_parameters() -> None:
	r"""Scales of the evaluated :math:`(E, k)`: :math:`\mu_0 = M`, :math:`t_0 = L^2/(kM)`, hence :math:`\hat k = 1`."""
	inputs = UserInputs()
	for young, conductivity in ((5.0e3, 1.8e-13), (2.0e4, 1.0e-15)):
		model = inputs.model(young, conductivity, inputs.times)
		modulus = terzaghi_case(inputs, young, conductivity).oedometric_modulus
		scales = model.scales
		assert scales.length == inputs.length
		assert scales.stress == pytest.approx(modulus, rel=1e-14)
		assert scales.time == pytest.approx(inputs.length**2 / (conductivity * modulus), rel=1e-12)
		assert scales.nondimensionalize_permeability_over_viscosity(conductivity) == pytest.approx(1.0, rel=1e-12)
		assert model.young == young and model.hydraulic_conductivity == conductivity


def test_identified_parameters() -> None:
	r""":math:`E` linear, :math:`k` log by default; ``log_scale=False`` gives the linear map of ``--linear-scale``."""
	young, conductivity = identified_parameters(UserInputs())
	assert not young.log_scale
	assert conductivity.log_scale
	assert conductivity.to_unit(1.0e-13) == pytest.approx(0.5, rel=1e-12)  # [1e-15, 1e-11]: 1e-13 in the middle
	assert not identified_parameters(UserInputs(), log_scale=False)[1].log_scale


def test_reference_curves_limits() -> None:
	r"""Terzaghi: :math:`u(0) = 0`, :math:`p_b(0) = p_0`, :math:`u \to u_\infty = p_0 L/M`, monotone curves."""
	inputs = UserInputs()
	curves = reference_curves(inputs, inputs.young_target, inputs.conductivity_target)
	case = terzaghi_case(inputs, inputs.young_target, inputs.conductivity_target)
	assert curves["settlement"][0] == 0.0
	assert curves["pressure_bottom"][0] == pytest.approx(inputs.load_magnitude, rel=1e-12)
	assert numpy.all(numpy.diff(curves["settlement"]) > 0.0)
	assert numpy.all(numpy.diff(curves["pressure_bottom"]) <= 0.0)
	late = reference_curves(UserInputs(end_time=1.0e3), inputs.young_target, inputs.conductivity_target)
	assert late["settlement"][-1] == pytest.approx(case.final_settlement, rel=1e-10)
	assert late["pressure_bottom"][-1] == pytest.approx(0.0, abs=1e-12)


def test_csv_round_trip_and_errors(tmp_path: Path) -> None:
	r"""Written then read curves are equal; noise is reproducible; invalid times raise."""
	inputs = UserInputs()
	curves = reference_curves(inputs, inputs.young_target, inputs.conductivity_target, noise=0.01, seed=3)
	again = reference_curves(inputs, inputs.young_target, inputs.conductivity_target, noise=0.01, seed=3)
	numpy.testing.assert_array_equal(curves["settlement"], again["settlement"])
	read = read_curves(write_curves(tmp_path / "ref.csv", curves))
	for name, values in curves.items():
		numpy.testing.assert_allclose(read[name], values, rtol=1e-15, atol=0.0)
	late = {name: values[1:] for name, values in curves.items()}
	with pytest.raises(ValueError, match="start at 0"):
		read_curves(write_curves(tmp_path / "late.csv", late))


def write_fake_run(run_dir: Path, curves: Dict[str, FloatArray], scale: float) -> Path:
	r"""``results/measurements.csv`` of a fake run: ``curves`` times ``scale`` at 4 times more instants.

	Args:
	    run_dir: Run folder.
	    curves: Reference curves (linearly refined: the fake run passes through every reference point).
	    scale: Factor on both measured quantities.

	Returns:
	    ``run_dir``.
	"""
	times = numpy.interp(
		numpy.linspace(0.0, curves["time"].size - 1, 4 * curves["time"].size - 3),
		numpy.arange(curves["time"].size),
		curves["time"],
	)
	fake = {"time": times, **{name: scale * numpy.interp(times, curves["time"], curves[name]) for name in MEASURED}}
	write_curves(run_dir / "results" / MEASUREMENTS_FILE, fake)
	return run_dir


def test_cost_at_the_measurement_times(tmp_path: Path) -> None:
	r""":math:`J = 0` on the reference; scaled by 1.1, :math:`\widehat{\mathrm{RMSE}}_q = 0.1\,\mathrm{RMS}(q)/\max q`.

	The simulated curve (refined in time) is read at :math:`t_j` only, :math:`t_0 = 0` left out.
	"""
	inputs = UserInputs()
	curves = reference_curves(inputs, inputs.young_target, inputs.conductivity_target)
	cost = make_cost(curves)
	assert cost(write_fake_run(tmp_path / "exact", curves, 1.0)) == pytest.approx(0.0, abs=1e-14)
	expected = [
		0.1 * math.sqrt(numpy.mean(curves[name][1:] ** 2)) / numpy.max(numpy.abs(curves[name][1:])) for name in MEASURED
	]
	scaled = cost(write_fake_run(tmp_path / "scaled", curves, 1.1))
	assert scaled == pytest.approx(math.sqrt(numpy.mean(numpy.square(expected))), rel=1e-10)
