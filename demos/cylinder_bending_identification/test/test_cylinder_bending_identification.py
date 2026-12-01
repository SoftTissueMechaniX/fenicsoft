r"""Tests of the demo helpers: analytical solution, reference CSV and objective :math:`J` (no FE solve)."""

import math
from pathlib import Path
from typing import Dict

import numpy
import pytest
from analytical import (
	FloatArray,
	lateral_displacement,
	make_cost,
	read_reference_csv,
	reference_curves,
	second_moment_of_area,
	shear_coefficient,
	tip_deflection,
	write_reference_csv,
)
from cylinder_worker import CylinderBendingWorker
from inputs import UserInputs
from main import make_reference


def test_tip_deflection_bending_plus_shear() -> None:
	r""":math:`\delta = F L^3/(3EI) + F L/(k_s G A)`; the shear part vanishes as :math:`R/L \to 0`."""
	force, young, poisson, radius, length = 2.0, 3.0, 0.25, 0.5, 7.0
	inertia = math.pi * radius**4 / 4.0
	shear = force * length / (shear_coefficient(poisson) * young / (2.0 * 1.25) * math.pi * radius**2)
	expected = force * length**3 / (3.0 * young * inertia) + shear
	assert tip_deflection(force, young, poisson, radius, length) == pytest.approx(expected, rel=1e-14)
	slender = tip_deflection(force, young, poisson, 1e-3, length)
	assert slender == pytest.approx(force * length**3 / (3.0 * young * second_moment_of_area(1e-3)), rel=1e-6)
	assert shear_coefficient(0.0) == pytest.approx(6.0 / 7.0, rel=1e-15)


def test_lateral_displacement_scaling() -> None:
	r""":math:`u_y \propto \nu/E`, odd in :math:`x` and :math:`y`, zero at the loaded end."""
	args = (1.0, 2.0, 0.3, 1.0, 10.0)
	reference = lateral_displacement(*args, point=(0.5, 0.5, 5.0))
	assert reference > 0.0
	assert lateral_displacement(1.0, 4.0, 0.15, 1.0, 10.0, (0.5, 0.5, 5.0)) == pytest.approx(reference / 4, rel=1e-14)
	assert lateral_displacement(*args, point=(-0.5, 0.5, 5.0)) == pytest.approx(-reference, rel=1e-14)
	assert lateral_displacement(*args, point=(0.5, 0.5, 10.0)) == 0.0


def test_reference_csv_round_trip(tmp_path: Path) -> None:
	r"""Written then read curves are equal; ``#`` lines (added here) are skipped."""
	curves = reference_curves([0.0, 0.5, 1.0], [0.0, 1.0, 2.0], 1.0, 0.3, 1.0, 10.0, (0.5, 0.5, 5.0))
	path = write_reference_csv(tmp_path / "ref.csv", curves)
	path.write_text("# experiment 1\n" + path.read_text())
	read = read_reference_csv(path)
	for name, values in curves.items():
		numpy.testing.assert_allclose(read[name], values, rtol=1e-15, atol=0.0)


def test_reference_noise_and_errors(tmp_path: Path) -> None:
	r"""Noise is reproducible (seed) and changes the curves; invalid inputs raise."""
	args = ([0.0, 0.5, 1.0], [0.0, 1.0, 2.0], 1.0, 0.3, 1.0, 10.0, (0.5, 0.5, 5.0))
	noisy = reference_curves(*args, noise=0.01, seed=3)
	assert not numpy.array_equal(noisy["tip_deflection"], reference_curves(*args)["tip_deflection"])
	numpy.testing.assert_array_equal(
		noisy["tip_deflection"], reference_curves(*args, noise=0.01, seed=3)["tip_deflection"]
	)
	with pytest.raises(ValueError):
		reference_curves([0.0, 0.0], [0.0, 1.0], *args[2:])
	with pytest.raises(ValueError):
		reference_curves([0.0, 1.0], [0.0], *args[2:])
	(tmp_path / "bad.csv").write_text("time,force\n0,0\n")
	with pytest.raises(ValueError):
		read_reference_csv(tmp_path / "bad.csv")
	late = reference_curves([0.5, 1.0], [0.0, 1.0], *args[2:])
	with pytest.raises(ValueError, match="start at 0"):
		read_reference_csv(write_reference_csv(tmp_path / "late.csv", late))


def fake_outputs(inputs: UserInputs, times: FloatArray, scale: float) -> Dict[str, FloatArray]:
	r"""Outputs of a fake run: the analytical curves times ``scale``, at ``times``.

	Args:
	    inputs: Inputs.
	    times: Simulated times.
	    scale: Factor on both QOIs.

	Returns:
	    Curves by name, as the worker returns them.
	"""
	force = inputs.force_max * times
	delta = scale * tip_deflection(force, inputs.young_target, inputs.poisson_target, inputs.radius, inputs.length)
	u_y = scale * lateral_displacement(
		force, inputs.young_target, inputs.poisson_target, inputs.radius, inputs.length, inputs.lateral_point
	)
	return {"time": times, "tip_deflection": delta, "lateral_displacement": u_y}


def test_cost_interpolates_the_reference(tmp_path: Path) -> None:
	r"""Simulated times between the CSV times: the reference is interpolated.

	:math:`J = 0` on the exact curves (linear in :math:`t`); :math:`J = 0.1\,\mathrm{RMS}(t_i)` for curves scaled by
	1.1 (each scaled RMSE is :math:`0.1\,\mathrm{RMS}(t_i)`, :math:`\max_j |q^{ref}_j|` being reached at :math:`t = 1`).
	"""
	inputs = UserInputs()
	reference = read_reference_csv(make_reference(inputs, tmp_path / "ref.csv", noise=0.0))
	times = numpy.linspace(0.0, 1.0, 11, dtype=numpy.float64)  # 0.1 steps, CSV every 0.2
	cost = make_cost(reference)
	assert cost(fake_outputs(inputs, times, 1.0)) == pytest.approx(0.0, abs=1e-12)
	expected = 0.1 * math.sqrt(numpy.mean(times[1:] ** 2))
	assert cost(fake_outputs(inputs, times, 1.1)) == pytest.approx(expected, rel=1e-10)


def test_worker_spec_round_trip(tmp_path: Path) -> None:
	r"""The worker survives ``worker.json`` (what the MPI subprocess rebuilds), optional failure threshold included."""
	worker = CylinderBendingWorker(mesh=tmp_path / "m", times=(0.0, 1.0), forces=(0.0, 2e-4), fail_poisson_above=0.25)
	spec = worker.spec()
	assert spec["class"] == "cylinder_worker:CylinderBendingWorker"
	assert CylinderBendingWorker.from_spec(spec["settings"]) == worker
