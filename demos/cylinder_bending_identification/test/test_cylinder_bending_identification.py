r"""Tests of the demo helpers: analytical solution, reference CSV and objective :math:`J` (no FE solve)."""

import math
from pathlib import Path

import numpy
import pytest
from analytical import (
	FloatArray,
	lateral_displacement,
	read_reference_csv,
	reference_curves,
	second_moment_of_area,
	shear_coefficient,
	tip_deflection,
	write_reference_csv,
)
from inputs import UserInputs
from main import format_summary, make_cost, make_reference, write_summary

from fenicsoft.optimisation import IdentificationResult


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


def write_fake_run(run_dir: Path, inputs: UserInputs, times: FloatArray, scale: float) -> None:
	r"""QOI ``.dat`` of a fake run: the analytical curves times ``scale``, at ``times``.

	Args:
	    run_dir: Run folder.
	    inputs: Inputs.
	    times: Simulated times.
	    scale: Factor on both QOIs.
	"""
	force = inputs.force_max * times
	delta = scale * tip_deflection(force, inputs.young_target, inputs.poisson_target, inputs.radius, inputs.length)
	u_y = scale * lateral_displacement(
		force, inputs.young_target, inputs.poisson_target, inputs.radius, inputs.length, inputs.lateral_point
	)
	(run_dir / "results").mkdir(parents=True)
	numpy.savetxt(
		run_dir / "results" / f"{inputs.stem_name}.dat",
		numpy.column_stack([times, delta, u_y]),
		header="t tip_deflection lateral_displacement",
	)


def test_cost_interpolates_the_reference(tmp_path: Path) -> None:
	r"""Simulated times between the CSV times: the reference is interpolated.

	:math:`J = 0` on the exact curves (linear in :math:`t`); :math:`J = 0.1\,\mathrm{RMS}(t_i)` for curves scaled by
	1.1 (each scaled RMSE is :math:`0.1\,\mathrm{RMS}(t_i)`, :math:`\max_j |q^{ref}_j|` being reached at :math:`t = 1`).
	"""
	inputs = UserInputs()
	reference = read_reference_csv(make_reference(inputs, tmp_path / "ref.csv", noise=0.0))
	times = numpy.linspace(0.0, 1.0, 11, dtype=numpy.float64)  # 0.1 steps, CSV every 0.2
	write_fake_run(tmp_path / "exact", inputs, times, 1.0)
	write_fake_run(tmp_path / "stiff", inputs, times, 1.1)
	cost = make_cost(inputs, reference)
	assert cost(tmp_path / "exact") == pytest.approx(0.0, abs=1e-12)
	expected = 0.1 * math.sqrt(numpy.mean(times[1:] ** 2))
	assert cost(tmp_path / "stiff") == pytest.approx(expected, rel=1e-10)


def test_summary_in_si(tmp_path: Path) -> None:
	r""":math:`E` in Pa, signed relative errors, wall time: in ``identification.json`` and the console text."""
	inputs = UserInputs()
	result = IdentificationResult(
		parameters={"young": 1.03, "poisson": 0.297},
		objective=4.5e-4,
		n_evaluations=49,
		n_failures=1,
		nlopt_code=4,
		message="xtol reached",
		best=None,
		wall_time=652.4,
	)
	summary = write_summary(inputs, result, "LN_NELDERMEAD", 4, tmp_path / "identification.json")
	young = summary["parameters"]["young"]
	assert young["unit"] == "Pa"
	assert young["identified"] == pytest.approx(1.03e6, rel=1e-12)
	assert young["relative_error"] == pytest.approx(0.03, rel=1e-10)
	assert summary["parameters"]["poisson"]["relative_error"] == pytest.approx(-0.01, rel=1e-10)
	assert (tmp_path / "identification.json").is_file()
	text = format_summary(summary)
	assert "49 evaluations (1 failed) on 4 MPI ranks in 10 min 52 s" in text
	assert "E  = 1.0300e+06 Pa" in text
	assert "error -1.00 %" in text
