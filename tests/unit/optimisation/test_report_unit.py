r"""Unit tests of :mod:`fenicsoft.optimisation.report`: settings sections, console block, JSON file."""

import json
from pathlib import Path
from typing import Mapping

import pytest

from fenicsoft.optimisation.identification import Identification, IdentificationResult, NloptSettings
from fenicsoft.optimisation.parameters import BoundedParameter
from fenicsoft.optimisation.report import (
	ParameterUnit,
	_version,  # pyright: ignore[reportPrivateUsage]
	format_identification_summary,
	format_run_settings,
	identification_summary,
	run_settings,
	write_json,
	write_run_settings,
)
from fenicsoft.optimisation.runner import MpiRunner, Runner, RunResult


class NoRunner:
	r"""Runner that is not an :class:`MpiRunner` (never called here)."""

	def run(self, parameters: Mapping[str, float], run_dir: Path) -> RunResult:
		r"""Not used.

		Args:
		    parameters: Unused.
		    run_dir: Unused.

		Returns:
		    A failure.
		"""
		return RunResult(False, None, 0.0, "not run", run_dir)


def make_identification(tmp_path: Path, runner: Runner) -> Identification:
	r""":math:`E \in [0.2, 5]` (initial 2), :math:`\nu \in [0, 0.49]` (initial 0.1).

	Args:
	    tmp_path: Output folder.
	    runner: Runner.

	Returns:
	    The identification.
	"""
	return Identification(
		parameters=[BoundedParameter("young", 2.0, 0.2, 5.0), BoundedParameter("poisson", 0.1, 0.0, 0.49)],
		runner=runner,
		cost=lambda run_dir: 0.0,
		output_dir=tmp_path,
	)


def test_sections_of_an_mpi_run(tmp_path: Path) -> None:
	r"""Standard sections, every optimiser field, the full command with its ranks, then the caller's sections."""
	script = tmp_path / "simulation.py"
	script.write_text("")
	runner = MpiRunner(script=script, n_ranks=1, script_args=("--mesh", "m"), timeout=60.0)
	settings = NloptSettings(algorithm="GN_CRS2_LM", population=20, seed=1)
	sections = run_settings(
		make_identification(tmp_path, runner), settings, extra={"command_line": {"np": 1, "output": tmp_path}}
	)
	assert list(sections) == ["environment", "runner", "optimiser", "penalty", "parameters", "command_line"]
	assert sections["runner"]["n_ranks"] == 1
	assert sections["runner"]["timeout_s"] == 60.0
	assert "simulation.py --parameters <run_dir>/parameters.json" in sections["runner"]["command"]
	assert sections["runner"]["command"].endswith("--mesh m")
	assert sections["optimiser"]["algorithm"] == "GN_CRS2_LM"
	assert sections["optimiser"]["population"] == 20
	assert set(sections["optimiser"]) >= {"max_evaluations", "xtol_abs", "seed", "local_algorithm"}
	assert sections["parameters"]["young"] == {"initial": 2.0, "lower": 0.2, "upper": 5.0, "log_scale": False}
	assert sections["command_line"]["output"] == str(tmp_path)  # paths as text
	assert sections["environment"]["host"]


def test_console_block_and_json(tmp_path: Path) -> None:
	r"""One ``[section]`` header per section, aligned ``key: value`` lines; the JSON reads back equal."""
	sections = run_settings(make_identification(tmp_path, NoRunner()), NloptSettings(), extra={"x": {"t": (1, 2)}})
	assert "runner" in sections["runner"]
	text = format_run_settings(sections)
	lines = text.splitlines()
	assert "[optimiser]" in lines and "[x]" in lines
	young = next(line for line in lines if line.lstrip().startswith("young"))
	assert young.endswith(": initial 2.0, lower 0.2, upper 5.0, log_scale False")
	assert next(line for line in lines if line.lstrip().startswith("t ")).endswith(": [1, 2]")
	colons = {line.index(":") for line in lines if not line.startswith("[")}
	assert len(colons) == 1  # aligned
	path = write_run_settings(tmp_path / "sub" / "run_settings.json", sections)
	assert json.loads(path.read_text()) == sections


def test_format_empty() -> None:
	r"""No section: empty text; an empty dictionary value: ``{}``."""
	assert format_run_settings({}) == ""
	assert format_run_settings({"s": {"k": {}}}) == "[s]\n  k: {}"


def test_version_of_a_missing_package() -> None:
	r"""An uninstalled distribution is reported, not raised."""
	assert _version("no-such-distribution-fenicsoft") == "not installed"


def identification_result(young: float = 1.03, poisson: float = 0.297) -> IdentificationResult:
	r"""Result of 49 evaluations (1 failed) in 652.4 s at :math:`(E, \nu)` (MPa, -).

	Args:
	    young: Identified :math:`E` (MPa).
	    poisson: Identified :math:`\nu`.

	Returns:
	    The result.
	"""
	return IdentificationResult(
		parameters={"young": young, "poisson": poisson},
		objective=4.5e-4,
		n_evaluations=49,
		n_failures=1,
		nlopt_code=4,
		message="xtol reached",
		best=None,
		wall_time=652.4,
	)


def test_summary_in_si(tmp_path: Path) -> None:
	r""":math:`E` MPa -> Pa, signed relative errors :math:`(p - p^\star)/p^\star`, ranks and wall time; JSON."""
	units = {"young": ParameterUnit("E", "Pa", 1.0e6), "poisson": ParameterUnit("nu")}
	summary = identification_summary(
		identification_result(), "LN_NELDERMEAD", 4, units, targets={"young": 1.0, "poisson": 0.3}
	)
	young = summary["parameters"]["young"]
	assert young["unit"] == "Pa"
	assert young["identified"] == pytest.approx(1.03e6, rel=1e-12)
	assert young["target"] == pytest.approx(1.0e6, rel=1e-12)
	assert young["relative_error"] == pytest.approx(0.03, rel=1e-10)
	assert summary["parameters"]["poisson"]["relative_error"] == pytest.approx(-0.01, rel=1e-10)
	assert summary["n_ranks"] == 4 and summary["wall_time_s"] == 652.4
	path = write_json(tmp_path / "sub" / "identification.json", summary)
	assert json.loads(path.read_text()) == summary

	text = format_identification_summary(summary).splitlines()
	assert text[0] == (
		"Identification LN_NELDERMEAD: xtol reached, 49 evaluations (1 failed) on 4 MPI ranks in 10 min 52 s"
	)
	assert text[1].startswith("  E  = 1.0300e+06 Pa  ")
	assert text[1].endswith("(target 1.0000e+06 Pa, error +3.00 %)")
	assert text[2].endswith("error -1.00 %)")
	assert text[3] == "  J  = 4.500e-04"


def test_summary_without_units_or_targets() -> None:
	r"""Defaults: name as symbol, ``-``, factor 1, no target; a zero target has no relative error."""
	summary = identification_summary(identification_result(poisson=0.0), "GN_CRS2_LM", 1, targets={"poisson": 0.0})
	young = summary["parameters"]["young"]
	assert young == {"symbol": "young", "unit": "-", "identified": 1.03}
	assert summary["parameters"]["poisson"]["relative_error"] is None
	text = format_identification_summary(summary).splitlines()
	assert text[1] == "  young   = 1.0300e+00 -   "
	assert text[2].endswith("error n/a)")
