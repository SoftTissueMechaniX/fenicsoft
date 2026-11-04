r"""Unit tests of :mod:`fenicsoft.optimisation.report`: settings sections, console block, JSON file."""

import json
from pathlib import Path
from typing import Mapping

from fenicsoft.optimisation.identification import Identification, NloptSettings
from fenicsoft.optimisation.parameters import BoundedParameter
from fenicsoft.optimisation.report import format_run_settings, run_settings, write_run_settings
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
	assert sections["parameters"]["young"] == {"initial": 2.0, "lower": 0.2, "upper": 5.0}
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
	assert young.endswith(": initial 2.0, lower 0.2, upper 5.0")
	assert next(line for line in lines if line.lstrip().startswith("t ")).endswith(": [1, 2]")
	colons = {line.index(":") for line in lines if not line.startswith("[")}
	assert len(colons) == 1  # aligned
	path = write_run_settings(tmp_path / "sub" / "run_settings.json", sections)
	assert json.loads(path.read_text()) == sections


def test_format_empty() -> None:
	r"""No section: empty text; an empty dictionary value: ``{}``."""
	assert format_run_settings({}) == ""
	assert format_run_settings({"s": {"k": {}}}) == "[s]\n  k: {}"
