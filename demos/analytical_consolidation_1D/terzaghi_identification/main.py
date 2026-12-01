r"""Identify :math:`(E, k)` of a poro-elastic column from a Terzaghi consolidation test: serial NLopt, FE solves on MPI.

.. image:: /_static/resources/terzaghi_plane_strain.svg
	:alt: Plane-strain gel rectangle loaded by p0 at x = 0 (drained), u_x = 0 at x = L, rollers on y = 0 and y = W
	:width: 100%
	:align: center

**Problem.** Rectangle :math:`[0, L] \times [0, W]` (plane strain), St Venant--Kirchhoff skeleton :math:`(E, \nu)`,
saturated by an incompressible fluid of hydraulic conductivity :math:`k` (m²/(Pa.s)), loaded at :math:`t = 0` by
:math:`p_0` on its drained face :math:`x = 0`; :math:`u_x = 0` on :math:`x = L` (impermeable), rollers on
:math:`y \in \{0, W\}`. Unknowns :math:`(\mathbf u, p)` (P2/P1). Weak form, BCs and initial state: those of
``../nondim_parameters/main.py``, reused as they are (``terzaghi_worker.py``).

**Measurements.** Settlement :math:`u(t) = u_x(0, W/2, t)` and pressure at the impermeable face
:math:`p_b(t) = p(L, W/2, t)` at :math:`t_j = t_n (j/n)^2` (``terzaghi_inputs.py``). The "experimental" CSV is
Terzaghi's solution at :math:`(E^\star, k^\star) = (5\ \mathrm{kPa}, 1.8\cdot10^{-13}\ \mathrm{m^2/(Pa.s)})`
(``reference.py``): :math:`u_\infty = p_0 L/M` fixes :math:`E` (:math:`\nu` known), the consolidation time
:math:`t_0 = L^2/(kM)` fixes :math:`k`.

**Identification.**

.. math::
	(E, k)^\star = \arg\min_{E \in [10^3, 2\cdot10^4],\ k \in [10^{-15}, 10^{-11}]} J(E, k), \qquad
	J = \sqrt{\tfrac12\big(\widehat{\mathrm{RMSE}}_u^2 + \widehat{\mathrm{RMSE}}_{p_b}^2\big)}.

**Orders of magnitude.** The user gives and reads SI values only (:math:`E \sim 10^4`, :math:`k \sim 10^{-13}`);
two scalings, both internal, make them :math:`\mathcal O(1)`:

* *optimiser*: NLopt works on :math:`\hat p \in [0, 1]` (:class:`fenicsoft.optimisation.BoundedParameter`), linear
  for :math:`E` (one decade), **logarithmic** for :math:`k` (four decades, ``log_scale=True``):
  :math:`\hat k = \ln(k/k_{min})/\ln(k_{max}/k_{min})`, so each step of :math:`\hat k` multiplies :math:`k` by a
  ratio. ``--linear-scale`` switches it off for comparison;
* *solver*: each evaluation solves in hats with the scales of the evaluated :math:`(E, k)`
  (:math:`\mu_0 = M`, :math:`t_0 = L^2/(kM)`), so the Jacobian stays well conditioned for any :math:`k`
  (``terzaghi_worker.py``). ``parameters.json``, ``evaluations.csv`` and ``identification.json`` stay in SI.

**Pipeline** (:mod:`fenicsoft.optimisation`): the *worker* :class:`terzaghi_worker.TerzaghiWorker` (mesh, times;
``simulate(E, k) -> {time, settlement, pressure_bottom}``) is executed by the *runner* (``MpiRunner`` on ``--np``
ranks, or ``SerialRunner`` in this process with ``--serial``), and the *cost* :func:`reference.make_cost` turns its
outputs (arrays) into :math:`J`.

**Fast by design.** Coarse mesh (:math:`L/10`, 2 elements across), one step per measurement interval with 8 constant
increments (80 backward-Euler increments, no adaptivity): one evaluation takes a few seconds on 1 rank. At the target,
the FE curves differ from Terzaghi by :math:`J = 4.7\cdot10^{-3}` (time discretisation, mostly): the identified values
carry this model error.

**Result** (defaults: ``LN_BOBYQA``, from :math:`(3E^\star, k^\star/18)`, 1 rank): 31 evaluations, about 3 min,
:math:`E = 5.000\cdot10^3` Pa (+0.00 %), :math:`k = 1.824\cdot10^{-13}` (+1.35 %), :math:`J = 2.1\cdot10^{-3}`.
With ``--linear-scale``: 24 evaluations, BOBYQA stops on ``xtol`` (:math:`10^{-3}` of :math:`[10^{-15}, 10^{-11}]`
is :math:`10^{-14}`, 6 % of :math:`k^\star`) at :math:`E` -1.85 %, :math:`k` +4.30 %, :math:`J = 1.1\cdot10^{-2}`;
its first evaluation is at :math:`k = 10^{-12}`, not at the guess :math:`10^{-14}` (BOBYQA keeps its initial
trust region, 0.1 of the range, inside the bounds).

**Outputs** (``outputs/``): ``reference.csv`` (synthetic data), ``mesh/``, ``evaluations.csv`` (every evaluation:
parameters in SI, :math:`J`, status, time), ``evaluations/eval_<k>/`` (``worker.json``, ``parameters.json``,
``outputs.json`` (SI curves), ``status.json``, solver logs), ``best/`` (re-run at the optimum, with the XDMF
fields: geometry in m, time in s), ``identification.json`` (SI: target, identified values, relative errors; also
printed), ``run_settings.json`` (every setting, also printed at start), ``initial/`` (run at the initial guess, if
not already evaluated) and ``images/`` (``parameters_history.png``, ``fit.png``, ``initial_vs_optimum.png``).

Usage::

	python3 main.py [--np 1 | --serial] [--max-evaluations 60] [--algorithm LN_NELDERMEAD] [--noise 0.01]
	                [--linear-scale]
"""

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy
from reference import make_cost, read_curves, reference_curves, write_curves
from terzaghi_inputs import MEASURED, UNITS, FloatArray, UserInputs, nondim
from terzaghi_worker import TerzaghiWorker

from fenicsoft import io
from fenicsoft.optimisation import (
	BoundedParameter,
	Identification,
	IdentificationResult,
	MpiRunner,
	NloptSettings,
	Outputs,
	Runner,
	SerialRunner,
	format_identification_summary,
	format_run_settings,
	identification_summary,
	initial_values,
	read_evaluation_log,
	read_outputs,
	run_nlopt,
	run_settings,
	write_json,
	write_run_settings,
)

logger = logging.getLogger(__name__)

#: Legend of the runs drawn in the curve plots.
RUN_LABELS = {"initial": "FE at initial guess", "optimum": "FE at optimum"}


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
	r"""Command-line options.

	Args:
	    argv: Arguments; default ``sys.argv[1:]``.

	Returns:
	    Options.
	"""
	parser = argparse.ArgumentParser(description="Identify (E, k) from a Terzaghi test (NLopt + MPI solves).")
	parser.add_argument("--np", type=int, default=1, help="MPI ranks of each solve (tiny mesh: 1).")
	parser.add_argument("--serial", action="store_true", help="Solve in this process (SerialRunner, no time-out).")
	parser.add_argument("--max-evaluations", type=int, default=60, help="Maximal number of solves.")
	parser.add_argument("--algorithm", default="LN_BOBYQA", help="Derivative-free NLopt algorithm.")
	parser.add_argument("--population", type=int, default=None, help="Population (GN_CRS2_LM, GN_ISRES...).")
	parser.add_argument("--seed", type=int, default=None, help="NLopt seed (stochastic algorithms).")
	parser.add_argument("--timeout", type=float, default=600.0, help="Time limit of one solve (s).")
	parser.add_argument("--output", type=Path, default=UserInputs().project_prefix, help="Output folder.")
	parser.add_argument("--reference", type=Path, default=None, help="Experimental CSV (default: Terzaghi).")
	parser.add_argument("--noise", type=float, default=UserInputs().noise, help="Relative noise of the data.")
	parser.add_argument("--linear-scale", action="store_true", help="Linear (not log) map of k, for comparison.")
	parser.add_argument("--no-final-run", action="store_true", help="Skip the re-run at the optimum.")
	return parser.parse_args(argv)


def identified_parameters(inputs: UserInputs, log_scale: bool = True) -> Tuple[BoundedParameter, ...]:
	r""":math:`E` (linear map) and :math:`k` (log map unless ``log_scale`` is False), bounds and guesses in SI.

	Args:
	    inputs: Inputs (bounds, initial guesses).
	    log_scale: Log map of :math:`k`.

	Returns:
	    The two parameters.
	"""
	return (
		BoundedParameter("young", inputs.young_initial, *inputs.young_bounds),
		BoundedParameter("conductivity", inputs.conductivity_initial, *inputs.conductivity_bounds, log_scale=log_scale),
	)


def plot_results(
	inputs: UserInputs,
	log_path: Path,
	reference: Dict[str, FloatArray],
	runs: Dict[str, Tuple[Outputs, str]],
	folder: Path,
) -> None:
	r"""Plot the parameter history and the curves (skipped if ``matplotlib`` is missing).

	* ``parameters_history.png``: :math:`E`, :math:`k` (log axis), :math:`J` per evaluation, failures in red;
	* ``fit.png``: reference vs simulation at the optimum;
	* ``initial_vs_optimum.png``: reference, initial guess and optimum.

	Args:
	    inputs: Inputs (targets).
	    log_path: ``evaluations.csv``.
	    reference: Reference curves.
	    runs: ``"initial"`` / ``"optimum"`` -> (outputs, line style); missing: curve not drawn.
	    folder: Image folder.
	"""
	try:
		import matplotlib

		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except ImportError:
		logger.warning("matplotlib not available: no plot.")
		return
	folder.mkdir(parents=True, exist_ok=True)
	records = read_evaluation_log(log_path)
	index = numpy.array([r.index for r in records])
	ok = numpy.array([r.succeeded for r in records])
	series = [
		(r"$E$ (Pa)", [r.parameters["young"] for r in records], inputs.young_target, "linear"),
		(r"$k$ (m$^2$/(Pa s))", [r.parameters["conductivity"] for r in records], inputs.conductivity_target, "log"),
		(r"$J$", [r.objective for r in records], None, "log"),
	]
	fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
	for ax, (label, values, target, scale) in zip(axes, series):
		values = numpy.asarray(values)
		ax.plot(index[ok], values[ok], "o-", ms=3, label="converged")
		if numpy.any(~ok):
			ax.plot(index[~ok], values[~ok], "x", color="tab:red", label="failed (penalty)")
		if target is not None:
			ax.axhline(target, ls="--", color="k", lw=1, label="target")
		ax.set_yscale(scale)
		ax.set_ylabel(label)
	axes[0].legend(fontsize=8)
	axes[-1].set_xlabel("evaluation")
	fig.tight_layout()
	fig.savefig(str(folder / "parameters_history.png"), dpi=150)
	plt.close(fig)

	for name, keys in (("fit.png", ("optimum",)), ("initial_vs_optimum.png", ("initial", "optimum"))):
		if all(key in runs for key in keys):
			plot_curves(reference, {RUN_LABELS[key]: runs[key] for key in keys}, folder / name)


def plot_curves(reference: Dict[str, FloatArray], runs: Dict[str, Tuple[Outputs, str]], path: Path) -> None:
	r"""Measured curves :math:`u(t)`, :math:`p_b(t)`: reference points and the simulations of ``runs``.

	Args:
	    reference: Reference curves.
	    runs: Label -> (simulated curves, line style).
	    path: PNG file.
	"""
	import matplotlib.pyplot as plt

	labels = {"settlement": "settlement $u$ (m)", "pressure_bottom": "pressure $p_b$ (Pa)"}
	fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
	for ax, name in zip(axes, MEASURED):
		ax.plot(reference["time"], reference[name], "ko", label="reference (CSV)")
		for label, (simulated, style) in runs.items():
			ax.plot(simulated["time"], simulated[name], style, label=label)
		ax.set_xlabel("time $t$ (s)")
		ax.set_ylabel(labels[name])
		ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(str(path), dpi=150)
	plt.close(fig)


def make_runner(args: argparse.Namespace, worker: TerzaghiWorker) -> Runner:
	r"""Runner of ``worker``: in this process (``--serial``), else ``MpiRunner`` on ``--np`` ranks.

	Args:
	    args: Command-line options.
	    worker: Simulation run by the runner.

	Returns:
	    The runner.
	"""
	if args.serial:
		return SerialRunner(worker)
	return MpiRunner(worker, n_ranks=args.np, timeout=args.timeout, environment={"OMP_NUM_THREADS": "1"})


def main(argv: Optional[Sequence[str]] = None) -> IdentificationResult:
	r"""Mesh, reference data, NLopt identification, re-run at the optimum, summary and plots.

	Args:
	    argv: Command-line arguments (:func:`parse_arguments`).

	Returns:
	    Identification result.
	"""
	args = parse_arguments(argv)
	io.configure_logging(0)
	inputs = dataclasses.replace(UserInputs(), project_prefix=args.output.resolve())
	prefix = inputs.project_prefix

	# Mesh once, in m (the worker scales it by L0); reference data in SI
	model = inputs.model(inputs.young_initial, inputs.conductivity_initial, inputs.times)
	mesh_base = nondim.build_mesh(model).mesh_folder / model.stem_mesh_name
	if args.reference is None:
		curves = reference_curves(inputs, inputs.young_target, inputs.conductivity_target, noise=args.noise)
		reference_path = write_curves(prefix / "reference.csv", curves)
	else:
		reference_path = args.reference.resolve()
	reference = read_curves(reference_path)

	worker = TerzaghiWorker(mesh=mesh_base, times=tuple(float(t) for t in reference["time"]))
	identification = Identification(
		parameters=identified_parameters(inputs, log_scale=not args.linear_scale),
		runner=make_runner(args, worker),
		cost=make_cost(reference),
		output_dir=prefix,
	)
	settings = NloptSettings(
		algorithm=args.algorithm,
		max_evaluations=args.max_evaluations,
		population=args.population,
		seed=args.seed,
	)
	sections = run_settings(
		identification,
		settings,
		extra={
			"command_line": vars(args),
			"reference": {"path": reference_path, "n_points": reference["time"].size},
			"inputs": {"units": "SI (m, Pa, s, m2/(Pa.s))", **dataclasses.asdict(inputs)},
		},
	)
	write_run_settings(prefix / "run_settings.json", sections)
	logger.info(f"Run settings ({prefix / 'run_settings.json'}):\n{format_run_settings(sections)}")
	result = run_nlopt(identification, settings)

	runs: Dict[str, Tuple[Outputs, str]] = {}
	if result.best is not None:
		optimum = read_outputs(Path(result.best.run_dir))
		if not args.no_final_run:  # same runner and worker, with the XDMF fields
			final_runner = make_runner(args, dataclasses.replace(worker, write_solution=True))
			final = identification.simulate(result.parameters, prefix / "best", final_runner)
			optimum = final.outputs or optimum
		if optimum is not None:
			runs["optimum"] = (optimum, "-")

	targets = {"young": inputs.young_target, "conductivity": inputs.conductivity_target}
	summary = identification_summary(result, settings.algorithm, 1 if args.serial else args.np, UNITS, targets)
	write_json(prefix / "identification.json", summary)
	logger.info(format_identification_summary(summary))
	initial = identification.outputs_at(initial_values(identification.parameters), prefix / "initial")
	if initial is not None:
		runs["initial"] = (initial, "--")
	plot_results(inputs, identification.log.path, reference, runs, prefix / "images")
	return result


if __name__ == "__main__":
	io.exit_now(0 if main().success else 1)
