r"""Identify :math:`(E, \nu)` of a neo-Hookean cylinder from a bending test: serial NLopt, FE solves on MPI ranks.

.. image:: /_static/resources/cylinder_bending_identification_bcs.svg
	:alt: Cylinder clamped at z = 0, end force F(t) along x at z = L, probes of u_x at the tip and u_y at mid-span
	:width: 80%
	:align: center

**Problem.** Cylinder :math:`\Omega_0` of radius :math:`R`, length :math:`L` (axis :math:`z`), clamped on BOTTOM
(:math:`z = 0`), bent by an end force :math:`F(t)\,\mathbf e_x` on TOP (:math:`z = L`, uniform dead traction), WALL
traction-free. Unknown: the displacement :math:`\mathbf u` (P2). Compressible neo-Hookean law, weak form
(``simulation.py``):

.. math::
	\Psi = C_1(\bar I_1 - 3) + \frac{\kappa}{2}(J - 1)^2, \quad C_1 = \frac{E}{4(1+\nu)}, \quad
	\kappa = \frac{E}{3(1-2\nu)}, \qquad
	\int_{\Omega_0} \mathbf P : \nabla \delta\mathbf u \,\mathrm dV
	= \int_{\Gamma_{top}} \frac{F(t)}{|\Gamma_{top}|}\, \mathbf e_x \cdot \delta\mathbf u \,\mathrm d\Gamma_0 .

**Measurements.** Tip deflection :math:`\delta = u_x(0, 0, L)` and anticlastic lateral displacement
:math:`u_y(a, a, L/2)`. The "experimental" CSV is the small-strain analytical solution at the target
:math:`(E^\star, \nu^\star)` (``analytical.py``): :math:`\delta \approx F L^3/(3EI)` fixes :math:`E`,
:math:`u_y = \nu F (L - z) a^2/(EI)` fixes :math:`\nu` (with :math:`\delta` alone, :math:`\nu` is not identifiable).

**Identification.** The simulation reproduces the CSV loading :math:`F(t_j)` (one step per CSV interval) and

.. math::
	J(E, \nu) = \sqrt{\tfrac12 \left(\widehat{\mathrm{RMSE}}_\delta^2 + \widehat{\mathrm{RMSE}}_{u_y}^2\right)},
	\qquad \widehat{\mathrm{RMSE}}_q = \frac{1}{\max_j |q^{ref}_j|}
	\sqrt{\frac1n \sum_i \big(q_i - q^{ref}(t_i)\big)^2},

the reference being linearly interpolated at the simulated times :math:`t_i`
(:mod:`fenicsoft.optimisation.error`), is minimised by NLopt over the bounds of :math:`(E, \nu)`
(:func:`fenicsoft.optimisation.run_nlopt`). This script is the serial driver; every evaluation runs
``mpirun -n <np> python3 simulation.py`` (:class:`fenicsoft.optimisation.MpiRunner`). A failed simulation is logged
and penalised, and the optimisation goes on.

**Outputs** (``outputs/``): ``reference.csv`` (synthetic data), ``mesh/``, ``evaluations.csv`` (every evaluation:
parameters, :math:`J`, status, time), ``evaluations/eval_<k>/`` (logs and QOIs of each run), ``best/`` (re-run at the
optimum, with the displacement XDMF), ``identification.json`` (in SI: target, identified values, relative errors,
MPI ranks, total wall time; also printed), ``run_settings.json`` (every setting of the run: environment, command,
optimiser, bounds, command line, inputs; also printed at start), ``initial/`` (run at the initial guess, if not
already evaluated) and ``images/`` (parameter history, fit at the optimum, initial guess vs optimum).

The identified values differ from the target by the model error of the beam solution (3D clamp and end-load
distribution, ignored by the beam theory; finite strains) and the discretisation error: at the target, the FE
:math:`\delta` is 2.8 % and :math:`u_y` 4.2 % above the analytical values, and the default run (49 evaluations,
LN_NELDERMEAD) identifies :math:`E = 1.029` (+2.9 %), :math:`\nu = 0.296` (-1.3 %), :math:`J = 4.5 \cdot 10^{-4}`.
Failures can be tried with ``--fail-poisson-above 0.25``: the solves above are logged ``failed`` and penalised, the
optimiser goes on below.

Usage::

	python3 main.py [--np 4] [--max-evaluations 80] [--algorithm LN_NELDERMEAD] [--fail-poisson-above 0.45]
	python3 main.py --algorithm GN_CRS2_LM --population 20 --seed 1 --max-evaluations 300
"""

import argparse
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy
from analytical import FloatArray, read_reference_csv, reference_curves, write_reference_csv
from inputs import SI_FACTORS, SI_UNITS, SYMBOLS, UserInputs

import fenicsoft
from fenicsoft.io import read_qois
from fenicsoft.mesh_geometries import CylinderGeometry, CylinderMeshGenerator, GmshKeys, MeshOptions
from fenicsoft.optimisation import (
	BoundedParameter,
	Identification,
	IdentificationResult,
	MpiRunner,
	NloptSettings,
	combined_rmse,
	curve_rmse,
	format_duration,
	format_run_settings,
	initial_values,
	read_evaluation_log,
	run_nlopt,
	run_settings,
	write_run_settings,
)

logger = logging.getLogger(__name__)

DEMO_DIR = Path(__file__).resolve().parent
#: Measured quantities: QOI names of ``simulation.py`` = columns of the reference CSV.
MEASURED = ("tip_deflection", "lateral_displacement")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
	r"""Command-line options.

	Args:
	    argv: Arguments; default ``sys.argv[1:]``.

	Returns:
	    Options.
	"""
	parser = argparse.ArgumentParser(description="Identify (E, nu) of a cylinder in bending (NLopt + MPI solves).")
	parser.add_argument("--np", type=int, default=min(4, os.cpu_count() or 1), help="MPI ranks of each solve.")
	parser.add_argument("--max-evaluations", type=int, default=80, help="Maximal number of solves.")
	parser.add_argument("--algorithm", default="LN_NELDERMEAD", help="Derivative-free NLopt algorithm.")
	parser.add_argument("--population", type=int, default=None, help="Population (GN_CRS2_LM, GN_ISRES...).")
	parser.add_argument("--seed", type=int, default=None, help="NLopt seed (stochastic algorithms).")
	parser.add_argument("--timeout", type=float, default=1800.0, help="Time limit of one solve (s).")
	parser.add_argument("--output", type=Path, default=UserInputs().project_prefix, help="Output folder.")
	parser.add_argument("--reference", type=Path, default=None, help="Experimental CSV (default: analytical).")
	parser.add_argument("--noise", type=float, default=UserInputs().noise, help="Relative noise of the data.")
	parser.add_argument("--fail-poisson-above", type=float, default=None, help="Inject failures above this nu.")
	parser.add_argument("--no-final-run", action="store_true", help="Skip the re-run at the optimum.")
	return parser.parse_args(argv)


def generate_mesh(inputs: UserInputs, mesh_folder: Path) -> Path:
	r"""Mesh the cylinder once (Gmsh, serial driver) and convert it to XDMF for the workers.

	Args:
	    inputs: Inputs.
	    mesh_folder: Mesh folder.

	Returns:
	    Base path of the XDMF files.
	"""
	geometry = CylinderGeometry(radius=inputs.radius, height=inputs.length)
	options = MeshOptions(
		min_size=inputs.mesh_min_size, max_size=inputs.mesh_max_size, extra_opts={GmshKeys.OPTIMIZE_NETGEN: 1}
	)
	with CylinderMeshGenerator(geometry, options, mesh_folder) as generator:
		msh_file = generator.generate(inputs.stem_mesh_name)
	fenicsoft.io.convert_msh_to_xdmf(msh_file)
	return mesh_folder / inputs.stem_mesh_name


def make_reference(inputs: UserInputs, path: Path, noise: float) -> Path:
	r"""Synthetic experimental CSV: analytical curves at :math:`(E^\star, \nu^\star)`, :math:`F = F_{max} t`.

	Args:
	    inputs: Inputs (target, geometry, loading).
	    path: CSV file.
	    noise: Relative noise level.

	Returns:
	    ``path``.
	"""
	times = numpy.round(numpy.linspace(0.0, 1.0, inputs.n_load_points), 12)
	curves = reference_curves(
		times=times,
		forces=inputs.force_max * times,
		young=inputs.young_target,
		poisson=inputs.poisson_target,
		radius=inputs.radius,
		length=inputs.length,
		lateral_point=inputs.lateral_point,
		noise=noise,
	)
	return write_reference_csv(path, curves)


def make_cost(inputs: UserInputs, reference: Dict[str, FloatArray]) -> Callable[[Path], float]:
	r"""Objective :math:`J` (module docstring) of a run folder.

	Args:
	    inputs: Inputs (QOI file name).
	    reference: Reference curves (:func:`analytical.read_reference_csv`).

	Returns:
	    ``cost(run_dir) -> J``.
	"""

	def cost(run_dir: Path) -> float:
		qois = read_qois(run_dir / "results" / f"{inputs.stem_name}.dat")
		loaded = qois["t"] > 0.0  # t = 0: unloaded state, zero misfit by construction
		errors = [
			curve_rmse(qois["t"][loaded], qois[name][loaded], reference["time"], reference[name]) for name in MEASURED
		]
		return combined_rmse(errors)

	return cost


def write_summary(
	inputs: UserInputs, result: IdentificationResult, algorithm: str, n_ranks: int, path: Path
) -> Dict[str, Any]:
	r"""``identification.json``, in SI: target, identified value and signed relative error of each parameter.

	.. math::
		e_p = \frac{p - p^\star}{p^\star}

	Args:
	    inputs: Inputs (target).
	    result: Identification result.
	    algorithm: NLopt algorithm name.
	    n_ranks: MPI ranks of each simulation.
	    path: JSON file.

	Returns:
	    The summary.
	"""
	target = {"young": inputs.young_target, "poisson": inputs.poisson_target}
	summary: Dict[str, Any] = {
		"parameters": {
			name: {
				"unit": SI_UNITS[name],
				"target": SI_FACTORS[name] * value,
				"identified": SI_FACTORS[name] * result.parameters[name],
				"relative_error": (result.parameters[name] - value) / value,
			}
			for name, value in target.items()
		},
		"objective": result.objective,
		"algorithm": algorithm,
		"nlopt": result.message,
		"n_evaluations": result.n_evaluations,
		"n_failures": result.n_failures,
		"n_ranks": n_ranks,
		"wall_time_s": result.wall_time,
	}
	path.write_text(json.dumps(summary, indent=2))
	return summary


def format_summary(summary: Dict[str, Any]) -> str:
	r"""Console text of :func:`write_summary`, e.g.

	.. code-block:: text

		Identification LN_NELDERMEAD: xtol reached, 49 evaluations (0 failed) on 2 MPI ranks in 10 min 52 s
		  E  = 1.0291e+06 Pa   (target 1.0000e+06 Pa, error +2.91 %)
		  nu = 2.9607e-01 -    (target 3.0000e-01 -, error -1.31 %)
		  J  = 4.540e-04

	Args:
	    summary: Output of :func:`write_summary`.

	Returns:
	    Multi-line text.
	"""
	lines = [
		f"Identification {summary['algorithm']}: {summary['nlopt']}, {summary['n_evaluations']} evaluations "
		f"({summary['n_failures']} failed) on {summary['n_ranks']} MPI ranks in "
		f"{format_duration(summary['wall_time_s'])}"
	]
	for name, entry in summary["parameters"].items():
		value = f"{entry['identified']:.4e} {entry['unit']}"
		lines.append(
			f"  {SYMBOLS[name]:<2} = {value:<16} (target {entry['target']:.4e} {entry['unit']}, "
			f"error {100.0 * entry['relative_error']:+.2f} %)"
		)
	lines.append(f"  {'J':<2} = {summary['objective']:.3e}")
	return "\n".join(lines)


def plot_results(
	inputs: UserInputs,
	log_path: Path,
	reference: Dict[str, FloatArray],
	best_run: Optional[Path],
	initial: Optional[Path],
	folder: Path,
) -> None:
	r"""Plot the parameter history and the curves (skipped if ``matplotlib`` is missing).

	* ``parameters_history.png``: :math:`E`, :math:`\nu`, :math:`J` per evaluation, failures in red;
	* ``fit.png``: reference vs simulation at the optimum;
	* ``initial_vs_optimum.png``: reference, initial guess and optimum.

	Args:
	    inputs: Inputs (target).
	    log_path: ``evaluations.csv``.
	    reference: Reference curves.
	    best_run: Run folder of the optimum (None: no curve plot).
	    initial: Run folder of the initial guess (None: no ``initial_vs_optimum.png``).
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
		("young", r"$E$ (MPa)", [r.parameters["young"] for r in records], inputs.young_target),
		("poisson", r"$\nu$", [r.parameters["poisson"] for r in records], inputs.poisson_target),
		("objective", r"$J$", [r.objective for r in records], None),
	]
	fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
	for ax, (name, label, values, target) in zip(axes, series):
		values = numpy.asarray(values)
		ax.plot(index[ok], values[ok], "o-", ms=3, label="converged")
		if numpy.any(~ok):
			ax.plot(index[~ok], values[~ok], "x", color="tab:red", label="failed (penalty)")
		if target is not None:
			ax.axhline(target, ls="--", color="k", lw=1, label="target")
		if name == "objective":
			ax.set_yscale("log")
		ax.set_ylabel(label)
	axes[0].legend(fontsize=8)
	axes[-1].set_xlabel("evaluation")
	fig.tight_layout()
	fig.savefig(str(folder / "parameters_history.png"), dpi=150)
	plt.close(fig)

	if best_run is None:
		return
	curves = {"FE at optimum": (best_run, "-")}
	plot_curves(inputs, reference, curves, folder / "fit.png")
	if initial is not None:
		curves = {"FE at initial guess": (initial, "--"), **curves}
		plot_curves(inputs, reference, curves, folder / "initial_vs_optimum.png")


def plot_curves(
	inputs: UserInputs, reference: Dict[str, FloatArray], runs: Dict[str, Tuple[Path, str]], path: Path
) -> None:
	r"""Measured curves (:math:`\delta(F)`, :math:`u_y(F)`): reference points and the simulations of ``runs``.

	Args:
	    inputs: Inputs (QOI file name).
	    reference: Reference curves.
	    runs: Label -> (run folder, line style).
	    path: PNG file.
	"""
	import matplotlib.pyplot as plt

	fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
	for ax, name in zip(axes, MEASURED):
		ax.plot(reference["force"], reference[name], "ko", label="reference (CSV)")
		for label, (run_dir, style) in runs.items():
			qois = read_qois(run_dir / "results" / f"{inputs.stem_name}.dat")
			force = numpy.interp(qois["t"], reference["time"], reference["force"])
			ax.plot(force, qois[name], style, label=label)
		ax.set_xlabel("force $F$ (N)")
		ax.set_ylabel(f"{name} (mm)")
		ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(str(path), dpi=150)
	plt.close(fig)


def initial_run(identification: Identification, runner: MpiRunner, run_dir: Path) -> Optional[Path]:
	r"""Run folder of the initial guess :math:`\mathbf p_0`: its logged evaluation, else a new run in ``run_dir``.

	Local algorithms evaluate :math:`\mathbf p_0` first; global ones may not (hence the new run).

	Args:
	    identification: Identification (log, parameters).
	    runner: Simulation launcher.
	    run_dir: Folder of the new run, if needed.

	Returns:
	    The folder, or None if the simulation at :math:`\mathbf p_0` failed.
	"""
	p0 = initial_values(identification.parameters)
	for record in identification.log.records:
		if record.succeeded and all(
			math.isclose(record.parameters[name], value, rel_tol=1e-9, abs_tol=1e-12) for name, value in p0.items()
		):
			return Path(record.run_dir)
	outcome = runner.run(p0, run_dir)
	logger.info(f"Run at the initial guess ({run_dir}): {outcome.message}")
	return run_dir if outcome.success else None


def main(argv: Optional[Sequence[str]] = None) -> IdentificationResult:
	r"""Mesh, reference data, NLopt identification, re-run at the optimum, summary and plots.

	Args:
	    argv: Command-line arguments (:func:`parse_arguments`).

	Returns:
	    Identification result.
	"""
	args = parse_arguments(argv)
	fenicsoft.io.configure_logging(0)
	inputs = UserInputs()
	prefix = args.output.resolve()
	prefix.mkdir(parents=True, exist_ok=True)

	mesh_base = generate_mesh(inputs, prefix / "mesh")
	reference_path = args.reference or make_reference(inputs, prefix / "reference.csv", args.noise)
	reference = read_reference_csv(reference_path)

	worker_args = ["--mesh", str(mesh_base), "--reference", str(Path(reference_path).resolve())]
	if args.fail_poisson_above is not None:
		worker_args += ["--fail-poisson-above", str(args.fail_poisson_above)]
	runner = MpiRunner(
		script=DEMO_DIR / "simulation.py",
		n_ranks=args.np,
		script_args=tuple(worker_args),
		timeout=args.timeout,
		environment={"OMP_NUM_THREADS": "1"},  # one thread per rank
	)
	identification = Identification(
		parameters=[
			BoundedParameter("young", inputs.young_initial, *inputs.young_bounds),
			BoundedParameter("poisson", inputs.poisson_initial, *inputs.poisson_bounds),
		],
		runner=runner,
		cost=make_cost(inputs, reference),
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
			"reference": {"path": Path(reference_path).resolve(), "n_points": reference["time"].size},
			"inputs": {"units": "mm, N, MPa (N/mm^2), s (summary in SI)", **dataclasses.asdict(inputs)},
		},
	)
	write_run_settings(prefix / "run_settings.json", sections)
	logger.info(f"Run settings ({prefix / 'run_settings.json'}):\n{format_run_settings(sections)}")
	result = run_nlopt(identification, settings)

	best_run = Path(result.best.run_dir) if result.best is not None else None
	if best_run is not None and not args.no_final_run:
		final = dataclasses.replace(runner, script_args=(*runner.script_args, "--write-solution"))
		outcome = final.run(result.parameters, prefix / "best")
		logger.info(f"Re-run at the optimum ({prefix / 'best'}): {outcome.message}")
		best_run = prefix / "best" if outcome.success else best_run

	summary = write_summary(inputs, result, settings.algorithm, args.np, prefix / "identification.json")
	logger.info(format_summary(summary))
	initial = initial_run(identification, runner, prefix / "initial")
	plot_results(inputs, identification.log.path, reference, best_run, initial, prefix / "images")
	return result


if __name__ == "__main__":
	main()
