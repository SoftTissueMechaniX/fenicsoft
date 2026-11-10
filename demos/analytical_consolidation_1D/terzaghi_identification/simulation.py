r"""Worker of the identification: one Terzaghi consolidation at :math:`(E, k)`, solved in dimensionless variables.

Launched by the driver (``main.py``) through :class:`fenicsoft.optimisation.MpiRunner`::

	mpirun -n N python3 simulation.py --parameters <run>/parameters.json --output-dir <run> \
		--mesh <mesh base> --reference <reference.csv> [--write-solution]

``parameters.json`` holds the SI values ``{"young": E, "conductivity": k}``. The model is the one of
``nondim_parameters/main.py`` (its functions are reused as they are): St Venant--Kirchhoff skeleton, Darcy, unknowns
:math:`(\hat{\mathbf u}, \hat p)` (P2/P1),

.. math::
	R_u = \int_{\Omega_0} \big(\hat{\mathbf S} - J \hat p\, \mathbf C^{-1}\big) : \delta\mathbf E \,\mathrm d\hat V
	      + \int_{\hat x=0} \hat p_0\, J\mathbf F^{-T}\mathbf N\cdot\delta\mathbf u \,\mathrm d\hat S = 0, \qquad
	R_p = \int_{\Omega_0} \frac{J - J^n}{\Delta \hat t}\,\delta p
	      + \hat k\, J\mathbf C^{-1} \hat\nabla \hat p \cdot \hat\nabla \delta p \,\mathrm d\hat V = 0,

:math:`\hat p = 0` on the drained face :math:`x = 0` (from :math:`t = 0`), :math:`u_x = 0` on :math:`x = L`,
:math:`u_y = 0` on :math:`y \in \{0, W\}`, :math:`\hat p(t = 0) = \hat p_0` elsewhere.

**Nondimensionalisation, per evaluation.** The scales follow the evaluated parameters:

.. math::
	L_0 = L, \qquad \mu_0 = M(E, \nu), \qquad t_0 = \frac{L^2}{k M}, \qquad
	\hat E = \frac{E}{\mu_0}, \quad \hat k = \frac{k \mu_0 t_0}{L_0^2} = 1, \quad \hat t = \frac{t}{t_0},

so whatever :math:`(E, k)` NLopt tries (:math:`k` over four decades), the solved system is :math:`\mathcal O(1)`.
The measurement times :math:`t_j` (SI) become :math:`\hat t_j = t_j/t_0`: one step per interval, ending exactly at
each :math:`\hat t_j`.

Outputs in ``<output-dir>``: ``results/measurements.csv`` (**SI**: :math:`t`, settlement :math:`u(t)` at
:math:`(0, W/2)`, pressure :math:`p_b(t)` at :math:`(L, W/2)`), ``results/terzaghi.dat`` (raw QOIs, solver time
:math:`\hat t`), ``terzaghi.sta`` / ``.out`` (solver logs), ``status.json``; with ``--write-solution`` also
``results/terzaghi.xdmf`` (geometry in m, time in s, fields dimensionless).
"""

import argparse
import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence

import dolfin
import dolfin_mech
from reference import MEASUREMENTS_FILE, read_curves, write_curves
from terzaghi_inputs import UserInputs, nondim

from fenicsoft import io, materials
from fenicsoft.io import read_qois, xdmf_units
from fenicsoft.optimisation import exit_now, parse_worker_arguments, run_worker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerOptions:
	r"""Options of the worker, after the ``--parameters`` / ``--output-dir`` of the runner.

	Attributes:
	    mesh: Base path of the XDMF mesh files (in m).
	    reference: Reference CSV (measurement times :math:`t_j`).
	    write_solution: Write the XDMF fields.
	"""

	mesh: Path
	reference: Path
	write_solution: bool = False


def parse_options(extra: Sequence[str]) -> WorkerOptions:
	r"""Parse the worker options.

	Args:
	    extra: Arguments left by :func:`fenicsoft.optimisation.parse_worker_arguments`.

	Returns:
	    Options.
	"""
	parser = argparse.ArgumentParser(description="Terzaghi identification worker.")
	parser.add_argument("--mesh", type=Path, required=True)
	parser.add_argument("--reference", type=Path, required=True)
	parser.add_argument("--write-solution", action="store_true")
	args = parser.parse_args(extra)
	return WorkerOptions(args.mesh, args.reference, args.write_solution)


def build_problem(model: nondim.UserInputs, mesh_base: Path) -> dolfin_mech.problems.Problem:
	r"""Problem of the module docstring, in hats, with the two measured QOIs in SI.

	Args:
	    model: ``nondim_parameters`` inputs at the evaluated :math:`(E, k)` (:meth:`terzaghi_inputs.UserInputs.model`).
	    mesh_base: Base path of the XDMF mesh files (in m).

	Returns:
	    The problem.
	"""
	scales = model.scales
	mesh, domains, boundaries, points = io.load_mesh_data(mesh_base)
	mesh.coordinates()[:] = scales.nondimensionalize_length(mesh.coordinates())  # X_hat = X / L0
	mesh.bounding_box_tree().build(mesh)
	coefficients = nondim.DimensionlessCoefficients.from_inputs(model)  # E_hat, p0_hat, k_hat, t_hat steps

	problem = nondim.initialise_problem(mesh, domains, boundaries, points, model, coefficients)
	material = materials.iso.kirchhoff.Constitutive(
		kinematics=problem.kinematics,
		parameters=materials.iso.kirchhoff.Parameters.from_young_poisson(
			young=coefficients.young, poisson=model.poisson
		),
		name="kirchhoff",
	)
	nondim.set_boundary_dirichlet(problem, boundaries)
	nondim.set_boundary_neumann(problem, coefficients.load)
	nondim.set_weak_form(problem, material, coefficients.conductivity)

	# QOIs in SI (u = L0 u_hat, p = mu0 p_hat) at y = W/2, on the loaded and the impermeable faces
	u_func, p_func = problem.displacement_subsol.func, problem.pl_subsol.func
	mid = scales.nondimensionalize_length(model.width / 2.0)
	problem.add_qoi(
		name="settlement", expr=scales.redimensionalize_length(u_func[0]), point=[0.0, mid], update_type="direct"
	)
	problem.add_qoi(
		name="pressure_bottom", expr=scales.redimensionalize_stress(p_func), point=[1.0, mid], update_type="direct"
	)
	return problem


def simulate(parameters: Dict[str, float], output_dir: Path, options: WorkerOptions) -> bool:
	r"""Solve at :math:`(E, k)` = ``parameters["young"], parameters["conductivity"]``; SI measurements written.

	Args:
	    parameters: ``{"young": E, "conductivity": k}``, SI.
	    output_dir: Output folder.
	    options: Worker options.

	Returns:
	    True if every step converged.
	"""
	inputs = UserInputs()
	times = read_curves(options.reference)["time"]
	model = inputs.model(parameters["young"], parameters["conductivity"], times)
	problem = build_problem(model, options.mesh)

	(output_dir / "results").mkdir(parents=True, exist_ok=True)
	results_base = output_dir / "results" / inputs.stem_name
	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters={"sol_tol": list(model.sol_tol), "n_iter_max": model.n_iter_max},
			relax_type="constant",
			write_iter=False,
		),
		parameters=model.time_integrator_param,
		print_out=str(output_dir / inputs.stem_name),  # type: ignore
		print_sta=str(output_dir / inputs.stem_name),  # type: ignore
		write_qois=str(results_base),  # type: ignore
		write_sol=str(results_base) if options.write_solution else False,  # type: ignore
	)
	try:
		converged = integrator.integrate()
	finally:
		integrator.close()

	if converged and dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
		qois = read_qois(f"{results_base}.dat")
		qois["time"] = model.scales.redimensionalize_time(qois.pop("t"))  # t = t0 t_hat
		write_curves(output_dir / "results" / MEASUREMENTS_FILE, qois)
		if options.write_solution:
			xdmf_units.redimensionalize_results(Path(f"{results_base}.xdmf"), model.scales.length, model.scales.time)
	return converged


if __name__ == "__main__":
	io.configure_logging(dolfin.MPI.rank(dolfin.MPI.comm_world))
	worker_options = parse_options(parse_worker_arguments().extra)
	exit_now(run_worker(functools.partial(simulate, options=worker_options)))
