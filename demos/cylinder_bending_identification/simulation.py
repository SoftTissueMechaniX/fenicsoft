r"""Worker of the identification: one neo-Hookean cantilever bending solve at :math:`(E, \nu)`, on MPI ranks.

Launched by the driver (``main.py``) through :class:`fenicsoft.optimisation.MpiRunner`::

	mpirun -n N python3 simulation.py --parameters <run>/parameters.json --output-dir <run> \
		--mesh <mesh base> --reference <reference.csv> [--write-solution] [--fail-poisson-above NU]

Problem, unknown :math:`\mathbf u` (P2), on the cylinder :math:`\Omega_0` of radius :math:`R`, length :math:`L`:

.. math::
	\int_{\Omega_0} \mathbf P(\mathbf F) : \nabla \delta\mathbf u \,\mathrm dV
	- \int_{\Gamma_{top}} \mathbf T(t) \cdot \delta\mathbf u \,\mathrm d\Gamma_0 = 0
	\quad \forall \delta\mathbf u, \qquad
	\mathbf T(t) = \frac{F(t)}{|\Gamma_{top}|}\, \mathbf e_x \ \text{(dead load)},

.. math::
	\Psi = C_1(\bar I_1 - 3) + \frac{\kappa}{2}(J - 1)^2, \qquad
	C_1 = \frac{E}{4(1+\nu)}, \quad \kappa = \frac{E}{3(1-2\nu)},

:math:`\mathbf u = \mathbf 0` on BOTTOM (:math:`z = 0`), WALL traction-free. :math:`F(t)` is the reference CSV load,
piecewise linear: one step per CSV interval :math:`[t_j, t_{j+1}]`, :math:`F: F_j \to F_{j+1}`, each in
``increments_per_segment`` increments, so the simulated loading is the measured one.

Outputs in ``<output-dir>``: ``results/<stem>.dat`` (QOIs :math:`t`, :math:`\delta = u_x(0, 0, L)`,
:math:`u_y(a, a, L/2)`), ``<stem>.sta`` / ``.out`` (solver logs), ``status.json``; with ``--write-solution`` also
``results/<stem>.xdmf``. ``--fail-poisson-above`` returns a failure for :math:`\nu` above the value (no solve): a
test of the failure handling of the driver.
"""

import argparse
import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import dolfin
import dolfin_mech
from analytical import FloatArray, read_reference_csv
from inputs import UserInputs

import fenicsoft
from fenicsoft.mesh_geometries import CylinderMarker
from fenicsoft.optimisation import exit_now, parse_worker_arguments, run_worker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerOptions:
	r"""Options of the worker, after the ``--parameters`` / ``--output-dir`` of the runner.

	Attributes:
	    mesh: Base path of the XDMF mesh files (``<base>_domain.xdmf``...).
	    reference: Reference CSV (loading history :math:`(t_j, F_j)`).
	    write_solution: Write the displacement XDMF.
	    fail_poisson_above: Report a failure, without solving, if :math:`\nu` is above; None: never.
	"""

	mesh: Path
	reference: Path
	write_solution: bool = False
	fail_poisson_above: Optional[float] = None


def parse_options(extra: Sequence[str]) -> WorkerOptions:
	r"""Parse the worker options.

	Args:
	    extra: Arguments left by :func:`fenicsoft.optimisation.parse_worker_arguments`.

	Returns:
	    Options.
	"""
	parser = argparse.ArgumentParser(description="Cylinder bending worker.")
	parser.add_argument("--mesh", type=Path, required=True)
	parser.add_argument("--reference", type=Path, required=True)
	parser.add_argument("--write-solution", action="store_true")
	parser.add_argument("--fail-poisson-above", type=float, default=None)
	args = parser.parse_args(extra)
	return WorkerOptions(args.mesh, args.reference, args.write_solution, args.fail_poisson_above)


def build_problem(
	inputs: UserInputs,
	young: float,
	poisson: float,
	mesh_base: Path,
	times: FloatArray,
	forces: FloatArray,
	write_solution: bool,
) -> dolfin_mech.problems.Problem:
	r"""Problem of the module docstring: mesh, :math:`\mathbf u`, neo-Hooke law, clamp, load steps, QOIs.

	Args:
	    inputs: Inputs.
	    young: :math:`E`.
	    poisson: :math:`\nu`.
	    mesh_base: Base path of the XDMF mesh files.
	    times: :math:`t_j` of the reference (:func:`analytical.read_reference_csv`: :math:`t_0 = 0`, increasing).
	    forces: :math:`F_j`.
	    write_solution: Add the output fields :math:`\mathbf F`, :math:`J`.

	Returns:
	    The problem.
	"""
	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(mesh_base)

	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)
	problem.displacement_subsol = problem.add_vector_subsol(name="U", family="CG", degree=inputs.displacement_degree)
	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()
	problem.set_quadrature_degree(inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(0)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)
	if write_solution:
		problem.add_foi(expr=problem.kinematics.F, fs=problem.mfoi_fs, name="F")
		problem.add_foi(expr=problem.kinematics.J, fs=problem.sfoi_fs, name="J")

	# Psi = C1 (I1_bar - 3) + kappa/2 (J - 1)^2, (C1, kappa) from (E, nu)
	mat_iso = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics,
		parameters=fenicsoft.materials.iso.neo_hooke.Parameters.from_young_poisson(young=young, poisson=poisson),
		name="neo_hooke",
	)
	mat_vol = fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics,
		parameters=fenicsoft.materials.volumetric.VolumetricPenaltyParameters.from_young_poisson(
			young=young, poisson=poisson
		),
		name="volumetric_penalty",
	)
	problem.add_operator(
		fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=mat_iso + mat_vol,
			measure=problem.dV,
		)
	)

	# BOTTOM clamped (all steps)
	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=int(CylinderMarker.BOTTOM),
		val=[0.0] * 3,
	)

	# TOP: T = F(t)/|Gamma_top| e_x, F piecewise linear on the reference intervals (one step each)
	top = problem.dS(int(CylinderMarker.TOP))
	top_area = dolfin.assemble(dolfin.Constant(1.0) * top)
	for t_start, t_end, f_start, f_end in zip(times[:-1], times[1:], forces[:-1], forces[1:]):
		dt = (t_end - t_start) / inputs.increments_per_segment
		k_step = fenicsoft.integration.add_step(
			problem, fenicsoft.integration.Step(duration=t_end - t_start, init_dt=dt, min_dt=dt / 64.0, max_dt=dt)
		)
		problem.add_surface_force0_loading_operator(
			k_step=k_step,
			measure=top,
			F_ini=[f_start / top_area, 0.0, 0.0],
			F_fin=[f_end / top_area, 0.0, 0.0],
		)

	# QOIs (points inside the mesh: no extrapolation, exact under MPI)
	problem.add_qoi(
		name="tip_deflection", expr=problem.displacement_subsol.subfunc[0], point=inputs.tip_point, update_type="direct"
	)
	problem.add_qoi(
		name="lateral_displacement",
		expr=problem.displacement_subsol.subfunc[1],
		point=inputs.lateral_point,
		update_type="direct",
	)
	return problem


def simulate(parameters: Dict[str, float], output_dir: Path, options: WorkerOptions) -> bool:
	r"""Solve at :math:`(E, \nu)` = ``parameters["young"], parameters["poisson"]``, QOIs in ``output_dir``.

	Args:
	    parameters: ``{"young": E, "poisson": nu}``.
	    output_dir: Output folder.
	    options: Worker options.

	Returns:
	    True if every step converged.
	"""
	inputs = UserInputs()
	young, poisson = parameters["young"], parameters["poisson"]
	if options.fail_poisson_above is not None and poisson > options.fail_poisson_above:
		logger.warning(f"nu = {poisson} > {options.fail_poisson_above}: failure injected (--fail-poisson-above).")
		return False

	reference = read_reference_csv(options.reference)
	problem = build_problem(
		inputs, young, poisson, options.mesh, reference["time"], reference["force"], options.write_solution
	)
	(output_dir / "results").mkdir(parents=True, exist_ok=True)
	results_base = output_dir / "results" / inputs.stem_name
	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(problem=problem, parameters=inputs.solver_parameters),
		parameters=inputs.integrator_parameters,
		print_out=str(output_dir / inputs.stem_name),  # type:ignore
		print_sta=str(output_dir / inputs.stem_name),  # type:ignore
		write_qois=str(results_base),  # type:ignore
		write_sol=str(results_base) if options.write_solution else False,  # type:ignore
	)
	try:
		return integrator.integrate()
	finally:
		integrator.close()


if __name__ == "__main__":
	fenicsoft.io.configure_logging(dolfin.MPI.rank(dolfin.MPI.comm_world))
	worker_options = parse_options(parse_worker_arguments().extra)
	exit_now(run_worker(functools.partial(simulate, options=worker_options)))
