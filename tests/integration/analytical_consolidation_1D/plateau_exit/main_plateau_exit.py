r"""Plateau exit of :class:`fenicsoft.integration.DecimatedTimeIntegrator` on a real FEniCS solve.

Reuses the 1D Terzaghi problem of ``../single_step/main_one_steps.py`` (imported, not duplicated) over one step
long enough for consolidation to plateau before :math:`t_{fin}`. This runs
:meth:`~fenicsoft.integration.DecimatedTimeIntegrator._step_is_stagnant` and
:func:`fenicsoft.integration.decimated_time_integrator.is_subsol_stagnant` with real Newton solves, subsol
vectors and MPI collectives, which the unit tests fake.

The step exits once, for every monitored subsol (``sol_tol`` not ``None``):

.. math::
	t - t_{ini} \ge t_{min} \qquad \text{and} \qquad
	\frac{\lVert x - x^{old} \rVert}{\max(\lVert x \rVert, \lVert x^{old} \rVert)} < \epsilon_{plateau}

Settings
--------
* Dominant Terzaghi mode :math:`p \propto e^{-\lambda t}`, :math:`\lambda \approx (\pi/2)^2 c_v / L^2 \approx 0.48`
  s\ :sup:`-1` (:math:`c_v = k M \approx 1.93 \times 10^{-9}` m\ :sup:`2`/s, :math:`L = 10^{-4}` m).
* ``_SOL_TOL = [1e-6, 1e-6]``: Newton tolerances; they only mark both subsols as monitored, not the threshold.
* ``_STAGNATION_PLATEAU_RELATIVE_ERROR = [3e-6, 0.15]``: :math:`p` decays exponentially, so its relative change
  per substep stays :math:`\approx \lambda \Delta t \approx 0.048 < 0.15`. The displacement, whose relative change
  tends to 0, sets the exit time, :math:`t \approx 20` s.
* ``_MIN_SIMU_SECONDS = 15``, ``_DURATION_S = 30``: the floor is below the ~20 s estimate, and the test expects
  an exit in :math:`[15, 0.85 \times 30)` s. Runs failed to converge beyond :math:`t \approx 49` s.
* ``_DT_INI = 0.1``, ``min_dt = dt_ini``, no ``max_dt``: the constant :math:`\Delta t` of ``main_one_steps.py``.
* ``_N_ITER_MAX = 20``: margin over the default 10.

``Problem.add_step`` has no ``min_simu_seconds`` argument: ``_build_problem`` copies it onto ``problem.steps[0]``
(see :class:`fenicsoft.integration.Step`).
"""

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import dolfin
import dolfin_mech

from fenicsoft import integration, io, materials
from fenicsoft.debug.mesh import get_mesh_object_size_stats
from fenicsoft.mesh_geometries import GmshKeys, MeshOptions, RectangleGeometry, RectangleMeshGenerator

_SINGLE_STEP_DIR = Path(__file__).resolve().parent.parent / "single_step"
_main_one_steps_spec = importlib.util.spec_from_file_location("main_one_steps", _SINGLE_STEP_DIR / "main_one_steps.py")
assert _main_one_steps_spec is not None and _main_one_steps_spec.loader is not None
main_one_steps = importlib.util.module_from_spec(_main_one_steps_spec)
main_one_steps = sys.modules.setdefault("main_one_steps", main_one_steps)
if main_one_steps.__spec__ is _main_one_steps_spec:
	_main_one_steps_spec.loader.exec_module(main_one_steps)

UserInputs = main_one_steps.UserInputs
initialise_problem = main_one_steps.initialise_problem
set_boundary_dirichlet = main_one_steps.set_boundary_dirichlet
set_boundary_neumann = main_one_steps.set_boundary_neumann
set_qois_fois = main_one_steps.set_qois_fois
set_weak_form = main_one_steps.set_weak_form

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


_DURATION_S = 30.0
_MIN_SIMU_SECONDS = 15.0

_DT_INI = 0.1

_SOL_TOL = [1e-6, 1e-6]
_N_ITER_MAX = 20

_STAGNATION_PLATEAU_RELATIVE_ERROR = [3e-6, 0.15]


def _build_problem(
	project_prefix: Path, min_simu_seconds: Optional[float]
) -> Tuple[dolfin_mech.problems.Problem, main_one_steps.UserInputs, Any]:
	r"""Build the problem of ``main_one_steps.py`` over the single step of the module docstring.

	Args:
	    project_prefix: Output folder, unique per run (no shared mesh or results between runs).
	    min_simu_seconds: :math:`t_{min}` of the step; None integrates up to :math:`t_{fin}`
	        (see :class:`fenicsoft.integration.Step`).

	Returns:
	    ``(problem, user_inputs, simulation_paths)``.
	"""
	user_inputs = UserInputs(
		project_prefix=project_prefix,
		sol_tol=_SOL_TOL,
		n_iter_max=_N_ITER_MAX,
		steps=[
			integration.Step(
				duration=_DURATION_S,
				init_dt=_DT_INI,
				min_dt=_DT_INI,
				min_simu_seconds=min_simu_seconds,
			),
		],
	)

	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	geometry_config = RectangleGeometry(length=user_inputs.length, width=user_inputs.width)

	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		msh_file = None
		if rank == 0:
			if simulation_paths.mesh_folder.exists():
				shutil.rmtree(simulation_paths.mesh_folder)
				simulation_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			mesh_options = MeshOptions(
				min_size=user_inputs.min_char_length,
				max_size=user_inputs.max_char_length,
				generate_quads=False,
				extra_opts={GmshKeys.TERMINAL: 0, GmshKeys.OPTIMIZE_NETGEN: 1},
			)
			with RectangleMeshGenerator(geometry_config, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)
			io.convert_msh_to_xdmf(msh_file, prune_z=True)

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)
	get_mesh_object_size_stats(mesh)

	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)

	problem.steps[0].min_simu_seconds = user_inputs.steps[0].min_simu_seconds

	kirchhoff_material = materials.iso.kirchhoff.Constitutive(
		kinematics=problem.kinematics, parameters=user_inputs.kirchhoff_params, name="kirchoff"
	)

	problem = set_boundary_dirichlet(problem, boundaries_mf)
	problem = set_boundary_neumann(problem)
	problem = set_weak_form(problem, user_inputs, material=kirchhoff_material)
	problem = set_qois_fois(problem, geometry_config, user_inputs)

	return problem, user_inputs, simulation_paths


def run_with_plateau(project_prefix: Path, min_simu_seconds: Optional[float]) -> Tuple[bool, Optional[float]]:
	r"""Solve with :class:`~fenicsoft.integration.DecimatedTimeIntegrator` and return the last time reached.

	Args:
	    project_prefix: Output folder, unique per run.
	    min_simu_seconds: See :func:`_build_problem`.

	Returns:
	    ``(success, final_t)``: ``final_t`` is the last time of the QOI ``.dat`` file (None if no data row);
	    ``final_t < duration`` means an early plateau exit.
	"""
	problem, user_inputs, simulation_paths = _build_problem(project_prefix, min_simu_seconds)

	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": user_inputs.sol_tol, "n_iter_max": user_inputs.n_iter_max},
		relax_type="constant",
		write_iter=False,
	)

	integrator = integration.DecimatedTimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.time_integrator_param,
		print_out=str(simulation_paths.outputs_base_name),  # type: ignore
		print_sta=str(simulation_paths.outputs_base_name),  # type: ignore
		write_qois=str(simulation_paths.results_base_name) + "-qois",  # type: ignore
		write_sol=str(simulation_paths.results_base_name),  # type: ignore
		stagnation_plateau_relative_error=_STAGNATION_PLATEAU_RELATIVE_ERROR,
	)

	success = integrator.integrate()
	integrator.close()
	comm.Barrier()

	dat_file = Path(str(simulation_paths.results_base_name) + "-qois.dat")
	final_t: Optional[float] = None
	if rank == 0 and dat_file.exists():
		with open(dat_file) as handle:
			data_lines = [line for line in handle if line.strip()]
		# data_lines[0] is the header row; a lone header (no t=0 row even) means nothing was
		# ever written, so final_t is left at None rather than misreading the header as data.
		if len(data_lines) >= 2:
			final_t = float(data_lines[-1].split()[0])
	final_t = comm.bcast(final_t, root=0)

	return success, final_t
