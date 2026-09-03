r"""Real-FEniCS integration harness for :class:`fenicsoft.io.PeriodicTimeIntegrator`'s plateau exit.

Reuses the exact 1D Terzaghi consolidation problem already validated by
``tests/integration/analytical_consolidation_1D/single_step`` (mesh, materials, weak form,
boundary conditions -- imported directly from that sibling module's own ``main_one_steps.py``,
never duplicated), but drives it with :class:`fenicsoft.io.PeriodicTimeIntegrator` instead of the
base ``dolfin_mech.core.TimeIntegrator``, over a single step long enough for consolidation to
genuinely plateau well before the step's own nominal ``t_fin``. This is what actually exercises
``PeriodicTimeIntegrator.integrate``'s own plateau-exit override
(:meth:`fenicsoft.io.PeriodicTimeIntegrator._step_is_stagnant`,
:func:`fenicsoft.io.periodic_time_integrator.is_subsol_stagnant`) against a real Newton solve,
real subsol vectors, and real MPI collectives -- the one thing the dolfin-free unit tests in
``tests/unit/io/test_periodic_time_integrator_unit.py`` cannot exercise (see that module's own
docstring for why a faked ``Problem``/``NonlinearSolver`` was deliberately not attempted there
instead).

Why these specific numbers (``_DURATION_S``, ``_MIN_SIMU_SECONDS``, ``_DT_INI``, ``_SOL_TOL``,
``_STAGNATION_PLATEAU_FACTOR``) -- worked from the same 1D consolidation closed-form
``main_one_steps.py``'s own analytical comparison already uses, and now also from several real
``make cov``/direct-run attempts that shaped the configuration below far more than the original
first-mode estimate did:

* With this problem's own material/geometry (``UserInputs`` below, identical to
  ``main_one_steps.UserInputs``'s own defaults, including ``load_magnitude=100.0``), the dominant
  Terzaghi mode decays like :math:`\exp(-\lambda t)` with :math:`\lambda \approx (\pi/2)^2\,c_v/L^2`.
  Plugging in :math:`c_v = k\,M \approx 1.8\times10^{-13}\times 10714 \approx 1.93\times10^{-9}`
  m^2/s and :math:`L = 10^{-4}` m gives :math:`\lambda \approx 0.48\,\mathrm{s}^{-1}`.
* **``_SOL_TOL`` monitors *both* subsols (``[1e-6, 1e-6]``), and stays tight for both.** A
  "plateau" means the *whole system* -- displacement and pressure together -- has stopped
  evolving, not just one field; :meth:`fenicsoft.io.PeriodicTimeIntegrator._step_is_stagnant`
  already ANDs across every subsol with a non-``None`` ``sol_tol`` for exactly this reason. What
  the accompanying test actually needs to verify is exactly
  :func:`fenicsoft.io.periodic_time_integrator.is_subsol_stagnant`'s own criterion, directly:
  ``t - t_ini >= min_simu_seconds`` and ``relative_rate < plateau_factor * sol_tol / dt_ini`` for
  *every* monitored subsol. ``sol_tol`` itself, though, has a second, entirely different job:
  it is also Newton's own absolute convergence tolerance for that subsol -- a genuine solve-accuracy
  setting, not just a stagnation-threshold input. An earlier revision of this module loosened
  ``sol_tol[1]`` (pressure) to ``0.05`` to raise its stagnation threshold, which worked but also
  quietly asked Newton itself to converge pressure eight times less precisely -- not something to
  trade away just to make a stagnation check pass. ``_STAGNATION_PLATEAU_FACTOR`` (see below) is
  what actually decouples the two jobs, so ``_SOL_TOL`` here stays tight for both subsols.
* **The asymmetry that caused several earlier revisions to overcomplicate this**: pressure decays
  *exponentially towards zero*, so its own *relative* rate of change (:math:`\dot p / p`) is
  essentially *constant*, converging to :math:`-\lambda` (a short computation confirms this: for
  :math:`p(t) = p_0 e^{-\lambda t}`, the substep-to-substep relative change
  :math:`\approx 1 - e^{-\lambda\,dt} \approx \lambda\,dt` for small :math:`\lambda\,dt`, so
  ``relative_rate = _relative_error(...)/dt`` :math:`\approx \lambda`, independent of :math:`t`).
  Earlier revisions of this module treated this as meaning pressure could *only* ever register as
  stagnant via :func:`fenicsoft.io.periodic_time_integrator._relative_error`'s near-zero special
  case (both increment and reference below its fixed ``1e-9`` epsilon) -- true only if
  ``plateau_factor * sol_tol / dt_ini`` is chosen *smaller* than :math:`\lambda`. Three real,
  direct (non-pytest) runs (captured via the integrator's own ``.sta`` status file: one line per
  substep, ``k_t``/``dt``/``t``/``t_step``/``n_iter``/``success``) chasing that near-zero regime
  all broke down with Newton's iteration count pegged at its cap, consistently right around
  :math:`\lambda t \approx 24\text{-}25` (:math:`t \approx 51` s at :math:`p_0=100`,
  :math:`t \approx 24.6` s at a since-abandoned :math:`p_0=10^{-4}` attempt) -- regardless of
  ``dt``/retry strategy or load magnitude, since :math:`\lambda t \approx 25` is exactly where
  pressure's *absolute* magnitude reaches the same ``1e-9`` scale the epsilon itself sits at, a
  genuine numerical-precision edge for this mesh/permeability, not a tuning artifact.
* **The actual fix: raise ``stagnation_plateau_factor`` for pressure specifically, leaving its
  ``sol_tol`` untouched.** ``PeriodicTimeIntegrator`` accepts ``stagnation_plateau_factor`` as
  either a single scalar (applied uniformly, the previous behavior) or a per-subsol sequence, one
  entry per ``problem.subsols`` -- exactly mirroring how ``sol_tol`` is itself already a per-subsol
  sequence. ``_STAGNATION_PLATEAU_FACTOR = [3.0, 150000.0]`` keeps displacement's own factor at the
  library default (``3.0``) and raises pressure's alone: with ``sol_tol[1] = 1e-6`` (unchanged) and
  ``dt_ini = 0.1``, the resulting threshold is
  :math:`150000 \times 10^{-6} / 0.1 = 1.5`, comfortably above :math:`\lambda \approx 0.48` (the
  same :math:`\sim 3\times` margin the since-abandoned ``sol_tol[1] = 0.05`` approach produced) --
  so the *ordinary* (non-near-zero) stagnation branch already catches pressure's constant relative
  rate directly, with no need to ever approach the near-zero regime, touch ``load_magnitude``,
  ``dt``, or ``min_dt``, *or* loosen Newton's own convergence precision for pressure.
* ``_DURATION_S = 30.0`` and ``_MIN_SIMU_SECONDS = 15.0``: with pressure's relative rate already
  comfortably below its (now looser) threshold from very shortly after the run starts (once the
  initial transient settles into the pure first-mode decay, well within a few multiples of
  :math:`1/\lambda \approx 2.1` s), the binding constraint on when the *whole system* first
  registers as stagnant is displacement, whose own relative rate genuinely decays to 0 and clears
  its ``sol_tol=1e-6``-derived threshold at very roughly :math:`t \gtrsim 20` s by the same
  first-mode estimate. ``_MIN_SIMU_SECONDS = 15.0`` sits below that estimate (so a
  slightly-earlier-than-estimated real crossing is not blocked by the floor); ``_DURATION_S = 30.0``
  stays comfortably inside the region every real ``.sta`` trace so far has shown converging cleanly
  (2-6 Newton iterations, well short of where any of the three real failures occurred, all at
  :math:`t \gtrsim 49` s), while leaving the accompanying test's own
  ``_EARLY_EXIT_CEILING_FRACTION = 0.85`` window (:math:`[15, 0.85 \times 30) = [15, 25.5)` s) real
  margin around the ~20 s estimate.
* ``_DT_INI = 0.1`` reuses ``main_one_steps.py``'s own already-proven-stable cadence for this exact
  problem *verbatim*, with no acceleration (no ``max_dt`` passed to :class:`fenicsoft.io.Step`
  below) and ``min_dt == dt_ini`` (no retry headroom needed) -- the simplest, most baseline-faithful
  configuration, safe now that the run never needs to approach the precision-limited regime at all.
* ``_N_ITER_MAX = 20`` (above ``main_one_steps.UserInputs``'s own default of ``10``) is kept as a
  cheap extra safety margin -- it costs nothing when unused (every real ``.sta`` trace so far shows
  substeps converging in well under 10 iterations throughout the region this configuration now
  stays inside).

``fenicsoft.io.Step.min_simu_seconds`` is a config-only field:
``dolfin_mech.problems.Problem.add_step`` (called inside ``initialise_problem``, borrowed
unmodified from ``main_one_steps.py``, which knows nothing about this feature) has no such
parameter, so it never reached the real ``dolfin_mech.core.step.Step`` objects that end up on
``problem.steps`` -- exactly as ``fenicsoft.io.Step``'s own docstring warns, this has to be copied
over manually, and an earlier revision of ``_build_problem`` never did. Without that copy,
``PeriodicTimeIntegrator.integrate()``'s own ``getattr(self.step, "min_simu_seconds", None)``
always read ``None``, so the plateau-exit gate never even opened. A real run at that earlier
revision (``sol_tol=[1e-6, 1e-6]``, ``stagnation_plateau_factor=[3.0, 150000.0]``) produced
byte-identical control/plateau ``.sta`` traces over all 300 substeps -- not a tuning miss, an
entirely dead code path -- and a follow-up diagnostic run (a subclass overriding
``_step_is_stagnant`` to print every substep's own ``delta_norm``/``scale_norm``/
``relative_rate``/``rate_threshold``, gated open from the very first substep via
``min_simu_seconds=1e-9``) printed nothing at all for either subsol, confirming
``_step_is_stagnant`` itself was simply never invoked. ``_build_problem`` now copies
``user_inputs.steps[0].min_simu_seconds`` onto ``problem.steps[0]`` explicitly, right after
``initialise_problem`` returns.
"""

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import dolfin
import dolfin_mech

from fenicsoft import io, materials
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

_STAGNATION_PLATEAU_FACTOR = [3.0, 150000.0]


def _build_problem(
	project_prefix: Path, min_simu_seconds: Optional[float]
) -> Tuple[dolfin_mech.problems.Problem, UserInputs, Any]:
	"""Build the same 1D consolidation problem as ``main_one_steps.py``, over one longer step.

	Args:
	    project_prefix (Path): Root output directory for this run. Callers pass a fresh, unique
	        directory (a ``tmp_path`` subdirectory) so the "with-plateau" and "control" runs, and
	        repeated test sessions, never share (and so never race on) the same mesh cache or
	        results files.
	    min_simu_seconds (Optional[float]): Forwarded to the single registered step's own
	        ``fenicsoft.io.Step.min_simu_seconds`` -- ``None`` reproduces the base
	        ``dolfin_mech.core.TimeIntegrator`` behavior exactly (integrate all the way to
	        ``t_fin``), matching this project's own opt-in convention (see ``fenicsoft.io.Step``'s
	        own docstring).

	Returns:
	    Tuple[dolfin_mech.problems.Problem, UserInputs, Any]: The fully assembled problem, ready
	        for ``dolfin_mech.core.NonlinearSolver``/``fenicsoft.io.PeriodicTimeIntegrator``; the
	        configuration used to build it; and the ``fenicsoft.io.SimulationPaths`` its outputs
	        are written under.
	"""
	user_inputs = UserInputs(
		project_prefix=project_prefix,
		sol_tol=_SOL_TOL,
		n_iter_max=_N_ITER_MAX,
		steps=[
			io.Step(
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
	"""Run the consolidation problem to completion (or an early plateau exit) and report both.

	Args:
	    project_prefix (Path): Unique output directory for this run (see :func:`_build_problem`).
	    min_simu_seconds (Optional[float]): See :func:`_build_problem`.

	Returns:
	    Tuple[bool, Optional[float]]: ``(success, final_t)``. ``success`` mirrors
	        ``PeriodicTimeIntegrator.integrate``'s own return value. ``final_t`` is the last
	        recorded simulated time, read back from the run's own QOI ``.dat`` file (``None`` if
	        that file was never produced, e.g. the run failed before its first converged
	        substep) -- letting the caller distinguish a natural end-of-step
	        (``final_t == duration``) from an early plateau exit (``final_t < duration``).
	"""
	problem, user_inputs, simulation_paths = _build_problem(project_prefix, min_simu_seconds)

	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": user_inputs.sol_tol, "n_iter_max": user_inputs.n_iter_max},
		relax_type="constant",
		write_iter=False,
	)

	integrator = io.PeriodicTimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.time_integrator_param,
		print_out=str(simulation_paths.outputs_base_name),  # type: ignore
		print_sta=str(simulation_paths.outputs_base_name),  # type: ignore
		write_qois=str(simulation_paths.results_base_name) + "-qois",  # type: ignore
		write_sol=str(simulation_paths.results_base_name),  # type: ignore
		stagnation_plateau_factor=_STAGNATION_PLATEAU_FACTOR,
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
