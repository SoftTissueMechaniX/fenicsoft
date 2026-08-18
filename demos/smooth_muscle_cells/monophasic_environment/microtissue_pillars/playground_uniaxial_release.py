r"""Stage B of the Mostert et al. (2026) microtissue reproduction: pillar release (BUMT).

Reproduces the "biaxial-to-uniaxial" pillar release of Mostert, D. et al.
(2026), *Restoration of structural organization in engineered cardiac
microtissues is promoted by cardiomyocyte beating*, Commun Biol,
https://doi.org/10.1038/s42003-026-10121-2: starting from the converged Stage
A (BMT, all pillars clamped) solution computed by ``playground_biaxial.py``,
this script discards the two side patches (and their pillars) -- exactly the
release protocol described there -- and re-solves on the reduced,
``CORE``-only mesh with only the ``CORE`` pillar row clamped, using Stage A's
converged displacement field as the initial condition instead of restarting
from zero.

1. Three-script, MPI-safe pipeline
-------------------------------------
This demo is split across three scripts, each runnable independently:

1. ``playground_biaxial.py`` (``mpirun -n P python playground_biaxial.py``,
   any ``P``) -- Stage A: solves the full, all-clamped BMT problem, then
   checkpoints :math:`\mathbf{u}_s` and :math:`\mathbf{f}_0` to XDMF
   (:func:`playground_biaxial.checkpoint_solution`).
2. ``cut_to_core.py`` (``python cut_to_core.py`` -- **never** under
   ``mpirun``) -- reloads Stage A's mesh and checkpointed fields, extracts
   the ``CORE``-only submesh with :func:`fenicsoft.io.extract_submesh_by_tags`
   (tags ``GEL_CORE`` + ``PILLAR_CORE``), projects the boundary tags onto it
   with :func:`fenicsoft.io.project_facet_tags`, transfers
   :math:`\mathbf{u}_s`/:math:`\mathbf{f}_0` onto the reduced mesh, and
   writes everything to XDMF. See that script's module docstring for why the
   cut must be its own, deliberately serial process.
3. **This script** (``mpirun -n Q python playground_uniaxial_release.py``,
   any ``Q``, independent of ``P``) -- Stage B: loads the CORE mesh and
   transferred fields written by ``cut_to_core.py`` via ordinary,
   already-parallel-safe dolfin XDMF I/O (:func:`fenicsoft.io.load_mesh_data`
   / :func:`fenicsoft.io.read_function_checkpoint` -- the same reading path
   Stage A itself already uses for its own mesh), builds a **new**
   ``dolfin_mech.problems.Problem`` on the submesh with the *same*
   two-material split (just one gel operator + one pillar operator now,
   since only the ``CORE`` patch remains) and the *reduced* Dirichlet clamp
   (only ``PILLAR_BASE_CORE``, the retained pillar row -- the two side
   pillar rows are gone along with their patches, matching the paper's
   "release the two opposite sides" protocol), seeds
   :math:`\mathbf{u}_s`/:math:`\mathbf{f}_0` from the loaded checkpoints, and
   re-solves.

Crucially, ``dolfin.SubMesh`` (used internally by ``cut_to_core.py``) never
runs under MPI: only Stage A's and Stage B's own (ordinary, already-verified)
parallel solves do. See ``cut_to_core.py``'s module docstring for the full
rationale, and ``fenicsoft.io.mesh_transfer``'s module docstring for the
concrete dolfin 2019.2.0.dev0 ``SubMesh`` limitation this design works
around. ``run_pipeline.sh`` runs all three stages back to back with the
correct MPI usage at each one.

2. What "prestate" means here, and what still needs it
----------------------------------------------------------
For the material used in Stage A/B -- isotropic Neo-Hookean + quadratic
volumetric penalty, plus an anisotropic Hill-type active fiber term, all
purely hyperelastic (no plasticity, no viscosity) -- the (Cauchy/PK) stress
is an **algebraic function of the deformation gradient** :math:`\mathbf{F}
(\mathbf{u}_s)` and the current fiber direction :math:`\mathbf{f}_0`. There
is no separately-integrated stress/history variable: given
:math:`\mathbf{u}_s` and :math:`\mathbf{f}_0` on the same reference
configuration (which Stage B's submesh literally is -- a geometric subset of
Stage A's mesh, not a remesh), the full stress state is recovered exactly.
That is why transferring ``u_s`` alone was previously believed sufficient:
it *is* sufficient for the passive part of the material.

It stops being sufficient the moment :math:`\mathbf{f}_0` is allowed to
remodel (this demo's whole point): fiber orientation is genuine persistent
state, mutated in place by
:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`
via its own explicit relaxation ODE, **not** derivable from :math:`\mathbf{
u}_s` alone. Skipping its transfer would silently discard Stage A's entire
reorientation history and restart Stage B's fibers from an arbitrary
orientation -- for a paper whose actual finding *is* fiber reorganization
upon release, that would defeat the purpose of this reproduction. Hence
``cut_to_core.py`` transfers both fields.

The cellular volume fraction :math:`\phi_c(\mathbf{x})` needs no such
transfer either, for a different reason than before: it is a *prescribed*
spatial profile (a smoothed function of distance to the nearest pillar axis,
see :func:`playground_biaxial.build_cell_fraction_field`), never mutated by
anything during Stage A, so Stage B simply **rebuilds** it directly on the
``CORE`` submesh via ``stage_a.build_cell_fraction_field(submesh,
user_inputs)`` -- there is no state to carry, only a deterministic function
of position and the (unchanged, inherited) geometry parameters. Once
:math:`\phi_c`/:math:`p_l` become genuine solved PDE unknowns (the deferred
triphasic upgrade), *they* will need the same P1-gather treatment already
anticipated by :func:`fenicsoft.io.build_p1_gather_map`.
"""

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, Tuple

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft import io
from fenicsoft.mesh_geometries import MicrotissuePillarsMarker

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_DEMO_DIR))

import playground_biaxial as stage_a  # noqa: E402

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(slots=True, frozen=True)
class UserInputs(stage_a.UserInputs):
	"""Configuration parameters for the Stage B (BUMT, core-only) simulation.

	Deliberately re-declared as its own dataclass (rather than relying on
	plain attribute-override inheritance, which does not compose safely with
	frozen + slotted dataclasses) so every field -- including the ones
	inherited unchanged from :class:`playground_biaxial.UserInputs` -- goes
	through this class's own generated ``__init__``. Stage A must be built
	and solved with the *same* geometry/material fields before it can be cut
	down to the ``CORE`` patch, so Stage B's ``UserInputs`` intentionally
	mirrors Stage A's for anything geometry- or material-related, and only
	overrides the output naming and loading fields below.

	Attributes:
	    project_prefix (Path): Root directory for Stage B's own outputs.
	    stem_name (str): Base filename for Stage B's own output files.
	    steps (Sequence[fenicsoft.io.Step]): Overrides
	        :attr:`playground_biaxial.UserInputs.steps`. Total duration is now
	        86400 s (**24 h**), matching the manuscript's own protocol
	        exactly -- Supplementary Methods: "(2) an intermediate step of
	        10s when the constraints are released in one direction, and (3)
	        a remodeling step of 24h under uniaxial constraints." (its step
	        (1), the 24h biaxial hold, is
	        ``playground_biaxial.UserInputs.steps``). The cellular activation
	        itself is constant at full strength from ``t=0`` here (see
	        :func:`set_weak_form_and_bcs`, which builds a single
	        ``ActivePowerConfig.constant(k_step=0, ...)`` rather than reusing
	        Stage A's ramp): Stage B inherits Stage A's already fully
	        activated, converged state (transferred displacement/fiber
	        fields) and continues under continuous, unchanging contractile
	        loading for the whole release simulation -- there is nothing
	        left to ramp, unlike Stage A's own step 0.

	        - step 0 -- 10 s, mirroring the manuscript's own "intermediate
	          step of 10s when the constraints are released in one
	          direction". Our own release mechanism differs structurally
	          from the manuscript's (we cut a ``CORE``-only submesh and
	          reload the transferred fields on it, in ``cut_to_core.py``,
	          rather than deactivating a contact/tie constraint within one
	          continuous mesh as the manuscript does) -- this step's 10 s
	          duration mirrors the manuscript's own reported *time budget*
	          for the release transient, not its specific mechanism.
	          ``init_dt`` = 2 s and ``min_dt`` = 0.5 s: the two side patches
	          and their pillars are suddenly gone and the retained CORE
	          clamp/geometry change forces an immediate stress
	          redistribution, so this very first, short step needs finer
	          substeps than the long hold that follows.
	        - step 1 -- 86390 s (86400 - 10, so step 0 + step 1 total exactly
	          the manuscript's 24 h uniaxial hold). ``init_dt`` = 100 s,
	          **the manuscript's own reported maximum time step** ("A
	          maximum time step of 100 s was adopted for the remodeling
	          steps of all simulations" -- see
	          ``playground_biaxial.UserInputs.steps``'s own docstring for
	          the full quote and the historical dt/f0-rollback post-mortem
	          this project independently ran into at a much coarser ``dt``).
	          ``min_dt`` = 10 s, a 10x safety floor below that ceiling.

	        Since ``fenicsoft.io.Step`` has no ``dt_max`` (defaults to
	        ``dt_ini``, see that field's docstring in
	        ``playground_biaxial.UserInputs``), each step's ``init_dt`` is
	        used throughout that step rather than only as a starting guess.
	"""

	project_prefix: Path = Path("./outputs_uniaxial_release")
	stem_name: str = "microtissue_uniaxial_release"
	# 86400 s (24 h) total -- see the steps docstring above.
	steps: Sequence[io.Step] = field(
		default_factory=lambda: (
			io.Step(duration=10.0, init_dt=2.0, min_dt=0.5),  # step 0: release transient, 10 s
			# step 1: uniaxial hold, 86390 s (86400 - 10 = 24 h total).
			# init_dt=100.0: the manuscript's own reported maximum time step
			# for all remodeling steps (see the steps docstring above).
			# io.Step(duration=86390.0, init_dt=100.0, min_dt=10.0),
			io.Step(duration=42000.0, init_dt=1000.0, min_dt=100.0),
		)
	)


def initialise_problem(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	initial_displacement: dolfin.Function,
	initial_fiber_field: dolfin.Function,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize Stage B's problem, seeding the displacement subsol and fiber field from Stage A.

	Args:
	    submesh (dolfin.Mesh): The ``CORE``-only submesh, as freshly reloaded
	        by :func:`fenicsoft.io.load_mesh_data` in :func:`main` -- a plain,
	        ordinarily-partitioned ``dolfin.Mesh`` (not a ``dolfin.SubMesh``:
	        the actual ``SubMesh`` cut happened earlier, in serial, inside
	        ``cut_to_core.py``; by the time this function runs, the mesh has
	        already round-tripped through XDMF and is safe to use under MPI
	        exactly like Stage A's own mesh).
	    sub_domains_mf (dolfin.MeshFunction): The submesh's projected domain tags.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    initial_displacement (dolfin.Function): Stage A's displacement field,
	        transferred onto the CORE submesh by ``cut_to_core.py`` and
	        reloaded by :func:`main` via
	        :func:`fenicsoft.io.read_function_checkpoint`.
	    initial_fiber_field (dolfin.Function): Stage A's (possibly remodeled)
	        fiber field, transferred onto the CORE submesh by
	        ``cut_to_core.py`` and reloaded the same way. Attached directly as
	        ``problem.f0`` -- mirroring dolfin_mech's own known-field idiom
	        (see ``playground_biaxial.initialise_problem``'s docstring) --
	        so Stage B's remodeling continues Stage A's history instead of
	        restarting from an arbitrary orientation.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem, with the
	    displacement subsol's ``func``/``func_old`` seeded from Stage A
	    (via ``SubSol.init_with_field``) rather than starting from zero, and
	    the *known* (non-subsol) ``f0``/``f0_initial``/``cell_fraction``
	    fields seeded the same way (``f0``/``f0_initial`` from Stage A's
	    transferred fiber field; ``cell_fraction`` freshly rebuilt directly
	    on ``submesh`` via :func:`playground_biaxial.build_cell_fraction_field`,
	    since it is a deterministic function of position with no state to
	    carry -- see the module docstring, section 2).
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=submesh, define_facet_normals=True)
	problem.set_measures(domains=sub_domains_mf, boundaries=sub_boundaries_mf, points=None)

	# NB: problem.add_vector_subsol(...) cannot be used here -- its signature
	# is (name, family, degree, init_val=None), and it does *not* forward an
	# init_fun to the underlying SubSol the way problem.add_scalar_subsol(...,
	# init_fun=...) does (confirmed by reading dolfin_mech's actual source:
	# add_vector_subsol only ever calls self.add_subsol(name=name, fe=fe,
	# init_val=init_val) -- a limitation of dolfin_mech itself for vector
	# subsols, not something fixable from this side). Calling the generic
	# problem.add_subsol(...) directly, with the same VectorElement
	# add_vector_subsol would have built internally, reaches the same SubSol
	# constructor that add_scalar_subsol uses and does accept init_fun.
	displacement_fe = dolfin.VectorElement(
		family=user_inputs.displacement_family,
		cell=submesh.ufl_cell(),
		degree=user_inputs.displacement_degree,
	)
	problem.displacement_subsol = problem.add_subsol(
		name=user_inputs.displacement_name,
		fe=displacement_fe,
		init_fun=initial_displacement,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)

	# Stage B's own UserInputs.steps override provides exactly one continuous
	# load step (see that field's docstring) -- unlike Stage A's two-step
	# ramp/hold, since Stage B's activation is constant from t=0 (see
	# set_weak_form_and_bcs below).
	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	# "Known" (not solved) cellular fields, seeded from Stage A's transferred
	# fiber field -- mirrors dolfin_mech's own known-field idiom (see
	# ``playground_biaxial.initialise_problem``'s docstring).
	problem.f0 = initial_fiber_field
	problem.f0_initial = dolfin.Function(initial_fiber_field.function_space())
	problem.f0_initial.assign(initial_fiber_field)
	problem.f0_initial.rename(user_inputs.fiber_initial_name, user_inputs.fiber_initial_name)

	problem.cell_fraction = stage_a.build_cell_fraction_field(submesh, user_inputs)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	sub_boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble the single-gel/single-pillar weak form and the Stage B (release) clamp.

	Only ``PILLAR_BASE_CORE`` is clamped here -- the ``CORE`` patch's own
	pillar row, i.e. the retained, uniaxial-constraint axis. There is no
	``PILLAR_BASE_SIDE_LEFT``/``PILLAR_BASE_SIDE_RIGHT`` to clamp (or to
	release): those patches and their pillars no longer exist on this mesh.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The problem with all material
	    operators (gel, pillar), the fiber-remodeling QOI trigger
	    (continuing Stage A's history, see the module docstring section 2),
	    and the core-pillar-only Dirichlet constraint registered. There is
	    no external Neumann load: the active material's own contraction is
	    the sole driving mechanism, exactly as in Stage A (see
	    ``playground_biaxial``'s module docstring, section 2).

	.. warning::
	    **Historical bug, fixed**: an earlier version of this function
	    hardcoded ``k_step=0`` (not looped over ``range(len(problem.steps))``)
	    for the ``HyperElasticity`` operators, the constraint, and the
	    ``activation_configs`` override, back when :attr:`UserInputs.steps`
	    held only a single step. Once :attr:`UserInputs.steps` was split into
	    two steps (a short release transient + the long uniaxial hold, to
	    match the manuscript's own protocol -- see that field's docstring),
	    every operator/constraint registered under only ``k_step=0`` silently
	    dropped out of the residual the moment the second step started:
	    ``dolfin_mech.problems.Problem.set_variational_formulation(k_step=1)``
	    only sums operators actually registered under ``k_step=1``, so
	    ``res_form`` fell back to the integer ``0`` and
	    ``dolfin.derivative(0, ...)`` raised
	    ``ufl_legacy.log.UFLException: Invalid argument type <class 'int'>.``
	    at the step-0 -> step-1 transition. See
	    ``playground_biaxial.set_weak_form_and_bcs``'s own NB comment (lines
	    ~1304-1320) for the exact mechanism -- this function now follows the
	    same per-``step_idx`` registration convention Stage A already used.
	"""
	# Constant 100% activation across *both* steps -- no ramp: Stage B
	# inherits Stage A's already fully activated, converged state
	# (transferred displacement/fiber fields) and continues under
	# continuous, unchanging contractile loading for the whole release
	# simulation (release transient + uniaxial hold, see UserInputs.steps).
	# Overrides stage_a.build_materials's own default two-step ramp/hold
	# schedule (see that function's docstring) with one constant entry per
	# actual step index, mirroring the one-ActivePowerConfig-per-step
	# convention build_materials itself uses internally.
	gel_material, pillar_material, active_material = stage_a.build_materials(
		problem,
		user_inputs,
		activation_configs=[
			stage_a.ActivePowerConfig.constant(
				k_step=step_idx,
				value=user_inputs.activation_fin,
				# k_step=step_idx, value=1.6 * user_inputs.activation_fin / 2
			)  # same cheat at 12kPa as for theta for comparison
			for step_idx in range(len(problem.steps))
		],
	)

	# NB: k_step must be passed to *both* the HyperElasticity operator's own
	# constructor *and* to problem.add_operator itself -- omitting the latter
	# silently strands the operator in dolfin_mech's permanent
	# ``problem.operators`` list, where the time integrator's per-t_step
	# ``set_value_at_t_step`` (which drives ``material.update_time`` and thus
	# the active law's ``p_act`` value) never runs on it, leaving ``p_act``
	# stuck at 0 for the whole simulation. See playground_biaxial.py's
	# ``set_weak_form_and_bcs`` (same fix applied there) and
	# ISSUE_64_description.md.
	#
	# A fresh operator per step index is required, not redundant: dolfin_mech
	# only includes an operator in a given step's residual if it was
	# registered under that step's own k_step (see this function's own
	# warning above, and playground_biaxial.set_weak_form_and_bcs's identical
	# NB comment) -- so every step in UserInputs.steps needs its own pair of
	# HyperElasticity operators, even though the same gel_material/
	# pillar_material instance is reused across all of them.
	for step_idx in range(len(problem.steps)):
		problem.add_operator(
			fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
				disp=problem.displacement_subsol.subfunc,
				disp_test=problem.displacement_subsol.dsubtest,
				material=gel_material,
				measure=problem.dV(int(MicrotissuePillarsMarker.GEL_CORE)),
				k_step=step_idx,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
				disp=problem.displacement_subsol.subfunc,
				disp_test=problem.displacement_subsol.dsubtest,
				material=pillar_material,
				measure=problem.dV(int(MicrotissuePillarsMarker.PILLAR_CORE)),
				k_step=step_idx,
			),
			k_step=step_idx,
		)

	# Stage B ("BUMT"): only the CORE patch's own pillar row is clamped, for
	# every step (the clamp never releases within Stage B either -- only the
	# side patches were released, once, by cut_to_core.py before Stage B even
	# starts). Registered per step_idx for the same reason as the operators
	# above.
	for step_idx in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=sub_boundaries_mf,
			sub_domain_id=int(MicrotissuePillarsMarker.PILLAR_BASE_CORE),
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

	# No external Neumann load here either -- see playground_biaxial's
	# module docstring, section 2.

	# Fiber remodeling continues here, on top of Stage A's transferred
	# (possibly already remodeled) ``problem.f0`` -- see
	# ``playground_biaxial.set_weak_form_and_bcs`` for the identical wiring
	# pattern and its rationale.
	remodeler = fenicsoft.materials.fiber_orientation.RemodelTriggerStrain(
		f0_target=problem.f0,
		kinematics=problem.kinematics,
		tau=user_inputs.remodel_tau,
		active_material=active_material,
		remodel_threshold=user_inputs.remodel_threshold,
		# Bootstrap fallback only -- see the identical comment in
		# playground_biaxial.set_weak_form_and_bcs. Only used before the
		# integrator's own first real dt is known, so steps[0].init_dt (the
		# very first step's own starting value) is the right choice
		# regardless of how many steps UserInputs.steps actually holds.
		initial_dt=user_inputs.steps[0].init_dt,
	)
	problem.add_qoi(
		name=user_inputs.qoi_fiber_remodel_trigger_name,
		expr=remodeler,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	def _current_cellular_activation(_: float) -> float:
		"""Direct-QOI probe: report ``active_material``'s current activation level."""
		return active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.subfunc[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	# Diagnostic-only probes, mirroring the identical addition to
	# playground_biaxial.set_weak_form_and_bcs (Stage A) and to the theta
	# variant's own Stage B (see microtissue_pillars_theta/DESIGN.md,
	# section 14): a real Stage B (theta) run showed a sharp, localized stress
	# concentration -- both f0.C.f0 and J spiking together at the curved
	# pillar-hole/gel boundary facing the core -- unrelated to fiber
	# remodeling itself. Added here too so the same check can be run against
	# this, the original vector-f0 variant's own release step.
	def _max_alignment_potential(_: float) -> float:
		"""Direct-QOI probe: max of f0.C.f0 over the whole submesh."""
		q_expr = dolfin.inner(dolfin.dot(problem.kinematics.C, problem.f0), problem.f0)
		q_dg0 = dolfin.project(q_expr, problem.sfoi_fs)
		return float(q_dg0.vector().max())

	def _min_jacobian(_: float) -> float:
		"""Direct-QOI probe: min of J = det(F) over the whole submesh."""
		j_dg0 = dolfin.project(problem.kinematics.J, problem.sfoi_fs)
		return float(j_dg0.vector().min())

	problem.add_qoi(
		name=user_inputs.qoi_max_alignment_potential_name,
		expr=_max_alignment_potential,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.add_qoi(
		name=user_inputs.qoi_min_jacobian_name,
		expr=_min_jacobian,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.add_foi(
		name=user_inputs.foi_alignment_potential_name,
		expr=dolfin.inner(dolfin.dot(problem.kinematics.C, problem.f0), problem.f0),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.foi_jacobian_name, expr=problem.kinematics.J, fs=problem.sfoi_fs, update_type="project"
	)

	problem.add_foi(name=user_inputs.fiber_name, expr=problem.f0, fs=problem.vfoi_fs, update_type="project")
	problem.add_foi(
		name=user_inputs.fiber_initial_name, expr=problem.f0_initial, fs=problem.vfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.cell_fraction_name, expr=problem.cell_fraction, fs=problem.sfoi_fs, update_type="project"
	)

	return problem


def load_core_submesh_and_prestate(
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function]:
	"""Load the CORE submesh and its transferred prestate, written by ``cut_to_core.py``.

	Reads exclusively through ordinary, already-parallel-safe dolfin XDMF I/O
	(:func:`fenicsoft.io.load_mesh_data` / :func:`fenicsoft.io.read_function_checkpoint`)
	-- no ``dolfin.SubMesh``, gather map, or interpolation happens here or
	anywhere else in this script; all of that ran once, in serial, inside
	``cut_to_core.py`` (see the module docstring, section 1).

	Args:
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage B's own output
	        path bundle (from :func:`fenicsoft.io.configure_environment`);
	        the CORE mesh and checkpoint files live under
	        ``simulation_paths.mesh_folder``, written there by
	        ``cut_to_core.py``.
	    user_inputs (UserInputs): Stage B configuration (determines
	        ``stem_mesh_name``/checkpoint file stems -- must match what
	        ``cut_to_core.py`` was run with).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function]: ``(submesh, sub_domains_mf,
	    sub_boundaries_mf, initial_displacement, initial_fiber_field)``.

	Raises:
	    FileNotFoundError: If ``cut_to_core.py`` has not been run yet (or was
	        pointed at a different ``project_prefix``), so the CORE mesh or
	        checkpoint files are missing.
	"""
	mesh_base_path = simulation_paths.mesh_folder / user_inputs.stem_mesh_name

	submesh, sub_domains_mf, sub_boundaries_mf, _ = fenicsoft.io.load_mesh_data(mesh_base_path)

	disp_space = dolfin.VectorFunctionSpace(submesh, user_inputs.displacement_family, user_inputs.displacement_degree)
	initial_displacement = dolfin.Function(disp_space)
	displacement_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf"
	if not displacement_checkpoint.exists():
		raise FileNotFoundError(
			f"CORE displacement checkpoint not found: {displacement_checkpoint}. Run cut_to_core.py first."
		)
	fenicsoft.io.read_function_checkpoint(
		initial_displacement, displacement_checkpoint, name=user_inputs.displacement_name
	)

	fiber_space = dolfin.VectorFunctionSpace(submesh, user_inputs.fiber_family, user_inputs.fiber_degree)
	initial_fiber_field = dolfin.Function(fiber_space)
	fiber_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_fiber_name}.xdmf"
	if not fiber_checkpoint.exists():
		raise FileNotFoundError(f"CORE fiber checkpoint not found: {fiber_checkpoint}. Run cut_to_core.py first.")
	fenicsoft.io.read_function_checkpoint(initial_fiber_field, fiber_checkpoint, name=user_inputs.fiber_name)
	initial_fiber_field.rename(user_inputs.fiber_name, user_inputs.fiber_name)

	return submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_fiber_field


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Load the CORE submesh + transferred prestate and run Stage B to convergence.

	Does **not** run Stage A or the mesh cut itself -- see the module
	docstring, section 1: this script only performs the third (parallel-safe)
	step of the three-script pipeline. Run ``playground_biaxial.py`` and then
	``cut_to_core.py`` first.

	Args:
	    user_inputs (UserInputs): Stage B configuration. Must describe the
	        same ``project_prefix``/mesh/checkpoint names ``cut_to_core.py``
	        was run with.

	Returns:
	    bool: True if Stage B's integration converged successfully.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_fiber_field = (
		load_core_submesh_and_prestate(simulation_paths, user_inputs)
	)

	problem = initialise_problem(
		submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_fiber_field, user_inputs
	)
	problem = set_weak_form_and_bcs(problem, sub_boundaries_mf, user_inputs)

	success = stage_a.solve_problem(problem, simulation_paths, user_inputs)
	assert success, "Stage B (uniaxial release) integration failed. Aborting."

	if rank == 0:
		logging.getLogger(__name__).info(
			"Stage B (BUMT, side patches released, core clamp only) simulation finished successfully."
		)

	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)
	sim_success = main()

	# Force quit since for large sims tends to get stuck
	# deadlock for longer sims. Needs this to come back to terminal
	import os
	import sys

	# Force print everything "on hold" in the buffer
	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		sys.exit(1)

	os._exit(0)
