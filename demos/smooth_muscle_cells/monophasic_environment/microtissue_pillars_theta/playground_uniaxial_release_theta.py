r"""Stage B (theta variant, design draft): pillar release with monolithic fiber remodeling.

**Design draft -- see this folder's ``DESIGN.md`` for the full rationale.** Not yet
run against a real devcontainer -- verified only via ``ruff check``,
``ruff format --diff``, and ``py_compile``. Structural sibling of
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/playground_uniaxial_release.py``
(imported as ``base`` via ``stage_a.base`` below), replacing only the fiber-orientation
machinery, exactly as ``playground_biaxial_theta.py`` does for Stage A:

- ``base``'s known (non-subsol) ``dolfin.Function`` field ``problem.f0`` (seeded from
  Stage A's transferred fiber field) +
  ``fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`` QOI
  callback -> a genuine scalar DG0 subsol ``problem.theta_subsol`` (seeded from
  ``cut_to_core_theta.py``'s transferred ``theta`` checkpoint) +
  ``orientation_factory_methods_theta.ThetaRelaxation`` operator, registered the
  same way Stage A (theta variant) registers it.
- ``stage_a.build_materials`` -> ``stage_a.build_materials_theta``, called with the
  same ``activation_configs=[ActivePowerConfig.constant(k_step=0, ...)]`` override
  Stage B (non-theta) already passes, now also returning ``active_material``
  explicitly (see ``playground_biaxial_theta.build_materials_theta``'s own
  docstring for why that return was added back in for this Stage B variant's
  diagnostic QOI).

Everything else (three-script pipeline structure, why the mesh cut is a separate
serial script, the release mechanism via ``CORE``-submesh reload rather than
constraint deactivation, the single-continuous-load-step ``k_step=0`` convention for
the mechanical operators, the passive prestate argument) is inherited unchanged from
``base`` -- see that module's own docstring, sections 1-2, for the full rationale.

1. What changes for ``theta`` versus ``f0``
------------------------------------------------
``base``'s own module docstring (section 2) explains why transferring ``u_s`` alone
is *not* sufficient once fiber orientation is allowed to remodel: it is genuine
persistent state, not derivable from ``u_s`` alone. The same argument holds
identically for ``theta`` -- if anything more simply, since ``theta`` is a single
scalar DG0 value per cell rather than a 3-component unit-norm-constrained vector,
with no constraint to preserve across the transfer (see ``cut_to_core_theta.py``'s
own module docstring).

.. warning::
    **Activation gating not yet resolved** (see ``DESIGN.md``, section 6, and
    ``playground_biaxial_theta.set_weak_form_and_bcs``'s identical warning):
    ``ThetaRelaxation``'s ``activation`` argument is passed as a plain
    ``dolfin.Constant(1.0)`` below, same placeholder as Stage A. For Stage B this is
    less obviously wrong (activation *is* already at ``activation_fin`` from
    ``t=0`` here, unlike Stage A's ramp), but the exact UFL-compatible handle for
    reading the active material's own current activation level (rather than a
    hardcoded constant) is still unresolved and should be revisited together with
    Stage A's.
"""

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

_MONOPHASIC_DEMO_DIR = _DEMO_DIR.parent / "microtissue_pillars"
if str(_MONOPHASIC_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_MONOPHASIC_DEMO_DIR))

import playground_biaxial_theta as stage_a  # noqa: E402

import fenicsoft.materials.orientation_factory_methods_theta as theta_mod  # noqa: E402
import fenicsoft.operators.cell.rotation.theta_relaxation as theta_op  # noqa: E402

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(slots=True, frozen=True)
class UserInputs(stage_a.UserInputs):
	"""Configuration parameters for the Stage B (theta variant, core-only) simulation.

	Mirrors ``base.UserInputs`` (Stage B, non-theta)'s own re-declaration pattern:
	every field inherited unchanged from :class:`playground_biaxial_theta.UserInputs`
	(including ``theta_name``/``theta_family``/``theta_degree``/
	``checkpoint_theta_name`` -- Stage B uses the *same* names ``cut_to_core_theta.py``
	wrote its transferred checkpoint under) except the output naming and the
	step schedule below, which matches ``base.UserInputs.steps`` (Stage B,
	non-theta) exactly -- see that field's own docstring for the full manuscript
	quote and rationale.

	Attributes:
	    project_prefix (Path): Root directory for this variant's own outputs, kept
	        separate from ``base``'s ``outputs_uniaxial_release`` so the two
	        variants never overwrite each other's results.
	    stem_name (str): Base filename for this variant's own output files.
	    steps (Sequence[fenicsoft.io.Step]): Kept numerically in sync with
	        ``base.UserInputs.steps`` (Stage B, non-theta) **by hand** -- a 10 s
	        release transient (``init_dt=2``/``min_dt=0.5``) followed by a
	        uniaxial-hold step whose ``duration`` must match whatever debug/real
	        value is currently set in ``base.UserInputs.steps``'s own second
	        entry (see that field's docstring: currently a short
	        ``duration=1000.0`` debug value for fast local comparison runs, with
	        the manuscript-exact ``duration=86390.0`` -- 24 h total -- commented
	        out alongside it). This mirrors the base (non-theta) Stage B's own
	        ``steps`` field, which is itself an independent, hardcoded literal
	        (not a shared constant) -- there is no automatic mechanism
	        preventing the two from drifting apart again if one is edited
	        without the other; re-check this value against
	        ``base.UserInputs.steps`` whenever that file's debug parameters
	        change (this is exactly the drift the user caught and asked to have
	        fixed in this session).
	    qoi_max_alignment_potential_name (str): Name given to the diagnostic
	        direct-QOI probe reporting ``max(Q(theta))`` (the same invariant as
	        ``fenicsoft.materials.cell.active.aniso.law.Constitutive``'s own
	        ``inv4``) over the whole submesh, at the last *converged* step --
	        added to isolate a real ``Warning! Residual is NaN!`` crash (see
	        ``DESIGN.md``, section 14) that persisted even after ``law.py``'s own
	        ``inv4`` guard was fixed and after ``ThetaRelaxation``'s own
	        ``alignment_potential`` was floored below at ``1e-6``: neither guard
	        protects the *upper* end, so ``tau_eff = tau/sqrt(Q(theta))`` could
	        still blow up if ``Q(theta)`` grows very large at some element.
	        Diagnostic-only, not meant to feed any downstream analysis.
	    qoi_min_jacobian_name (str): Name given to the diagnostic direct-QOI
	        probe reporting ``min(J)`` (``J = det(F)``, ``problem.kinematics.J``)
	        over the whole submesh, at the last converged step -- the other live
	        candidate for the same crash: every material law here (the isochoric
	        Neo-Hookean's ``J**(-2/3)``, both the isochoric and volumetric laws'
	        ``C_inv``) is unguarded against ``J`` approaching or crossing 0 (a
	        near-degenerate/inverted element), and those expressions live in
	        ``dolfin_mech.kinematics.Kinematics``, not ``src/fenicsoft/``, so
	        they cannot be patched the same way ``inv4`` was. Diagnostic-only.
	    foi_alignment_potential_name (str): Name given to the diagnostic spatial
	        FOI exporting ``Q(theta)`` (see ``qoi_max_alignment_potential_name``
	        above) per element, at every converged step -- unlike the scalar QOI,
	        which only reports the whole-submesh max, this lets ParaView reveal
	        *where* the extremes sit, since a domain-wide max/min sampled only at
	        converged steps can be dominated by an element unrelated to whichever
	        one actually triggers the crash mid-iteration. Diagnostic-only.
	    foi_jacobian_name (str): Name given to the diagnostic spatial FOI
	        exporting ``J = det(F)`` per element, at every converged step --
	        same rationale as ``foi_alignment_potential_name``, for the other
	        live candidate (``qoi_min_jacobian_name``).
	"""

	project_prefix: Path = Path("./outputs_uniaxial_release_theta")
	stem_name: str = "microtissue_uniaxial_release_theta"
	qoi_max_alignment_potential_name: str = "max_alignment_potential"
	qoi_min_jacobian_name: str = "min_jacobian"
	foi_alignment_potential_name: str = "alignment_potential_field"
	foi_jacobian_name: str = "jacobian_field"
	steps: Sequence[io.Step] = field(
		default_factory=lambda: (
			io.Step(duration=10.0, init_dt=2.0, min_dt=0.5),  # step 0: release transient, 10 s
			# io.Step(duration=2.0, init_dt=2.0, min_dt=0.5),  # step 0: release transient, 10 s
			# step 1: uniaxial hold. duration=1000.0 matches base.UserInputs.steps's
			# own current debug value exactly (fast local f0-vs-theta comparison
			# run) -- NOT the manuscript-exact 86390 s (24 h) value, which is
			# commented out in base.UserInputs.steps's own docstring/field for the
			# same reason. Keep these two literals in sync by hand; see the
			# class docstring above.
			io.Step(duration=42000.0, init_dt=1000.0, min_dt=20.0),
			# io.Step(duration=1000.0, init_dt=100.0, min_dt=10.0),
			# io.Step(duration=100.0, init_dt=100.0, min_dt=10.0),
		)
	)


def initialise_problem(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	initial_displacement: dolfin.Function,
	initial_theta: dolfin.Function,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize Stage B's problem, seeding the displacement and ``theta`` subsols from Stage A.

	Mirrors ``base.initialise_problem`` (Stage B, non-theta) for the displacement
	subsol exactly (same ``VectorElement`` + ``problem.add_subsol(..., init_fun=...)``
	workaround for ``add_vector_subsol`` not forwarding ``init_fun`` -- see that
	function's own docstring/NB comment). The fiber field is where this variant
	differs: instead of attaching a *known* (non-subsol) ``problem.f0`` field,
	``theta`` is a genuine scalar subsol here too (matching Stage A's own
	monolithic design), seeded via ``problem.add_scalar_subsol(...,
	init_fun=initial_theta)`` -- the same ``init_fun``-accepting constructor Stage A
	(theta variant) already uses, and already confirmed (see
	``playground_biaxial_theta.initialise_problem``'s own NB comment) to accept
	``init_fun`` directly for scalar subsols, unlike the vector case.

	Args:
	    submesh (dolfin.Mesh): The ``CORE``-only submesh, as freshly reloaded by
	        :func:`fenicsoft.io.load_mesh_data` in :func:`main` -- a plain,
	        ordinarily-partitioned ``dolfin.Mesh`` (the actual ``SubMesh`` cut
	        happened earlier, in serial, inside ``cut_to_core_theta.py``).
	    sub_domains_mf (dolfin.MeshFunction): The submesh's projected domain tags.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    initial_displacement (dolfin.Function): Stage A's displacement field,
	        transferred onto the CORE submesh by ``cut_to_core_theta.py`` and
	        reloaded by :func:`main` via
	        :func:`fenicsoft.io.read_function_checkpoint`.
	    initial_theta (dolfin.Function): Stage A's (possibly remodeled) scalar
	        fiber-angle field, transferred onto the CORE submesh by
	        ``cut_to_core_theta.py`` and reloaded the same way. Used as
	        ``problem.theta_subsol``'s ``init_fun``, so Stage B's monolithic
	        remodeling continues Stage A's history instead of restarting from an
	        arbitrary orientation.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem with **two** subsols
	    (displacement, theta), both seeded from Stage A's transferred prestate, and
	    the known ``cell_fraction`` field rebuilt directly on ``submesh`` (see the
	    module docstring; a deterministic function of position, no state to carry).
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=submesh, define_facet_normals=True)
	problem.set_measures(domains=sub_domains_mf, boundaries=sub_boundaries_mf, points=None)

	# NB: see base.initialise_problem's identical NB comment -- add_vector_subsol
	# does not forward init_fun, so the VectorElement + generic add_subsol path is
	# used instead, reaching the same SubSol constructor add_scalar_subsol uses.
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

	problem.theta_subsol = problem.add_scalar_subsol(
		name=user_inputs.theta_name,
		family=user_inputs.theta_family,
		degree=user_inputs.theta_degree,
		init_fun=initial_theta,
	)

	# Persistent, never-mutated copy of Stage B's own starting theta (i.e. Stage
	# A's transferred, possibly-remodeled state) -- kept only for FOI comparison
	# within Stage B's own results file, mirroring base.initialise_problem's
	# identical problem.f0_initial snapshot (itself a copy of the *transferred*
	# fiber field, not Stage A's original random seed).
	problem.theta_initial = dolfin.Function(initial_theta.function_space())
	problem.theta_initial.assign(initial_theta)
	problem.theta_initial.rename(user_inputs.theta_initial_name, user_inputs.theta_initial_name)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)

	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	# Rebuilt directly on submesh -- deterministic function of position, no
	# transfer needed (see the module docstring / base's own module docstring
	# section 2). fenicsoft is left in fully-qualified form to reach the function
	# through stage_a.base, exactly mirroring how base's own Stage B calls it via
	# stage_a.build_cell_fraction_field (the non-theta stage_a *is* that module).
	problem.cell_fraction = stage_a.base.build_cell_fraction_field(submesh, user_inputs)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	sub_boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble the single-gel/single-pillar weak form, ``ThetaRelaxation``, and the release clamp.

	Mirrors ``base.set_weak_form_and_bcs`` (Stage B, non-theta) exactly for the
	``HyperElasticity`` operators, the ``PILLAR_BASE_CORE``-only Dirichlet clamp, and
	the ``k_step=0`` convention (see that function's own NB comment: ``k_step`` must
	be passed to both the operator constructor and ``problem.add_operator`` itself,
	or the time integrator never drives ``material.update_time`` on it). The fiber
	QOI callback (``RemodelTriggerStrain``) is replaced by a
	:class:`orientation_factory_methods_theta.ThetaRelaxation` operator, registered
	the same way Stage A (theta variant) registers it -- over the whole submesh
	(gel + pillar core markers), also at ``k_step=0``, so it keeps running for the
	full release simulation exactly like the mechanical operators do.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The problem with all material operators, the
	    monolithic ``ThetaRelaxation`` operator, the core-pillar-only Dirichlet
	    constraint, and diagnostic QOIs/FOIs registered.

	.. warning::
	    **Historical bug, fixed (same root cause as
	    ``playground_uniaxial_release.set_weak_form_and_bcs``'s own, already-fixed
	    bug -- see that function's identical warning).** This function still
	    hardcoded every ``HyperElasticity``/``ThetaRelaxation`` operator, the
	    constraint, and the ``activation_configs`` override at ``k_step=0`` even
	    after :attr:`UserInputs.steps` (theta variant) was synced to the
	    non-theta file's two-step schedule (release transient + hold). A real
	    devcontainer run confirmed the exact failure this predicts:
	    ``dolfin_mech.problems.Problem.set_variational_formulation(k_step=1)``
	    only sums operators registered under ``k_step=1``; since none were, at
	    the step-0 -> step-1 transition ``res_form`` fell back to the integer
	    ``0`` and ``dolfin.derivative(0, ...)`` raised
	    ``ufl_legacy.log.UFLException: Invalid argument type <class 'int'>.``.
	    Fixed the same way as the non-theta sibling: one operator/constraint
	    per actual ``step_idx`` in ``range(len(problem.steps))``, not a single
	    one hardcoded at ``k_step=0``.
	"""
	# Constant 100% activation across *both* steps, mirroring
	# base.set_weak_form_and_bcs (Stage B, non-theta) exactly: Stage B inherits
	# Stage A's already fully activated, converged state and continues under
	# continuous, unchanging contractile loading for the whole release
	# simulation. Overrides build_materials_theta's own default two-step
	# ramp/hold schedule with one constant entry per actual step index.
	gel_material, pillar_material, active_material = stage_a.build_materials_theta(
		problem,
		user_inputs,
		activation_configs=[
			# stage_a.ActivePowerConfig.ramp(
			# 	k_step=0, ini=user_inputs.activation_fin / 2, fin=user_inputs.activation_fin
			# ),
			# stage_a.ActivePowerConfig.constant(k_step=1, value=user_inputs.activation_fin),
			# cheat: non converging because of stiff interface around pillars. change to 12kPa artificially for phase 2.
			stage_a.ActivePowerConfig.constant(k_step=step_idx, value=1.6 * user_inputs.activation_fin / 2)
			for step_idx in range(len(problem.steps))
		],
	)

	# A fresh operator per step index is required, not redundant -- see this
	# function's own warning above and playground_uniaxial_release.py's
	# identical NB comment: dolfin_mech only includes an operator in a given
	# step's residual if it was registered under that step's own k_step.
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

	# Stage B ("BUMT" theta variant): only the CORE patch's own pillar row is
	# clamped, for every step -- see base.set_weak_form_and_bcs's identical
	# comment. Registered per step_idx for the same reason as the operators
	# above.
	for step_idx in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=sub_boundaries_mf,
			sub_domain_id=int(MicrotissuePillarsMarker.PILLAR_BASE_CORE),
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

	# Monolithic remodeling continues here, on top of Stage A's transferred
	# (possibly already remodeled) theta -- mirrors
	# playground_biaxial_theta.set_weak_form_and_bcs's identical wiring, now
	# also registered per step_idx for the same reason as the mechanical
	# operators above (an operator registered under only k_step=0 silently
	# drops out of every later step's residual, same bug as this function's
	# own warning describes).
	for step_idx in range(len(problem.steps)):
		for marker in (MicrotissuePillarsMarker.GEL_CORE, MicrotissuePillarsMarker.PILLAR_CORE):
			problem.add_operator(
				theta_op.ThetaRelaxation(
					theta=problem.theta_subsol.subfunc,
					theta_old=problem.theta_subsol.func_old,
					test=problem.theta_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=dolfin.Constant(1.0),  # TODO: see the module docstring's warning.
					dx=problem.dV(int(marker)),
				),
				k_step=step_idx,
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

	# Diagnostic-only probes (see DESIGN.md, section 14): isolating a real
	# `Warning! Residual is NaN!` crash that persisted even after both known
	# unguarded-sqrt candidates (ThetaRelaxation's own alignment_potential,
	# law.py's inv4) were floored/ruled out. Both remaining live candidates --
	# ThetaRelaxation's tau_eff having no *ceiling* on Q(theta), and every
	# material law's J-dependent terms (C_inv, J**(-2/3)) being unguarded
	# against J approaching/crossing 0 -- are reported here as the max/min over
	# the whole submesh, at the last converged step, via a fresh dolfin.project
	# onto problem.sfoi_fs (the same scalar space every other diagnostic FOI in
	# this function already uses) each time the QOI fires. `.func` (not
	# `.subfunc`/`.func_old`) is used for theta/displacement, matching the
	# no-lag fix already established for checkpoint_solution/qoi_disp_z above.
	def _max_alignment_potential(_: float) -> float:
		"""Direct-QOI probe: max of Q(theta) = f0(theta).C.f0(theta) over the whole submesh."""
		f0_expr = theta_mod.f0_from_theta(problem.theta_subsol.func)
		q_expr = dolfin.inner(dolfin.dot(problem.kinematics.C, f0_expr), f0_expr)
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

	# Spatial companions to the two scalar QOIs above (see DESIGN.md, section 14
	# -- the scalar max/min alone did not show an alarming trend at the last
	# converged step, which is consistent with the actual trigger being a single,
	# localized element that a whole-submesh max/min can miss if a different,
	# unrelated element happens to dominate the summary at every sampled step).
	# Exported as ordinary per-element (Cell Data) FOIs so ParaView can show
	# *where* Q(theta)/J sit, cross-referenced against the geometry (a pillar's
	# cylindrical-hole edge, the newly-freed cut boundary, etc.) rather than just
	# a single number per step.
	problem.add_foi(
		name=user_inputs.foi_alignment_potential_name,
		expr=dolfin.inner(
			dolfin.dot(problem.kinematics.C, theta_mod.f0_from_theta(problem.theta_subsol.subfunc)),
			theta_mod.f0_from_theta(problem.theta_subsol.subfunc),
		),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.foi_jacobian_name,
		expr=problem.kinematics.J,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	# .. warning:: Real-run fix, take 3 -- same root cause and same
	# progression as checkpoint_solution's bug (playground_biaxial_theta.py).
	# subsol.subfunc is a UFL split view (a ListTensor for the vector
	# displacement, with two subsols packed into one mixed dolfin_mech
	# solution space), not a standalone dolfin.Function --
	# .set_allow_extrapolation() is a genuine Function-only method. A real
	# devcontainer run confirmed the exact same failure mode here:
	# AttributeError: 'ListTensor' object has no attribute
	# 'set_allow_extrapolation'.
	#
	# Take 2 switched to displacement_subsol.func_old (a genuine, standalone
	# Function, already used as a weak-form coefficient elsewhere, so it
	# type-checks). That avoided the crash, but a direct comparison of this
	# run's own results file's "displacement" vs "displacement_old" FOI pair
	# (dolfin_mech's own per-subsol exports) proved func_old lags exactly one
	# converged step: at t=2, displacement_old's mean z matched t=0's
	# "current" value bit for bit; at t=4, it matched t=2's; and so on --
	# exactly mirroring the qoi_disp_z log itself, which showed the identical
	# value at t=0 and t=2 (the release ramp's first step) before it silently
	# "caught up" one step later. So func_old is wrong here too, not just for
	# the Stage A checkpoint.
	#
	# Take 3 (this one): use displacement_subsol.func instead --
	# dolfin_mech's own Problem.py builds this as a *third*, separate,
	# standalone dolfin.Function per subsol (distinct from both subfunc and
	# func_old; see set_solution_functions), and it is exactly what
	# dolfin_mech itself writes as the plain "displacement" FOI -- the one
	# the cross-check above confirmed tracks the *current* converged step
	# with no lag. Needs no new JIT compile (dolfin_mech already refreshes it
	# internally each step) and, unlike func_old, should report the release
	# ramp's actual current step rather than the previous one.
	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.func[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	# FOI exports for ParaView/post-processing, mirroring base.set_weak_form_and_bcs's
	# own FOI list (Stage B, non-theta) as closely as the theta design allows --
	# reusing base's own fiber_name/fiber_initial_name strings so the reconstructed
	# f0(theta) vector lands under the exact same FOI name the non-theta case uses
	# (see playground_biaxial_theta.set_weak_form_and_bcs's identical comment).
	problem.add_foi(
		name=user_inputs.theta_name, expr=problem.theta_subsol.subfunc, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_initial_name, expr=problem.theta_initial, fs=problem.sfoi_fs, update_type="project"
	)
	# Branch-collapsed, degrees-valued display angle + its cos(2*theta)/sin(2*theta)
	# companions -- see orientation_factory_methods_theta's module docstring,
	# section 4, and playground_biaxial_theta.set_weak_form_and_bcs's identical
	# comment for the full rationale. Added alongside the raw theta_name/
	# theta_initial_name FOIs above, not instead of them.
	problem.add_foi(
		name=user_inputs.theta_degrees_name,
		expr=theta_mod.wrapped_theta_degrees(problem.theta_subsol.subfunc),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.theta_initial_degrees_name,
		expr=theta_mod.wrapped_theta_degrees(problem.theta_initial),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.cos_2theta_name,
		expr=dolfin.cos(2.0 * problem.theta_subsol.subfunc),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.cos_2theta_initial_name,
		expr=dolfin.cos(2.0 * problem.theta_initial),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.sin_2theta_name,
		expr=dolfin.sin(2.0 * problem.theta_subsol.subfunc),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.sin_2theta_initial_name,
		expr=dolfin.sin(2.0 * problem.theta_initial),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.fiber_name,
		expr=theta_mod.f0_from_theta(problem.theta_subsol.subfunc),
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.fiber_initial_name,
		expr=theta_mod.f0_from_theta(problem.theta_initial),
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.cell_fraction_name, expr=problem.cell_fraction, fs=problem.sfoi_fs, update_type="project"
	)

	return problem


def load_core_submesh_and_prestate(
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function]:
	"""Load the CORE submesh and its transferred prestate, written by ``cut_to_core_theta.py``.

	Mirrors ``base.load_core_submesh_and_prestate`` (Stage B, non-theta) exactly,
	reading ``theta`` (a scalar ``FunctionSpace``) instead of ``f0`` (a
	``VectorFunctionSpace``). Reads exclusively through ordinary,
	already-parallel-safe dolfin XDMF I/O -- no ``dolfin.SubMesh``, gather map, or
	interpolation happens here or anywhere else in this script (see the module
	docstring / ``cut_to_core_theta.py``'s own module docstring).

	Args:
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage B's own output path
	        bundle; the CORE mesh and checkpoint files live under
	        ``simulation_paths.mesh_folder``, written there by
	        ``cut_to_core_theta.py``.
	    user_inputs (UserInputs): Stage B configuration (determines
	        ``stem_mesh_name``/checkpoint file stems -- must match what
	        ``cut_to_core_theta.py`` was run with).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function]: ``(submesh, sub_domains_mf,
	    sub_boundaries_mf, initial_displacement, initial_theta)``.

	Raises:
	    FileNotFoundError: If ``cut_to_core_theta.py`` has not been run yet (or
	        was pointed at a different ``project_prefix``), so the CORE mesh or
	        checkpoint files are missing.
	"""
	mesh_base_path = simulation_paths.mesh_folder / user_inputs.stem_mesh_name

	submesh, sub_domains_mf, sub_boundaries_mf, _ = fenicsoft.io.load_mesh_data(mesh_base_path)

	disp_space = dolfin.VectorFunctionSpace(submesh, user_inputs.displacement_family, user_inputs.displacement_degree)
	initial_displacement = dolfin.Function(disp_space)
	displacement_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf"
	if not displacement_checkpoint.exists():
		raise FileNotFoundError(
			f"CORE displacement checkpoint not found: {displacement_checkpoint}. Run cut_to_core_theta.py first."
		)
	fenicsoft.io.read_function_checkpoint(
		initial_displacement, displacement_checkpoint, name=user_inputs.displacement_name
	)

	theta_space = dolfin.FunctionSpace(submesh, user_inputs.theta_family, user_inputs.theta_degree)
	initial_theta = dolfin.Function(theta_space)
	theta_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_theta_name}.xdmf"
	if not theta_checkpoint.exists():
		raise FileNotFoundError(f"CORE theta checkpoint not found: {theta_checkpoint}. Run cut_to_core_theta.py first.")
	fenicsoft.io.read_function_checkpoint(initial_theta, theta_checkpoint, name=user_inputs.theta_name)
	initial_theta.rename(user_inputs.theta_name, user_inputs.theta_name)

	return submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Load the CORE submesh + transferred prestate and run Stage B (theta variant) to convergence.

	Does **not** run Stage A or the mesh cut itself (see the module docstring):
	run ``playground_biaxial_theta.py`` and then ``cut_to_core_theta.py`` first.

	Args:
	    user_inputs (UserInputs): Stage B configuration. Must describe the same
	        ``project_prefix``/mesh/checkpoint names ``cut_to_core_theta.py`` was
	        run with.

	Returns:
	    bool: True if Stage B's integration converged successfully.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta = load_core_submesh_and_prestate(
		simulation_paths, user_inputs
	)

	problem = initialise_problem(
		submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta, user_inputs
	)
	problem = set_weak_form_and_bcs(problem, sub_boundaries_mf, user_inputs)

	success = stage_a.base.solve_problem(problem, simulation_paths, user_inputs)
	assert success, "Stage B (uniaxial release, theta variant) integration failed. Aborting."

	if rank == 0:
		import logging

		logging.getLogger(__name__).info(
			"Stage B (BUMT theta variant, side patches released, core clamp only) simulation finished successfully."
		)

	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)
	sim_success = main()

	# Force quit since for large sims tends to get stuck deadlock for longer sims.
	# Needs this to come back to terminal -- mirrors base's own __main__ guard.
	import os

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		sys.exit(1)

	os._exit(0)
