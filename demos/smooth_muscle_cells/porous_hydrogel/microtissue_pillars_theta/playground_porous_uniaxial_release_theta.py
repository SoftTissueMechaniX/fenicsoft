r"""Theta variant of the porous microtissue Stage B (BUMT, core-only, poroelastic + monolithic remodeling).

**Design draft, built proactively ahead of a real devcontainer run** -- see
this folder's ``DESIGN.md`` for the full rationale, and every real-run bug
already found and fixed against the *monophasic* theta sibling's own Stage B
(``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars_theta/playground_uniaxial_release_theta.py``)
and against this same folder's own Stage A (``playground_biaxial_theta.py``),
all applied here from the start:

- ``subsol.func`` (never ``subfunc``/``func_old``) for every
  ``.set_allow_extrapolation()``/point-QOI extraction -- see
  ``playground_biaxial_theta.checkpoint_solution``'s own warning for the full
  three-take empirical history.
- Every ``HyperElasticity``/poro/``ThetaRelaxation`` operator, and every
  constraint, registered **per actual** ``step_idx`` in
  ``range(len(problem.steps))``, never hardcoded at a single ``k_step=0`` --
  see ``playground_uniaxial_release_theta.py`` (monophasic sibling)'s own
  warning for the exact real-run failure this prevents
  (``ufl_legacy.log.UFLException: Invalid argument type <class 'int'>`` once a
  second step exists but an operator was only ever registered under
  ``k_step=0``). This variant's own :attr:`UserInputs.steps` currently has
  **one** entry (matching the porous non-theta Stage B, see that class's own
  docstring), so the loop is a no-op today -- kept anyway so this file is
  already safe if the schedule is ever split into more than one step, exactly
  the drift that caused the monophasic sibling's real bug.
- ``sol_tol`` sized for **four** subsols (displacement, ``p_l``, ``Phi_c``,
  ``theta``), inherited unchanged from
  :class:`playground_biaxial_theta.UserInputs`.

This is a structural sibling of
``demos/smooth_muscle_cells/porous_hydrogel/microtissue_pillars/playground_uniaxial_release.py``
(imported as ``stage_a.base`` below, via ``playground_biaxial_theta``'s own
``base`` re-export), replacing only the fiber-orientation machinery -- the
exact same substitution ``playground_biaxial_theta.py`` makes for Stage A:

- ``stage_a.base``'s known (non-subsol) ``dolfin.Function`` field
  ``problem.f0`` (seeded from Stage A's transferred fiber field) +
  ``fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`` QOI
  callback -> a genuine scalar DG0 subsol ``problem.theta_subsol`` (seeded
  from ``cut_to_core_theta.py``'s transferred ``theta`` checkpoint) +
  ``orientation_factory_methods_theta.ThetaRelaxation`` operator, registered
  over both retained ``CORE`` volume markers.
- ``stage_a.build_materials_theta`` (this folder's own Stage A helper,
  reused directly) replaces ``stage_a.base.build_materials``, called with the
  same ``activation_configs=[ActivePowerConfig.constant(..., value=activation_fin)]``
  override the non-theta Stage B already passes.

Everything else -- the three-script pipeline structure, why the mesh cut is a
separate serial script, the poroelastic domain restriction (measure-restricted
operators, no ``multiphenics``), the ``CORE``-only pillar clamp, the
newly-cut gel face's :math:`p_l = 0` free-surface extension, the
pointwise :math:`p_l = \Phi_c = 0` pillar-interior pins, constant
full-strength activation from ``t = 0`` -- is inherited unchanged from
``stage_a.base`` -- see that module's own docstring, sections 1-2, for the
full poroelastic rationale, not repeated here.

.. warning::
    **Design draft -- not yet run against a real devcontainer.** Verified
    only via ``ruff check``, ``ruff format --diff``, and ``py_compile`` (no
    ``dolfin``/``dolfin_mech`` available in the sandbox this was authored
    in). Expect a first real run to surface issues even with every known fix
    pre-applied -- per this whole issue's established workflow, diagnose from
    the real traceback rather than guessing further ahead of time.

.. warning::
    **Activation gating not yet resolved** (same open question as both theta
    siblings' own Stage A/B, see ``DESIGN.md``, section 6):
    ``ThetaRelaxation``'s ``activation`` argument is passed as a plain
    ``dolfin.Constant(1.0)`` below, not the active material's own
    time-varying activation level. Less obviously wrong here than during a
    ramp (activation is already at ``activation_fin`` from ``t=0``), but
    still an unresolved placeholder -- revisit together with the other two
    identical TODOs.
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

import playground_porous_biaxial_theta as stage_a  # noqa: E402

import fenicsoft.materials.orientation_factory_methods_theta as theta_mod  # noqa: E402
import fenicsoft.operators.cell.rotation.theta_relaxation as theta_op  # noqa: E402

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(slots=True, frozen=True)
class UserInputs(stage_a.UserInputs):
	"""Configuration parameters for the porous Stage B (theta variant, core-only) simulation.

	Mirrors ``stage_a.base.UserInputs`` (Stage B, non-theta)'s own
	re-declaration pattern: every field inherited unchanged from
	:class:`playground_biaxial_theta.UserInputs` (including
	``theta_name``/``theta_family``/``theta_degree``/``checkpoint_theta_name``
	-- Stage B uses the *same* names ``cut_to_core_theta.py`` wrote its
	transferred checkpoint under, and the same four-entry ``sol_tol``) except
	the output naming and the step schedule below, which matches
	``stage_a.base.UserInputs.steps`` (Stage B, non-theta) exactly: a single,
	continuous 7200 s (2 h) load step, not Stage A's two-step ramp/hold.

	Attributes:
	    project_prefix (Path): Root directory for this variant's own outputs,
	        kept separate from ``stage_a.base``'s
	        ``outputs_uniaxial_release_porous`` so the two variants never
	        overwrite each other's results.
	    stem_name (str): Base filename for this variant's own output files.
	    steps (Sequence[fenicsoft.io.Step]): A single continuous 7200 s (2 h)
	        load step -- identical duration/``init_dt``/``min_dt`` to
	        ``stage_a.base.UserInputs.steps``'s own single entry (cellular
	        activation is constant at full strength from ``t=0`` here, see
	        :func:`set_weak_form_and_bcs`). Kept as an independent, hardcoded
	        literal (not a shared constant), mirroring the established
	        convention across every sibling Stage B in this repository --
	        re-check this value against ``stage_a.base.UserInputs.steps``
	        whenever that file's own value changes.
	"""

	project_prefix: Path = Path("./outputs_uniaxial_release_porous_theta")
	stem_name: str = "microtissue_uniaxial_release_porous_theta"
	# 7200 s (2 h) -- matches stage_a.base.UserInputs.steps's own single entry.
	steps: Sequence[io.Step] = field(default_factory=lambda: (io.Step(duration=7200.0, init_dt=60.0, min_dt=10.0),))


def initialise_problem(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	initial_displacement: dolfin.Function,
	initial_pressure: dolfin.Function,
	initial_cell_fraction: dolfin.Function,
	initial_theta: dolfin.Function,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize Stage B's poromechanical problem, seeding all four subsols from Stage A.

	Mirrors ``stage_a.base.initialise_problem`` (Stage B, non-theta) for the
	displacement/``p_l``/``Phi_c`` subsols exactly (same ``VectorElement`` +
	``problem.add_subsol(..., init_fun=...)`` workaround for
	``add_vector_subsol`` not forwarding ``init_fun`` -- see that function's
	own NB comment). The fiber field is where this variant differs: instead
	of attaching a *known* (non-subsol) ``problem.f0`` field, ``theta`` is a
	genuine scalar subsol here too (matching Stage A's own monolithic
	design), seeded via ``problem.add_scalar_subsol(..., init_fun=initial_theta)``.

	Args:
	    submesh (dolfin.Mesh): The ``CORE``-only submesh, as freshly reloaded
	        by :func:`fenicsoft.io.load_mesh_data` in :func:`main` -- a plain,
	        ordinarily-partitioned ``dolfin.Mesh`` (the actual ``SubMesh`` cut
	        happened earlier, in serial, inside ``cut_to_core_theta.py``).
	    sub_domains_mf (dolfin.MeshFunction): The submesh's projected domain tags.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    initial_displacement (dolfin.Function): Stage A's displacement field,
	        transferred onto the ``CORE`` submesh by ``cut_to_core_theta.py``.
	    initial_pressure (dolfin.Function): Stage A's converged liquid
	        pressure field, transferred onto the ``CORE`` submesh.
	    initial_cell_fraction (dolfin.Function): Stage A's converged cell
	        fraction field, transferred onto the ``CORE`` submesh.
	    initial_theta (dolfin.Function): Stage A's (possibly remodeled) scalar
	        fiber-angle field, transferred onto the ``CORE`` submesh. Used as
	        ``problem.theta_subsol``'s ``init_fun``, so Stage B's monolithic
	        remodeling continues Stage A's history instead of restarting from
	        an arbitrary orientation.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem with **four**
	    subsols (displacement, ``p_l``, ``Phi_c``, theta), all seeded from
	    Stage A's transferred prestate, and ``proliferation_gate`` rebuilt
	    directly on ``submesh`` (deterministic function of position, no state
	    to carry).
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=submesh, define_facet_normals=True)
	problem.set_measures(domains=sub_domains_mf, boundaries=sub_boundaries_mf, points=None)

	# NB: see stage_a.base.initialise_problem's identical NB comment --
	# add_vector_subsol does not forward init_fun, so the VectorElement +
	# generic add_subsol path is used instead, reaching the same SubSol
	# constructor add_scalar_subsol uses.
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

	problem.pl_subsol = problem.add_scalar_subsol(
		name=user_inputs.pressure_name,
		family=user_inputs.pressure_family,
		degree=user_inputs.pressure_degree,
		init_fun=initial_pressure,
	)
	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=user_inputs.cell_fraction_degree,
		init_fun=initial_cell_fraction,
	)
	problem.theta_subsol = problem.add_scalar_subsol(
		name=user_inputs.theta_name,
		family=user_inputs.theta_family,
		degree=user_inputs.theta_degree,
		init_fun=initial_theta,
	)

	# Persistent, never-mutated copy of Stage B's own starting theta (i.e.
	# Stage A's transferred, possibly-remodeled state) -- kept only for FOI
	# comparison within Stage B's own results file, mirroring
	# playground_biaxial_theta.initialise_problem's identical
	# problem.theta_initial snapshot.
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
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	# Stage B's own UserInputs.steps override provides exactly one continuous
	# load step (see that field's docstring) -- unlike Stage A's two-step
	# ramp/hold, since Stage B's activation is constant from t=0 (see
	# set_weak_form_and_bcs below).
	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	# Rebuilt directly on submesh -- deterministic function of position, no
	# transfer needed (see stage_a.base's own module docstring, section 1).
	problem.proliferation_gate = stage_a.base.build_proliferation_gate_field(submesh, user_inputs)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	sub_boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble Stage B's single-gel/single-pillar poromechanical weak form, ``ThetaRelaxation``, and BCs.

	Only ``GEL_CORE``/``PILLAR_CORE`` volume markers and only
	``PILLAR_BASE_CORE`` are used here -- the two side patches and their
	pillars no longer exist on this mesh. Mirrors
	``stage_a.base.set_weak_form_and_bcs`` (Stage B, non-theta) for the
	poroelastic weak form, domain restriction, and BCs; the fiber QOI
	callback (``RemodelTriggerStrain``) is replaced by a
	:class:`orientation_factory_methods_theta.ThetaRelaxation` operator,
	registered over both retained ``CORE`` volume markers, mirroring Stage A
	(theta variant)'s own registration.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected
	        boundary tags (for the ``PILLAR_BASE_CORE`` mechanical clamp).
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The fully configured problem.
	"""
	# Constant 100% activation from t=0 -- no ramp: Stage B inherits Stage
	# A's already fully activated, converged state and continues under
	# continuous, unchanging contractile loading for the whole (single-step)
	# release simulation. Overrides build_materials_theta's own default
	# two-step ramp/hold schedule with one constant entry per actual step
	# index (see the module docstring for why the loop is kept even though
	# len(problem.steps) == 1 today).
	gel_material, pillar_material, active_material = stage_a.build_materials_theta(
		problem,
		user_inputs,
		activation_configs=[
			stage_a.ActivePowerConfig.constant(k_step=step_idx, value=user_inputs.activation_fin)
			for step_idx in range(len(problem.steps))
		],
	)

	geometry = stage_a.base.build_geometry(user_inputs)
	core_pillar_centers = [
		(x, y) for x, y, marker in geometry.pillar_centers() if marker == MicrotissuePillarsMarker.PILLAR_CORE
	]
	x_min = user_inputs.side_length_x
	x_max = user_inputs.side_length_x + user_inputs.core_length_x

	gel_free_surface = stage_a.base.GelFreeSurface(
		pillar_centers=core_pillar_centers,
		lid_radius=geometry.pillar_lid_radius,
		shaft_radius=geometry.pillar_radius,
		gel_top_z=geometry.gel_thickness_z,
		x_bounds=(x_min, x_max),
		y_bounds=(0.0, geometry.width_y),
	)
	pillar_interior = stage_a.base.PillarInterior(pillar_centers=core_pillar_centers, radius=geometry.pillar_lid_radius)

	conductivity = user_inputs.hydraulic_conductivity_tensor
	proliferation_rate = user_inputs.prol_coeff * problem.proliferation_gate

	gel_core_dv = problem.dV(int(MicrotissuePillarsMarker.GEL_CORE))

	# A fresh operator per step index -- see the module docstring and
	# playground_uniaxial_release_theta.py (monophasic sibling)'s own
	# warning: dolfin_mech only includes an operator in a given step's
	# residual if it was registered under that step's own k_step.
	for step_idx in range(len(problem.steps)):
		# --- Momentum balance: CORE gel + CORE pillars only. ---
		problem.add_operator(
			fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
				disp=problem.displacement_subsol.subfunc,
				disp_test=problem.displacement_subsol.dsubtest,
				material=gel_material,
				measure=gel_core_dv,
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

		# --- Poro physics: GEL_CORE only (see stage_a.base's own module
		# docstring, section 2/4). ---
		problem.add_operator(
			fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress(
				kinematics=problem.kinematics,
				function=problem.pl_subsol.subfunc,
				phi_c=problem.phic_subsol.subfunc,
				test=problem.displacement_subsol.dsubtest,
				measure=gel_core_dv,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.DarcyGradient(
				function=problem.pl_subsol.subfunc,
				test=problem.pl_subsol.dsubtest,
				conductivity=conductivity,
				dx=gel_core_dv,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.ChangeRate(
				function=problem.kinematics.J,
				function_old=problem.kinematics.J_old,
				test=problem.pl_subsol.dsubtest,
				dx=gel_core_dv,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.ChangeRate(
				function=problem.phic_subsol.subfunc,
				function_old=problem.phic_subsol.func_old,
				test=problem.phic_subsol.dsubtest,
				dx=gel_core_dv,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.cell.IsotropicDiffusion(
				problem.phic_subsol.subfunc,
				problem,
				user_inputs.cellular_diffusion,
				problem.phic_subsol.dsubtest,
				gel_core_dv,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.cell.SaturatedProliferation(
				problem.phic_subsol.subfunc,
				proliferation_rate,
				user_inputs.phi_c_max,
				problem.phic_subsol.dsubtest,
				gel_core_dv,
			),
			k_step=step_idx,
		)

		# --- Monolithic remodeling continues here, on top of Stage A's
		# transferred (possibly already remodeled) theta -- mirrors
		# playground_biaxial_theta.set_weak_form_and_bcs's identical wiring. ---
		for marker in (MicrotissuePillarsMarker.GEL_CORE, MicrotissuePillarsMarker.PILLAR_CORE):
			problem.add_operator(
				theta_op.ThetaRelaxation(
					theta=problem.theta_subsol.subfunc,
					theta_old=problem.theta_subsol.func_old,
					test=problem.theta_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=active_material.p_act,  # TODO: see the module docstring's warning.
					dx=problem.dV(int(marker)),
				),
				k_step=step_idx,
			)

	# --- Mechanical BC: only the CORE patch's own pillar row is clamped,
	# for every step. ---
	for step_idx in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=sub_boundaries_mf,
			sub_domain_id=int(MicrotissuePillarsMarker.PILLAR_BASE_CORE),
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

		# --- Hydraulic BC: p_l = 0 on the (now smaller) gel's own free
		# surface, including the newly-cut face. ---
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domain=gel_free_surface,
			val=0.0,
			k_step=step_idx,
		)

		# --- Regularizing pins: p_l = Phi_c = 0 strictly inside the
		# (retained) CORE pillars' own footprint. ---
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domain=pillar_interior,
			val=0.0,
			method="pointwise",
			k_step=step_idx,
		)
		problem.add_constraint(
			V=problem.phic_subsol.fs,
			sub_domain=pillar_interior,
			val=0.0,
			method="pointwise",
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

	# Take-3 fix (subsol.func, not subfunc/func_old) applied from the start
	# here -- see playground_biaxial_theta.checkpoint_solution's own warning
	# for the full three-take empirical history this is ported from.
	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.func[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)
	problem.pl_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_pressure_name,
		expr=problem.pl_subsol.func,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	# FOI exports for ParaView/post-processing, mirroring
	# stage_a.base.set_weak_form_and_bcs's own FOI list (Stage B, non-theta)
	# as closely as the theta design allows -- reusing stage_a.base's own
	# fiber_name/fiber_initial_name strings so the reconstructed f0(theta)
	# vector lands under the exact same FOI name the non-theta case uses.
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
		name="proliferation_gate", expr=problem.proliferation_gate, fs=problem.sfoi_fs, update_type="project"
	)

	return problem


def load_core_submesh_and_prestate(
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> Tuple[
	dolfin.Mesh,
	dolfin.MeshFunction,
	dolfin.MeshFunction,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
]:
	"""Load the CORE submesh and its transferred prestate, written by ``cut_to_core_theta.py``.

	Mirrors ``stage_a.base.load_core_submesh_and_prestate`` (Stage B,
	non-theta) exactly, reading ``theta`` (a scalar ``FunctionSpace``)
	instead of ``f0`` (a ``VectorFunctionSpace``). Reads exclusively through
	ordinary, already-parallel-safe dolfin XDMF I/O -- no ``dolfin.SubMesh``,
	gather map, or interpolation happens here or anywhere else in this
	script (see the module docstring / ``cut_to_core_theta.py``'s own module
	docstring).

	Args:
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage B's own output
	        path bundle; the CORE mesh and checkpoint files live under
	        ``simulation_paths.mesh_folder``, written there by
	        ``cut_to_core_theta.py``.
	    user_inputs (UserInputs): Stage B configuration (determines
	        ``stem_mesh_name``/checkpoint file stems -- must match what
	        ``cut_to_core_theta.py`` was run with).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function, dolfin.Function, dolfin.Function]:
	    ``(submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement,
	    initial_pressure, initial_cell_fraction, initial_theta)``.

	Raises:
	    FileNotFoundError: If ``cut_to_core_theta.py`` has not been run yet
	        (or was pointed at a different ``project_prefix``), so the CORE
	        mesh or checkpoint files are missing.
	"""
	mesh_base_path = simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	submesh, sub_domains_mf, sub_boundaries_mf, _ = fenicsoft.io.load_mesh_data(mesh_base_path)

	def _read_checkpoint(family: str, degree: int, stem: str, name: str, *, vector: bool) -> dolfin.Function:
		space_cls = dolfin.VectorFunctionSpace if vector else dolfin.FunctionSpace
		space = space_cls(submesh, family, degree)
		function = dolfin.Function(space)
		checkpoint_path = simulation_paths.mesh_folder / f"{stem}.xdmf"
		if not checkpoint_path.exists():
			raise FileNotFoundError(f"CORE checkpoint not found: {checkpoint_path}. Run cut_to_core_theta.py first.")
		fenicsoft.io.read_function_checkpoint(function, checkpoint_path, name=name)
		function.rename(name, name)
		return function

	initial_displacement = _read_checkpoint(
		user_inputs.displacement_family,
		user_inputs.displacement_degree,
		user_inputs.checkpoint_displacement_name,
		user_inputs.displacement_name,
		vector=True,
	)
	initial_pressure = _read_checkpoint(
		user_inputs.pressure_family,
		user_inputs.pressure_degree,
		user_inputs.checkpoint_pressure_name,
		user_inputs.pressure_name,
		vector=False,
	)
	initial_cell_fraction = _read_checkpoint(
		user_inputs.cell_fraction_family,
		user_inputs.cell_fraction_degree,
		user_inputs.checkpoint_cell_fraction_name,
		user_inputs.cell_fraction_name,
		vector=False,
	)
	initial_theta = _read_checkpoint(
		user_inputs.theta_family,
		user_inputs.theta_degree,
		user_inputs.checkpoint_theta_name,
		user_inputs.theta_name,
		vector=False,
	)

	return (
		submesh,
		sub_domains_mf,
		sub_boundaries_mf,
		initial_displacement,
		initial_pressure,
		initial_cell_fraction,
		initial_theta,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Load the CORE submesh + transferred prestate and run Stage B (theta variant) to convergence.

	Does **not** run Stage A or the mesh cut itself (see the module
	docstring): run ``playground_biaxial_theta.py`` and then
	``cut_to_core_theta.py`` first.

	Args:
	    user_inputs (UserInputs): Stage B configuration. Must describe the
	        same ``project_prefix``/mesh/checkpoint names
	        ``cut_to_core_theta.py`` was run with.

	Returns:
	    bool: True if Stage B's integration converged successfully.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	(
		submesh,
		sub_domains_mf,
		sub_boundaries_mf,
		initial_displacement,
		initial_pressure,
		initial_cell_fraction,
		initial_theta,
	) = load_core_submesh_and_prestate(simulation_paths, user_inputs)

	problem = initialise_problem(
		submesh,
		sub_domains_mf,
		sub_boundaries_mf,
		initial_displacement,
		initial_pressure,
		initial_cell_fraction,
		initial_theta,
		user_inputs,
	)
	problem = set_weak_form_and_bcs(problem, sub_boundaries_mf, user_inputs)

	success = stage_a.base.solve_problem(problem, simulation_paths, user_inputs)
	assert success, "Porous Stage B (uniaxial release, theta variant) integration failed. Aborting."

	if rank == 0:
		import logging

		logging.getLogger(__name__).info(
			"Porous Stage B (BUMT theta variant, side patches released, core clamp only) "
			"simulation finished successfully."
		)

	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)
	sim_success = main()

	# Force quit since for large sims tends to get stuck deadlock for longer
	# sims. Needs this to come back to terminal (same convention as every
	# sibling Stage B in this repository).
	import os

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		sys.exit(1)

	os._exit(0)
