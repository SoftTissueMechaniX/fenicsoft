r"""Stage B of the porous microtissue sibling: pillar release (BUMT), poroelastic.

Porous counterpart of
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/playground_uniaxial_release.py``
-- see that module's own docstring for the shared three-script pipeline
rationale (why the mesh cut must be its own, always-serial script) and for
"what prestate means here" (section 2 there), neither of which is repeated
in full below. Starting from the converged porous Stage A (BMT, all pillars
clamped) solution computed by ``playground_biaxial.py`` and cut down to the
``CORE``-only submesh by ``cut_to_core.py``, this script discards the two
side patches (and their pillars), and re-solves the full poromechanical
problem -- displacement everywhere, liquid pressure and cell fraction
restricted to the (now smaller) gel -- on the reduced mesh, with only the
``CORE`` pillar row clamped and constant, full-strength cellular activation
from ``t = 0`` (no ramp -- Stage A's already-converged, fully activated
state is inherited, exactly as in the monophasic sibling).

1. What Stage B inherits from Stage A, and how
---------------------------------------------------
Four fields are checkpointed by ``playground_biaxial.checkpoint_solution``,
cut down to the ``CORE`` submesh by ``cut_to_core.py``, and reloaded here by
:func:`load_core_submesh_and_prestate`: displacement :math:`\mathbf{u}_s`,
fiber orientation :math:`\mathbf{f}_0`, liquid pressure :math:`p_l`, and
cell fraction :math:`\Phi_c`. All four are handed to
``problem.add_subsol``/``problem.add_scalar_subsol`` via their ``init_fun``
argument, which (per :class:`dolfin_mech.core.subsol.SubSol.init_with_field`)
copies the same transferred value into *both* the new problem's ``func`` and
``func_old`` -- i.e. a zero initial rate for :math:`p_l`/:math:`\Phi_c`'s own
``ChangeRate`` terms, exactly the correct restart condition for fields that
were themselves fully converged (hence stationary) at the end of Stage A
(see ``cut_to_core.py``'s own module docstring, section 1, for the full
argument). The proliferation gate is *not* transferred: like the monophasic
sibling's ``cell_fraction`` field, it is a deterministic function of
position with no state to carry, so it is simply rebuilt directly on the
``CORE`` submesh via :func:`playground_biaxial.build_proliferation_gate_field`.

2. Domain restriction and the newly-cut gel face
-------------------------------------------------------
The measure-restricted-operators-plus-pointwise-pinning mechanism (see
``playground_biaxial``'s own module docstring, section 4) is rebuilt here,
not reused as-is, for two reasons specific to the cut:

* :func:`playground_biaxial.GelFreeSurface`/:func:`playground_biaxial.PillarInterior`
  were written to accept an explicit pillar-center list and in-plane bounds
  rather than a full geometry object precisely so this script could reuse
  them with a *different* input: only the ``CORE`` patch's own four pillars
  (filtered from :meth:`MicrotissuePillarsGeometry.pillar_centers` by their
  ``PILLAR_CORE`` marker, not the full 12), and the ``CORE`` patch's own
  (narrower) in-plane extent, :math:`x \in [s_x, s_x + c_x]` (:math:`s_x` =
  :attr:`UserInputs.side_length_x`, :math:`c_x` =
  :attr:`UserInputs.core_length_x`), :math:`y \in [0, w_y]` -- **not**
  ``(0, total_length_x)`` as in Stage A, since the ``CORE`` patch no longer
  spans the full assembled rectangle.
* This directly answers the question of what happens to :math:`p_l` at the
  freshly-exposed cut face (where the ``CORE`` patch used to be internally
  continuous with the released ``SIDE`` patches): Mostert et al.'s biaxial
  -> uniaxial release protocol is a genuine physical severance -- the side
  patches are actually cut away, not merely mechanically unclamped -- so the
  newly-exposed gel face at :math:`x = s_x` and :math:`x = s_x + c_x` is a
  genuine new *free*, bathed-in-medium surface, exactly like the top/bottom/
  outer-wall faces already getting :math:`p_l = 0` in Stage A (see that
  module's own docstring note on the physical justification). Passing the
  ``CORE`` patch's own ``x_bounds`` to :class:`GelFreeSurface` extends the
  same drained condition there automatically -- no separate, new boundary
  condition object is needed. The gel-pillar contact surfaces (impermeable
  PDMS) still need no explicit treatment either, for the same reason as in
  Stage A: the poro operators are restricted to ``GEL_CORE`` alone, so no
  flux is ever assembled across the retained pillars' own walls.

.. warning::
    **Not yet verified against the actual devcontainer.** Like the
    monophasic sibling's own Stage B and this demo's own Stage A/
    ``cut_to_core.py``, this script's wiring has only been reasoned through
    against documented dolfin_mech/dolfin semantics, not executed (no
    ``dolfin``/``dolfin_mech`` available in the sandbox this was written
    in). Run the full three-script pipeline
    (``playground_biaxial.py`` -> ``cut_to_core.py`` -> this script) against
    a real devcontainer before trusting its results.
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
	"""Configuration parameters for the porous Stage B (BUMT, core-only) simulation.

	Deliberately re-declared as its own dataclass, for the same reason as
	the monophasic sibling's own Stage B ``UserInputs`` (frozen + slotted
	dataclasses do not compose safely with plain attribute-override
	inheritance): every field, including those inherited unchanged from
	:class:`playground_biaxial.UserInputs`, goes through this class's own
	generated ``__init__``.

	Attributes:
	    project_prefix (Path): Root directory for Stage B's own outputs.
	    stem_name (str): Base filename for Stage B's own output files.
	    steps (Sequence[fenicsoft.io.Step]): Overrides
	        :attr:`playground_biaxial.UserInputs.steps`: a single, continuous
	        7200 s (2 h) load step, not Stage A's two-step ramp/hold --
	        identical rationale and duration to the monophasic sibling's own
	        Stage B override (cellular activation is constant at full
	        strength from ``t=0`` here, see :func:`set_weak_form_and_bcs`).
	"""

	project_prefix: Path = Path("./outputs_uniaxial_release_porous")
	stem_name: str = "microtissue_uniaxial_release_porous"
	# 7200 s (2 h) -- see the steps docstring above.
	steps: Sequence[io.Step] = field(default_factory=lambda: (io.Step(duration=60.0, init_dt=60.0, min_dt=10.0),))


def initialise_problem(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	initial_displacement: dolfin.Function,
	initial_fiber_field: dolfin.Function,
	initial_pressure: dolfin.Function,
	initial_cell_fraction: dolfin.Function,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize Stage B's poromechanical problem, seeding all three subsols from Stage A.

	Args:
	    submesh (dolfin.Mesh): The ``CORE``-only submesh, as freshly reloaded
	        by :func:`fenicsoft.io.load_mesh_data` in :func:`main` -- a plain,
	        ordinarily-partitioned ``dolfin.Mesh`` (the actual ``SubMesh`` cut
	        happened earlier, in serial, inside ``cut_to_core.py``).
	    sub_domains_mf (dolfin.MeshFunction): The submesh's projected domain tags.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    initial_displacement (dolfin.Function): Stage A's displacement field,
	        transferred onto the ``CORE`` submesh by ``cut_to_core.py``.
	    initial_fiber_field (dolfin.Function): Stage A's (possibly remodeled)
	        fiber field, transferred the same way. Attached directly as
	        ``problem.f0`` so Stage B's remodeling continues Stage A's
	        history instead of restarting from an arbitrary orientation.
	    initial_pressure (dolfin.Function): Stage A's converged liquid
	        pressure field, transferred onto the ``CORE`` submesh.
	    initial_cell_fraction (dolfin.Function): Stage A's converged cell
	        fraction field, transferred onto the ``CORE`` submesh.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem, with all three
	    subsols' ``func``/``func_old`` seeded from Stage A (via
	    ``SubSol.init_with_field``, see the module docstring, section 1)
	    rather than starting from zero/the placeholder initial values Stage A
	    itself uses, and the *known* (non-subsol) ``f0``/``f0_initial``/
	    ``proliferation_gate`` fields seeded the same way (``f0``/``f0_initial``
	    from Stage A's transferred fiber field; ``proliferation_gate`` freshly
	    rebuilt directly on ``submesh``, since it is a deterministic function
	    of position with no state to carry -- see the module docstring,
	    section 1).
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=submesh, define_facet_normals=True)
	problem.set_measures(domains=sub_domains_mf, boundaries=sub_boundaries_mf, points=None)

	# NB: problem.add_vector_subsol(...) cannot be used here -- its signature
	# does not forward an init_fun to the underlying SubSol the way
	# problem.add_scalar_subsol(..., init_fun=...) does (confirmed by reading
	# dolfin_mech's actual source -- same limitation already documented in
	# the monophasic sibling's own Stage B). Calling the generic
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

	# Scalar subsols: add_scalar_subsol does forward init_fun correctly (see
	# the NB above), so no workaround is needed here.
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

	# "Known" (not solved) fields, seeded from Stage A's transferred fiber
	# field -- mirrors dolfin_mech's own known-field idiom (see
	# playground_biaxial.initialise_problem's docstring).
	problem.f0 = initial_fiber_field
	problem.f0_initial = dolfin.Function(initial_fiber_field.function_space())
	problem.f0_initial.assign(initial_fiber_field)
	problem.f0_initial.rename(user_inputs.fiber_initial_name, user_inputs.fiber_initial_name)

	problem.proliferation_gate = stage_a.build_proliferation_gate_field(submesh, user_inputs)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	sub_boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble Stage B's single-gel/single-pillar poromechanical weak form and BCs.

	Only ``GEL_CORE``/``PILLAR_CORE`` volume markers and only
	``PILLAR_BASE_CORE`` are used here -- the two side patches and their
	pillars no longer exist on this mesh. See the module docstring, section
	2, for how :class:`playground_biaxial.GelFreeSurface`/
	:class:`playground_biaxial.PillarInterior` are rebuilt for the ``CORE``
	patch's own (smaller) pillar list and in-plane extent, and why this
	correctly extends :math:`p_l = 0` to the newly-cut gel face.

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
	# release simulation. Overrides stage_a.build_materials's own default
	# two-step ramp/hold schedule.
	gel_material, pillar_material, active_material = stage_a.build_materials(
		problem,
		user_inputs,
		activation_configs=[stage_a.ActivePowerConfig.constant(k_step=0, value=user_inputs.activation_fin)],
	)

	geometry = stage_a.build_geometry(user_inputs)
	core_pillar_centers = [
		(x, y) for x, y, marker in geometry.pillar_centers() if marker == MicrotissuePillarsMarker.PILLAR_CORE
	]
	x_min = user_inputs.side_length_x
	x_max = user_inputs.side_length_x + user_inputs.core_length_x

	gel_free_surface = stage_a.GelFreeSurface(
		pillar_centers=core_pillar_centers,
		lid_radius=geometry.pillar_lid_radius,
		shaft_radius=geometry.pillar_radius,
		gel_top_z=geometry.gel_thickness_z,
		x_bounds=(x_min, x_max),
		y_bounds=(0.0, geometry.width_y),
	)
	pillar_interior = stage_a.PillarInterior(pillar_centers=core_pillar_centers, radius=geometry.pillar_lid_radius)

	conductivity = user_inputs.hydraulic_conductivity_tensor
	proliferation_rate = user_inputs.prol_coeff * problem.proliferation_gate

	gel_core_dv = problem.dV(int(MicrotissuePillarsMarker.GEL_CORE))

	# --- Momentum balance: CORE gel + CORE pillars only. ---
	problem.add_operator(
		stage_a.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=gel_material,
			measure=gel_core_dv,
			k_step=0,
		),
		k_step=0,
	)
	problem.add_operator(
		stage_a.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=pillar_material,
			measure=problem.dV(int(MicrotissuePillarsMarker.PILLAR_CORE)),
			k_step=0,
		),
		k_step=0,
	)

	# --- Poro physics: GEL_CORE only (see module docstring, section 2). ---
	problem.add_operator(
		fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress(
			kinematics=problem.kinematics,
			function=problem.pl_subsol.subfunc,
			phi_c=problem.phic_subsol.subfunc,
			test=problem.displacement_subsol.dsubtest,
			measure=gel_core_dv,
		),
		k_step=0,
	)
	problem.add_operator(
		fenicsoft.operators.DarcyGradient(
			function=problem.pl_subsol.subfunc,
			test=problem.pl_subsol.dsubtest,
			conductivity=conductivity,
			dx=gel_core_dv,
		),
		k_step=0,
	)
	problem.add_operator(
		fenicsoft.operators.ChangeRate(
			function=problem.kinematics.J,
			function_old=problem.kinematics.J_old,
			test=problem.pl_subsol.dsubtest,
			dx=gel_core_dv,
		),
		k_step=0,
	)
	problem.add_operator(
		fenicsoft.operators.ChangeRate(
			function=problem.phic_subsol.subfunc,
			function_old=problem.phic_subsol.func_old,
			test=problem.phic_subsol.dsubtest,
			dx=gel_core_dv,
		),
		k_step=0,
	)
	problem.add_operator(
		fenicsoft.operators.cell.IsotropicDiffusion(
			problem.phic_subsol.subfunc,
			problem,
			user_inputs.cellular_diffusion,
			problem.phic_subsol.dsubtest,
			gel_core_dv,
		),
		k_step=0,
	)
	problem.add_operator(
		fenicsoft.operators.cell.SaturatedProliferation(
			problem.phic_subsol.subfunc,
			proliferation_rate,
			user_inputs.phi_c_max,
			problem.phic_subsol.dsubtest,
			gel_core_dv,
		),
		k_step=0,
	)

	# --- Mechanical BC: only the CORE patch's own pillar row is clamped. ---
	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=sub_boundaries_mf,
		sub_domain_id=int(MicrotissuePillarsMarker.PILLAR_BASE_CORE),
		val=[0.0, 0.0, 0.0],
		k_step=0,
	)

	# --- Hydraulic BC: p_l = 0 on the (now smaller) gel's own free surface,
	# including the newly-cut face -- see the module docstring, section 2. ---
	problem.add_constraint(
		V=problem.pl_subsol.fs,
		sub_domain=gel_free_surface,
		val=0.0,
		k_step=0,
	)

	# --- Regularizing pins: p_l = Phi_c = 0 strictly inside the (retained)
	# CORE pillars' own footprint. ---
	problem.add_constraint(
		V=problem.pl_subsol.fs,
		sub_domain=pillar_interior,
		val=0.0,
		method="pointwise",
		k_step=0,
	)
	problem.add_constraint(
		V=problem.phic_subsol.fs,
		sub_domain=pillar_interior,
		val=0.0,
		method="pointwise",
		k_step=0,
	)

	# Fiber remodeling continues here, on top of Stage A's transferred
	# (possibly already remodeled) problem.f0.
	remodeler = fenicsoft.materials.fiber_orientation.RemodelTriggerStrain(
		f0_target=problem.f0,
		kinematics=problem.kinematics,
		tau=user_inputs.remodel_tau,
		active_material=active_material,
		remodel_threshold=user_inputs.remodel_threshold,
		# Bootstrap fallback only -- Stage B has only one step, so
		# steps[0].init_dt unambiguously covers the whole run.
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

	# Proactive fix, ported from the monophasic theta sibling's real-run
	# post-mortem (see playground_biaxial.checkpoint_solution's own warning):
	# subfunc is a UFL split view with 3 subsols packed into one mixed space,
	# so .set_allow_extrapolation() would raise AttributeError; subsol.func
	# is the genuine, standalone, no-lag Function to use instead (func_old
	# was proven to lag exactly one converged step behind, so it is not a
	# safe substitute for a "live" per-step QOI either).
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
	problem.add_foi(name=user_inputs.fiber_name, expr=problem.f0, fs=problem.vfoi_fs, update_type="project")
	problem.add_foi(
		name=user_inputs.fiber_initial_name, expr=problem.f0_initial, fs=problem.vfoi_fs, update_type="project"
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
	"""Load the CORE submesh and its transferred prestate, written by ``cut_to_core.py``.

	Reads exclusively through ordinary, already-parallel-safe dolfin XDMF I/O
	-- no ``dolfin.SubMesh``, gather map, or interpolation happens here or
	anywhere else in this script; all of that ran once, in serial, inside
	``cut_to_core.py``.

	Args:
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage B's own output
	        path bundle; the CORE mesh and checkpoint files live under
	        ``simulation_paths.mesh_folder``, written there by
	        ``cut_to_core.py``.
	    user_inputs (UserInputs): Stage B configuration (determines
	        ``stem_mesh_name``/checkpoint file stems -- must match what
	        ``cut_to_core.py`` was run with).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function, dolfin.Function, dolfin.Function]:
	    ``(submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement,
	    initial_fiber_field, initial_pressure, initial_cell_fraction)``.

	Raises:
	    FileNotFoundError: If ``cut_to_core.py`` has not been run yet (or was
	        pointed at a different ``project_prefix``), so the CORE mesh or
	        checkpoint files are missing.
	"""
	mesh_base_path = simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	submesh, sub_domains_mf, sub_boundaries_mf, _ = fenicsoft.io.load_mesh_data(mesh_base_path)

	def _read_checkpoint(family: str, degree: int, stem: str, name: str, *, vector: bool) -> dolfin.Function:
		space_cls = dolfin.VectorFunctionSpace if vector else dolfin.FunctionSpace
		space = space_cls(submesh, family, degree)
		function = dolfin.Function(space)
		checkpoint_path = simulation_paths.mesh_folder / f"{stem}.xdmf"
		if not checkpoint_path.exists():
			raise FileNotFoundError(f"CORE checkpoint not found: {checkpoint_path}. Run cut_to_core.py first.")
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
	initial_fiber_field = _read_checkpoint(
		user_inputs.fiber_family,
		user_inputs.fiber_degree,
		user_inputs.checkpoint_fiber_name,
		user_inputs.fiber_name,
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

	return (
		submesh,
		sub_domains_mf,
		sub_boundaries_mf,
		initial_displacement,
		initial_fiber_field,
		initial_pressure,
		initial_cell_fraction,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Load the CORE submesh + transferred prestate and run Stage B to convergence.

	Does **not** run Stage A or the mesh cut itself -- run
	``playground_biaxial.py`` and then ``cut_to_core.py`` first.

	Args:
	    user_inputs (UserInputs): Stage B configuration. Must describe the
	        same ``project_prefix``/mesh/checkpoint names ``cut_to_core.py``
	        was run with.

	Returns:
	    bool: True if Stage B's integration converged successfully.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	(
		submesh,
		sub_domains_mf,
		sub_boundaries_mf,
		initial_displacement,
		initial_fiber_field,
		initial_pressure,
		initial_cell_fraction,
	) = load_core_submesh_and_prestate(simulation_paths, user_inputs)

	problem = initialise_problem(
		submesh,
		sub_domains_mf,
		sub_boundaries_mf,
		initial_displacement,
		initial_fiber_field,
		initial_pressure,
		initial_cell_fraction,
		user_inputs,
	)
	problem = set_weak_form_and_bcs(problem, sub_boundaries_mf, user_inputs)

	success = stage_a.solve_problem(problem, simulation_paths, user_inputs)
	assert success, "Porous Stage B (uniaxial release) integration failed. Aborting."

	if rank == 0:
		logging.getLogger(__name__).info(
			"Porous Stage B (BUMT, side patches released, core clamp only) simulation finished successfully."
		)

	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)
	sim_success = main()

	# Force quit since for large sims tends to get stuck deadlock for longer
	# sims. Needs this to come back to terminal (same convention as the
	# monophasic sibling).
	import os
	import sys

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		sys.exit(1)

	os._exit(0)
