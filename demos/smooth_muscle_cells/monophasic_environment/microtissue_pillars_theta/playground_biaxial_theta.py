r"""Stage A (theta variant, design draft): monolithic fiber remodeling via a scalar angle.

**Design draft -- see this folder's ``DESIGN.md`` for the full rationale.** Not yet
run against a real devcontainer -- verified only via ``ruff check``,
``ruff format --diff``, and ``py_compile``. This is a structural sibling of
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/playground_biaxial.py``
(imported as ``base`` below and reused wherever nothing fiber-related changes:
geometry, mesh, passive materials, cell-fraction field, Stage A's Dirichlet clamp),
replacing only the fiber-orientation machinery:

- ``base``'s known (non-subsol) ``dolfin.Function`` field ``problem.f0`` +
  ``fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`` QOI
  callback (staggered: runs *after* each converged Newton solve)
  -> a genuine scalar DG0 subsol ``problem.theta_subsol`` +
  ``orientation_factory_methods_theta.ThetaRelaxation`` operator (monolithic:
  contributes directly to the same residual/Jacobian as displacement).
- ``base.build_fiber_field``'s random planar vector field
  -> the same random field, converted to its scalar angle via
  ``orientation_factory_methods_theta.theta_from_planar_vector`` for the
  ``theta_subsol``'s initial condition (so both variants start from the *same*
  physical initial fiber distribution, only differing in how it evolves).
- ``ActiveParams.f0=problem.f0`` (a ``dolfin.Function``)
  -> ``ActiveParams.f0=orientation_factory_methods_theta.f0_from_theta(problem.theta_subsol.subfunc)``
  (a UFL expression built from the subsol) -- no change needed to
  ``fenicsoft.materials.cell.active.aniso.law`` itself, since ``Parameters.f0`` is
  already typed ``UflExpr``, not ``dolfin.Function``.

Everything else (geometry, 12-pillar layout, gel/pillar passive moduli,
``active_f_max=160e3`` and the 86400 s / 24 h step schedule, the Stage A
all-pillars-clamped Dirichlet BC) is inherited unchanged from ``base``.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig
from fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial
from fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_DEMO_DIR))

_MONOPHASIC_DEMO_DIR = _DEMO_DIR.parent / "microtissue_pillars"
if str(_MONOPHASIC_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_MONOPHASIC_DEMO_DIR))

import playground_biaxial as base  # noqa: E402 # type: ignore

import fenicsoft.materials.orientation_factory_methods_theta as theta_mod  # noqa: E402
import fenicsoft.operators.cell.rotation.theta_relaxation as theta_op  # noqa: E402

comm = dolfin.MPI.comm_world


@dataclass(slots=True, frozen=True)
class UserInputs(base.UserInputs):  # type: ignore
	"""Configuration for the theta variant of Stage A.

	Re-declared as its own dataclass, mirroring
	``playground_uniaxial_release.UserInputs``'s own established pattern for
	subclassing a frozen+slotted dataclass. Overrides only the output naming and
	the new ``theta``-specific field names; every geometry/material/loading field
	-- including ``active_f_max``, ``remodel_tau``, and ``steps`` -- is inherited
	unchanged from :class:`base.UserInputs`, which means it also tracks
	``base.UserInputs``'s *current* value for each of those automatically,
	whatever that happens to be at any given time (e.g. the manuscript-exact
	``active_f_max=160e3``/24 h schedule, or a shorter debug calibration for fast
	local f0-vs-theta comparison runs -- see ``base.UserInputs``'s own docstring
	for whichever is currently set). Unlike
	``playground_uniaxial_release_theta.UserInputs.steps`` (which *does* need
	its own literal, kept in sync by hand -- see that class's own docstring),
	nothing needs to be touched here when ``base.UserInputs`` changes calibration:
	this class simply never redeclares those fields, so plain Python dataclass
	inheritance picks up whatever ``base.UserInputs`` currently defines.

	Attributes:
	    project_prefix (Path): Root directory for this variant's own outputs,
	        kept separate from ``base``'s ``outputs_biaxial`` so the two variants
	        never overwrite each other's results.
	    stem_name (str): Base filename for this variant's own output files.
	    theta_name (str): Name given to the scalar fiber-angle subsol and its FOI.
	    theta_family (str): Finite element family for ``theta`` (must be a
	        cell-wise constant space, matching the existing vector ``f0``'s own
	        DG0 space -- see ``orientation_factory_methods_theta``'s module
	        docstring, section 1).
	    theta_degree (int): Polynomial degree for ``theta`` (0 for DG0).
	    theta_initial_name (str): Name given to the persistent, never-mutated
	        copy of ``theta``'s own seeded initial condition, kept only for FOI
	        comparison against the converged/remodeled ``theta`` -- mirrors
	        :attr:`base.UserInputs.fiber_initial_name`'s identical role for the
	        vector ``f0``.
	    theta_degrees_name (str): Name given to the branch-collapsed,
	        degrees-valued display angle FOI (see
	        ``orientation_factory_methods_theta.wrapped_theta_degrees``'s own
	        docstring, and that module's docstring section 4, for why the raw
	        ``theta``/``theta_name`` FOI is unsuitable for direct visual
	        inspection in ParaView -- confirmed against a real screenshot
	        showing no visible large-scale pattern in the raw field despite a
	        genuine, clean reorganization signal in the domain-averaged
	        circular statistics). Added alongside ``theta_name``, not instead
	        of it: the raw, unwrapped subsol remains the genuine solved
	        unknown, used as-is for checkpointing and every weak-form/QOI
	        computation elsewhere in this demo.
	    theta_initial_degrees_name (str): Same branch-collapsed, degrees-valued
	        conversion applied to ``problem.theta_initial`` instead of the
	        live subsol, for a fair before/after comparison in ParaView.
	    cos_2theta_name (str): Name given to the ``cos(2*theta)`` FOI -- smooth
	        and completely free of the ``theta`` vs. ``theta + pi`` branch
	        ambiguity (unlike ``theta_degrees_name``, this has no branch cut at
	        all anywhere in its own range), at the cost of not being a directly
	        interpretable angle. The recommended fallback whenever
	        ``theta_degrees_name``'s own single remaining cut (at 0/180
	        degrees) happens to land inside the region of interest (see
	        ``orientation_factory_methods_theta``'s module docstring,
	        section 4).
	    cos_2theta_initial_name (str): Same as ``cos_2theta_name``, applied to
	        ``problem.theta_initial``.
	    sin_2theta_name (str): Name given to the ``sin(2*theta)`` FOI --
	        companion to ``cos_2theta_name`` (together, an unambiguous
	        Cartesian encoding of the nematic director, exactly the pair this
	        demo's own domain-averaged order-parameter/director-angle
	        diagnostics are built from).
	    sin_2theta_initial_name (str): Same as ``sin_2theta_name``, applied to
	        ``problem.theta_initial``.
	    solver_parameters (Dict[str, Any]): Overrides ``base.UserInputs``'s own
	        ``solver_parameters`` -- specifically ``"sol_tol"``, which
	        ``dolfin_mech.core.NonlinearSolver.exit_test`` indexes **once per
	        subsol**, in registration order. ``base.UserInputs.solver_parameters``
	        carries ``"sol_tol": [1e-6]``, correct for its own single-subsol
	        problem (only ``displacement_subsol``, since ``f0`` there is a known
	        field, not a subsol) -- but this variant's problem has **two** subsols
	        (``displacement_subsol`` registered first, ``theta_subsol`` second, see
	        :func:`initialise_problem`), so a real devcontainer run of this exact
	        list raised ``IndexError: list index out of range`` at
	        ``self.sol_tol[k_subsol]`` for ``k_subsol=1`` (theta) once Newton's
	        exit test ran. Fixed here by providing a second tolerance entry for
	        ``theta`` -- currently just reusing displacement's own ``1e-6`` value
	        as an untuned placeholder (theta is a dimensionless angle in radians,
	        not a length in meters, so the "right" tolerance is not necessarily
	        the same order of magnitude; revisit once real Newton convergence
	        behavior for this two-subsol problem is observed).
	"""

	project_prefix: Path = Path("./outputs_biaxial_theta")
	stem_name: str = "microtissue_biaxial_theta"
	theta_name: str = "fiber_angle_theta"
	theta_family: str = "DG"
	theta_degree: int = 0
	checkpoint_theta_name: str = "checkpoint_theta"
	theta_initial_name: str = "fiber_angle_theta_initial"
	theta_degrees_name: str = "fiber_angle_theta_deg"
	theta_initial_degrees_name: str = "fiber_angle_theta_initial_deg"
	cos_2theta_name: str = "cos_2theta"
	cos_2theta_initial_name: str = "cos_2theta_initial"
	sin_2theta_name: str = "sin_2theta"
	sin_2theta_initial_name: str = "sin_2theta_initial"
	# [displacement_subsol tol, theta_subsol tol] -- order matches subsol
	# registration order in initialise_problem. See the solver_parameters
	# docstring above for why base.UserInputs's single-entry list (correct for
	# its own one-subsol problem) crashes here with two subsols.
	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6, 1e-6],  # theta entry untuned -- see docstring above.
			"n_iter_max": 32,
		}
	)


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize the problem with ``theta`` as a genuine scalar subsol.

	Mirrors ``base.initialise_problem`` for everything except the fiber field:
	``problem.f0``/``problem.f0_initial`` (known, non-solved ``dolfin.Function``
	fields there) are replaced by a single scalar subsol ``problem.theta_subsol``,
	seeded from the *same* random planar field ``base.build_fiber_field`` builds
	(converted to its angle via
	:func:`orientation_factory_methods_theta.theta_from_planar_vector`), so both
	variants start from an identical initial fiber distribution.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh (from ``base.build_mesh``).
	    domains_mf (dolfin.MeshFunction): Subdomain (volume) markers.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    points_mf (dolfin.MeshFunction): Point markers (unused here).
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem with **two** subsols
	    (displacement, theta), the known ``cell_fraction`` field, and a
	    persistent, never-mutated ``problem.theta_initial`` snapshot (for FOI
	    comparison, mirroring ``base``'s own ``problem.f0_initial``), ready for
	    :func:`build_materials_theta`/:func:`set_weak_form_and_bcs`.
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	# Seed theta from the same random-planar-field construction base.build_fiber_field
	# uses for f0, so both variants share an identical initial fiber distribution.
	f0_initial_vector, _ = base.build_fiber_field(mesh, user_inputs)
	theta_init_expr = theta_mod.theta_from_planar_vector(f0_initial_vector)
	theta_space = dolfin.FunctionSpace(mesh, user_inputs.theta_family, user_inputs.theta_degree)
	theta_init_fun = dolfin.project(theta_init_expr, theta_space)

	# NB: exact dolfin_mech.Problem.add_scalar_subsol keyword names
	# (init_val/init_fun) confirmed against its own fetched source earlier in this
	# project's history (see ISSUE_64_description.md) for the porous p_l/Phi_c
	# subsols; reused here for theta by direct analogy, not re-verified against a
	# live devcontainer for this specific call.
	problem.theta_subsol = problem.add_scalar_subsol(
		name=user_inputs.theta_name,
		family=user_inputs.theta_family,
		degree=user_inputs.theta_degree,
		init_fun=theta_init_fun,
	)

	# Persistent, never-mutated snapshot of theta's own seeded initial condition
	# -- kept only for FOI comparison against the converged/remodeled theta,
	# mirroring base.build_fiber_field's (f0, f0_initial) pair exactly.
	problem.theta_initial = dolfin.Function(theta_space)
	problem.theta_initial.assign(theta_init_fun)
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

	problem.cell_fraction = base.build_cell_fraction_field(mesh, user_inputs)

	return problem


def build_materials_theta(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	activation_configs: Optional[Sequence[Any]] = None,
) -> Tuple[
	fenicsoft.materials.CompositeConstitutiveLaw,
	fenicsoft.materials.CompositeConstitutiveLaw,
	ActiveMaterial,
]:
	"""Build the gel/pillar materials, with ``f0`` sourced from the ``theta`` subsol.

	Identical to ``base.build_materials`` except ``ActiveParams.f0`` is now
	``orientation_factory_methods_theta.f0_from_theta(problem.theta_subsol.subfunc)``
	-- a UFL expression built from the solved ``theta`` subsol -- instead of the
	known ``dolfin.Function`` ``problem.f0``. No change to
	:mod:`fenicsoft.materials.cell.active.aniso.law` itself is needed (its
	``Parameters.f0`` is already typed ``UflExpr``).

	Args:
	    problem (dolfin_mech.problems.Problem): The problem built by
	        :func:`initialise_problem`.
	    user_inputs (UserInputs): Configuration dataclass.
	    activation_configs (Optional[Sequence[Any]]): Override for the active
	        material's per-step ``ActivePowerConfig`` schedule, mirroring
	        ``base.build_materials``'s own parameter of the same name. Defaults to
	        None, which builds Stage A's own two-step ramp
	        (:attr:`UserInputs.activation_ini` -> :attr:`UserInputs.activation_fin`
	        over step 0) then hold (constant :attr:`UserInputs.activation_fin` over
	        step 1) schedule. Passed explicitly by
	        ``playground_uniaxial_release_theta.set_weak_form_and_bcs`` to instead
	        get a single ``ActivePowerConfig.constant(k_step=0, ...)`` -- Stage B has
	        only one load step and inherits Stage A's already fully activated state.

	Returns:
	    tuple: ``(gel_material, pillar_material, active_material)`` -- unlike an
	    earlier draft of this function, ``active_material`` is now returned
	    explicitly (mirroring ``base.build_materials``'s own return signature)
	    so callers can still read its diagnostic ``current_activation`` state (see
	    ``playground_uniaxial_release_theta.set_weak_form_and_bcs``'s
	    ``_current_cellular_activation`` QOI probe) even though, unlike ``base``,
	    remodeling itself no longer runs through a QOI callback read off this
	    object -- it is now the ``ThetaRelaxation`` operator built directly in
	    :func:`set_weak_form_and_bcs`.
	"""
	gel_iso_params = fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(mu=user_inputs.gel_shear_modulus)
	gel_vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.gel_kappa)
	passive_gel_material = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=gel_iso_params, name=user_inputs.gel_isochoric_name
	) + fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=gel_vol_params, name=user_inputs.gel_volumetric_name
	)

	if activation_configs is None:
		activation_configs = [
			ActivePowerConfig.ramp(k_step=0, ini=user_inputs.activation_ini, fin=user_inputs.activation_fin),
			ActivePowerConfig.constant(k_step=1, value=user_inputs.activation_fin),
		]

	f0_expr = theta_mod.f0_from_theta(problem.theta_subsol.subfunc)
	active_params = ActiveParams(
		phi_c=problem.cell_fraction,
		f0=f0_expr,
		f_max=user_inputs.active_f_max,
		activation_configs=activation_configs,
		simulation_steps=problem.steps,
		use_force_length=True,
		lmbda_opt=user_inputs.active_lmbda_opt,
		W=user_inputs.active_width,
	)
	active_material_instance = ActiveMaterial(problem.kinematics, active_params, name=user_inputs.active_material_name)

	gel_material = passive_gel_material + active_material_instance

	pillar_iso_params = fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(
		mu=user_inputs.pillar_shear_modulus
	)
	pillar_vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=user_inputs.pillar_kappa)
	pillar_material = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=pillar_iso_params, name=user_inputs.pillar_isochoric_name
	) + fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=pillar_vol_params, name=user_inputs.pillar_volumetric_name
	)

	return gel_material, pillar_material, active_material_instance


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble the weak form: hyperelasticity + the monolithic ``ThetaRelaxation`` operator.

	Identical to ``base.set_weak_form_and_bcs`` for the ``HyperElasticity``
	operators and the all-pillars-clamped Dirichlet BC. The fiber-remodeling QOI
	callback is replaced by a :class:`orientation_factory_methods_theta.ThetaRelaxation`
	operator, registered per (marker, step) exactly like the ``HyperElasticity``
	operators -- ``theta`` is a genuine subsol defined over the *whole* mesh
	(mirroring ``problem.f0``'s own whole-mesh scope in ``base``), so it needs a
	well-posed equation everywhere, including inside the (purely passive, otherwise
	fiber-oblivious) pillar elements, not only where the active material actually
	reads ``f0``.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The problem with all material operators,
	    the monolithic ``ThetaRelaxation`` operator, and the Stage A Dirichlet
	    clamp registered.

	.. warning::
	    **Activation gating not yet resolved here** (see ``DESIGN.md``, section 6):
	    ``activation`` below is passed as a plain ``dolfin.Constant(1.0)`` -- i.e.
	    remodeling always fully engaged -- rather than the active material's own
	    time-varying activation level, pending confirmation of the right
	    UFL-compatible handle for that quantity in
	    :mod:`fenicsoft.materials.cell.active.aniso.law`. This is very likely
	    wrong for the ramp phase (activation is not yet 1.0 there) and needs
	    fixing before this draft is trusted.
	"""
	gel_material, pillar_material, _active_material = build_materials_theta(problem, user_inputs)

	for step_idx in range(len(problem.steps)):
		for marker in base._GEL_MARKERS:
			problem.add_operator(
				fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=gel_material,
					measure=problem.dV(int(marker)),
					k_step=step_idx,
				),
				k_step=step_idx,
			)
		for marker in base._PILLAR_MARKERS:
			problem.add_operator(
				fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
					disp=problem.displacement_subsol.subfunc,
					disp_test=problem.displacement_subsol.dsubtest,
					material=pillar_material,
					measure=problem.dV(int(marker)),
					k_step=step_idx,
				),
				k_step=step_idx,
			)

		# Monolithic remodeling: one ThetaRelaxation operator per (marker, step),
		# covering the whole mesh (gel + pillar markers) since theta is defined
		# everywhere -- see this function's own docstring.
		for marker in (*base._GEL_MARKERS, *base._PILLAR_MARKERS):
			problem.add_operator(
				theta_op.ThetaRelaxation(
					theta=problem.theta_subsol.subfunc,
					theta_old=problem.theta_subsol.func_old,
					test=problem.theta_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=dolfin.Constant(1.0),  # TODO: see the warning above.
					dx=problem.dV(int(marker)),
				),
				k_step=step_idx,
			)

	for step_idx in range(len(problem.steps)):
		for marker in base._PILLAR_BASE_MARKERS:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=[0.0, 0.0, 0.0],
				k_step=step_idx,
			)

	# FOI exports for ParaView/post-processing, mirroring base.set_weak_form_and_bcs's
	# own FOI list as closely as the theta design allows -- an earlier draft of this
	# function registered none of these, leaving the results time series with only
	# displacement/displacement_old, and no way to visualize fiber orientation in
	# ParaView or compare against the f0 (non-theta) case's own results file.
	# ``fiber_name``/``fiber_initial_name`` reuse base's own field-name strings
	# ("fiber_orientation"/"fiber_orientation_initial") on purpose: the reconstructed
	# f0(theta) vector then lands under the exact same FOI name the non-theta case
	# uses, so a single field-name lookup works against either results file (see
	# plot_fiber_orientation.py/plot_fiber_orientation_theta.py).
	problem.add_foi(
		name=user_inputs.theta_name, expr=problem.theta_subsol.subfunc, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_initial_name, expr=problem.theta_initial, fs=problem.sfoi_fs, update_type="project"
	)
	# Branch-collapsed, degrees-valued display angle + its cos(2*theta)/sin(2*theta)
	# companions -- see orientation_factory_methods_theta's module docstring,
	# section 4, and wrapped_theta_degrees's own docstring for why the raw
	# theta_name/theta_initial_name FOIs above are unsuitable for direct visual
	# inspection in ParaView (confirmed against a real screenshot showing no
	# visible large-scale pattern in the raw field, despite a clean reorganization
	# signal in the domain-averaged circular statistics). Added alongside the raw
	# FOIs, not instead of them.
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


def checkpoint_solution(
	problem: dolfin_mech.problems.Problem,
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> None:
	r"""Write the converged displacement and ``theta`` (not a vector ``f0``) to XDMF.

	``theta`` is a scalar DG0 field -- genuinely *simpler* to checkpoint/transfer
	than the existing vector ``f0`` (a single scalar per element instead of three
	components with a unit-norm constraint to preserve across the transfer). See
	``cut_to_core_theta.py`` for the Stage A -> Stage B transfer this checkpoint
	feeds.

	Args:
	    problem (dolfin_mech.problems.Problem): The converged Stage A problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Output path bundle.
	    user_inputs (UserInputs): Configuration dataclass.

	.. warning::
	    **Real-run fix, take 3.** With **two** subsols packed into one mixed
	    ``dolfin_mech`` solution space (``displacement_subsol`` + ``theta_subsol``,
	    unlike ``base``'s single-subsol problem), ``subsol.subfunc`` is a UFL
	    *split view* into the mixed function (a ``ListTensor`` for the vector
	    displacement, an ``Indexed`` scalar for ``theta``) -- not a standalone,
	    assignable ``dolfin.Function``. A real devcontainer run confirmed this:
	    ``fenicsoft.io.write_function_checkpoint`` calls ``function.rename(...)``,
	    which raised ``AttributeError: 'ListTensor' object has no attribute
	    'rename'``.

	    Take 1 used ``dolfin.project(subsol.subfunc, subsol.fs)``. That avoided
	    the crash but stalled a real parallel run at the very first JIT compile
	    of the brand-new projection form.

	    Take 2 switched to ``subsol.func_old`` (also a genuine, standalone
	    ``Function``, already used directly as a weak-form coefficient above --
	    ``U_old=...func_old``, ``theta_old=...func_old`` -- so it type-checks).
	    No new JIT, no crash -- but comparing the resulting checkpoint against
	    this run's own live results file
	    (``outputs_biaxial_theta/results/microtissue_biaxial_theta.xdmf``)
	    proved it **wrong**: the checkpointed ``theta`` field's mean/std
	    (0.034964 / 2.450767) matched the *second-to-last* converged step
	    (t=30, not t=130), i.e. exactly the previous grid's "current" value --
	    confirming ``func_old`` lags one converged step behind at the point
	    ``dolfin_mech`` writes/reads it, both mid-run (cross-checked against
	    Stage B's ``displacement``/``displacement_old`` FOI pair, same
	    signature) and, it turns out, still after the whole schedule finishes.
	    This one-step-stale checkpoint was silently feeding the *wrong* Stage A
	    state into ``cut_to_core_theta.py`` / Stage B.

	    **Take 3 (this one)**: ``dolfin_mech``'s own ``Problem.py`` (see
	    ``set_solution_functions``) builds a *third*, separate attribute per
	    subsol: ``subsol.func`` -- a genuine, standalone ``dolfin.Function``
	    distinct from both ``subfunc`` (the live UFL split view) and
	    ``func_old`` (the lagged previous-step copy). It is exactly the
	    "current converged step" counterpart to ``func_old``, and it is what
	    ``dolfin_mech`` itself already writes into the results file as the
	    plain ``"displacement"``/``"fiber_angle_theta"`` FOI (as opposed to
	    the ``"..._old"`` ones) -- which the same cross-check above confirmed
	    tracks the *current* step with **no lag** (0.034999 -> 0.034964 ->
	    0.034854 across t=0/30/130, matching the live ``subfunc`` values
	    exactly at every grid). Using ``subsol.func`` here needs no new JIT
	    compile (dolfin_mech already refreshes it internally) and no lag.
	"""
	displacement_copy = problem.displacement_subsol.func.copy(deepcopy=True)
	fenicsoft.io.write_function_checkpoint(
		displacement_copy,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf",
		name=user_inputs.displacement_name,
	)

	theta_copy = problem.theta_subsol.func.copy(deepcopy=True)
	fenicsoft.io.write_function_checkpoint(
		theta_copy,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_theta_name}.xdmf",
		name=user_inputs.theta_name,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Run Stage A (theta variant) end to end.

	Mirrors ``base.main``'s own structure (build mesh -> initialise problem ->
	assemble weak form -> solve -> checkpoint), substituting this module's own
	:func:`initialise_problem`/:func:`set_weak_form_and_bcs`/:func:`checkpoint_solution`.

	Args:
	    user_inputs (UserInputs): Configuration dataclass. Defaults to a fresh
	        instance.

	Returns:
	    bool: Whether the full load schedule converged.
	"""
	simulation_paths = base.build_mesh(user_inputs)
	mesh, domains_mf, boundaries_mf, points_mf = fenicsoft.io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)
	problem = set_weak_form_and_bcs(problem, boundaries_mf, user_inputs)

	success = base.solve_problem(problem, simulation_paths, user_inputs)
	if success:
		checkpoint_solution(problem, simulation_paths, user_inputs)
	return success


if __name__ == "__main__":
	import os

	main()
	os._exit(0)
