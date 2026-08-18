r"""Theta variant of the porous microtissue Stage A (BMT, all-clamped, poroelastic).

**Design draft, built proactively ahead of a real devcontainer run** -- see
``DESIGN.md`` in this folder for the full rationale and, crucially, for the
running log of every real-run bug the *monophasic* theta sibling
(``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars_theta/``)
already hit and fixed. Every one of those fixes is applied here from the
start, rather than waiting to rediscover them against this (structurally
similar, but poroelastic) problem:

- ``dolfin.atan_2`` does not exist -- use ``ufl_legacy.atan_2`` (already
  baked into the reused, unmodified ``orientation_factory_methods_theta.py``).
- ``dolfin_mech.core.NonlinearSolver``'s ``sol_tol`` list is indexed once per
  subsol, in registration order -- sized for **four** subsols here
  (``displacement_subsol``, ``pl_subsol``, ``phic_subsol``, ``theta_subsol``),
  not the porous sibling's three or the monophasic theta sibling's two.
- ``subsol.subfunc`` is a UFL split view (not a genuine ``dolfin.Function``)
  whenever more than one subsol is packed into the same mixed space --
  **every** demo in this repository now has more than one subsol, so this
  applies unconditionally here. ``.rename()``/``.set_allow_extrapolation()``
  calls use ``subsol.func`` (the genuine, dolfin_mech-refreshed-every-step,
  no-lag standalone ``Function``), never ``subsol.subfunc`` directly and
  never ``subsol.func_old`` (real-run data proved the latter lags exactly
  one converged step behind -- see the monophasic theta sibling's
  ``DESIGN.md``, section 9, for the full three-attempt post-mortem).
- The wall-clock ``HH:MM:SS`` timer already lives in
  ``playground_biaxial.solve_problem`` (this variant's own non-theta
  sibling, reused directly as ``base.solve_problem`` below) -- no separate
  change needed here.

This is a structural sibling of
``demos/smooth_muscle_cells/porous_hydrogel/microtissue_pillars/playground_biaxial.py``
(imported as ``base`` below and reused wherever nothing fiber-related
changes: geometry, mesh, passive/poro materials, proliferation gate, the
domain-restriction mechanism, the Stage A all-pillars-clamped Dirichlet
clamp, ``solve_problem``), replacing only the fiber-orientation machinery --
exactly the same substitution the monophasic theta sibling makes relative to
its own non-theta ``base``:

- ``base``'s known (non-subsol) ``dolfin.Function`` field ``problem.f0`` +
  ``fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`` QOI
  callback (staggered: runs *after* each converged Newton solve)
  -> a genuine scalar DG0 subsol ``problem.theta_subsol`` +
  ``orientation_factory_methods_theta.ThetaRelaxation`` operator (monolithic:
  contributes directly to the same residual/Jacobian as displacement,
  liquid pressure, and cell fraction).
- ``base.build_fiber_field``'s random planar vector field -> the same random
  field, converted to its scalar angle via
  ``orientation_factory_methods_theta.theta_from_planar_vector`` for the
  ``theta_subsol``'s initial condition (so both variants start from the
  *same* physical initial fiber distribution).
- ``ActiveParams.f0=problem.f0`` (a ``dolfin.Function``)
  -> ``ActiveParams.f0=orientation_factory_methods_theta.f0_from_theta(problem.theta_subsol.subfunc)``
  (a UFL expression built from the subsol) -- no change needed to
  ``fenicsoft.materials.cell.active.aniso.law`` itself, since ``Parameters.f0`` is
  already typed ``UflExpr``, not ``dolfin.Function``.

Everything else (poroelastic governing equations, domain restriction without
``multiphenics``, the proliferation gate, ``active_f_max``/two-step
ramp/hold schedule, the Stage A all-pillars-clamped Dirichlet BC) is
inherited unchanged from ``base`` -- see that module's own docstring for the
full poroelastic rationale, not repeated here.

.. warning::
    **Design draft -- not yet run against a real devcontainer.** Verified
    only via ``ruff check``, ``ruff format --diff``, and ``py_compile`` (no
    ``dolfin``/``dolfin_mech`` available in the sandbox this was authored
    in). Expect a first real run to surface issues even with every known
    fix pre-applied -- per this whole issue's established workflow, diagnose
    from the real traceback rather than guessing further ahead of time.

.. warning::
    **Activation gating not yet resolved** (same open question as the
    monophasic theta sibling, see its own ``DESIGN.md``, section 6):
    ``ThetaRelaxation``'s ``activation`` argument is passed as a plain
    ``dolfin.Constant(1.0)`` below, not the active material's own
    time-varying activation level. Likely wrong during the ramp phase;
    revisit together with the monophasic sibling's identical TODO.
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

_POROUS_DEMO_DIR = _DEMO_DIR.parent / "microtissue_pillars"
if str(_POROUS_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_POROUS_DEMO_DIR))

import playground_porous_biaxial as base  # noqa: E402 #type: ignore

import fenicsoft.materials.orientation_factory_methods_theta as theta_mod  # noqa: E402
import fenicsoft.operators.cell.rotation.theta_relaxation as theta_op  # noqa: E402

comm = dolfin.MPI.comm_world


@dataclass(slots=True, frozen=True)
class UserInputs(base.UserInputs):  # type: ignore
	"""Configuration for the theta variant of the porous Stage A.

	Re-declared as its own dataclass, mirroring
	``playground_uniaxial_release.UserInputs``'s (and the monophasic theta
	sibling's own) established pattern for subclassing a frozen+slotted
	dataclass. Overrides only the output naming and the new
	``theta``-specific field names; every geometry/poro-material/fiber/
	activation/remodeling field -- including ``active_f_max``,
	``remodel_tau``, and ``steps`` -- is inherited unchanged from
	:class:`base.UserInputs`, so it also tracks ``base.UserInputs``'s
	*current* value for each of those automatically (plain Python dataclass
	field inheritance, exactly like the monophasic theta sibling's own
	``UserInputs``).

	Attributes:
	    project_prefix (Path): Root directory for this variant's own outputs,
	        kept separate from ``base``'s ``outputs_biaxial_porous`` so the
	        two variants never overwrite each other's results.
	    stem_name (str): Base filename for this variant's own output files.
	    theta_name (str): Name given to the scalar fiber-angle subsol and its FOI.
	    theta_family (str): Finite element family for ``theta`` (must be a
	        cell-wise constant space, matching the existing vector ``f0``'s own
	        DG0 space -- see ``orientation_factory_methods_theta``'s module
	        docstring, section 1).
	    theta_degree (int): Polynomial degree for ``theta`` (0 for DG0).
	    checkpoint_theta_name (str): File stem for ``theta``'s own exact-restart
	        checkpoint, replacing ``base.UserInputs.checkpoint_fiber_name``
	        (this variant checkpoints the scalar angle, not the vector ``f0``).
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
	        circular statistics, taken from the monophasic theta sibling's own
	        converged Stage B run). Added alongside ``theta_name``, not
	        instead of it: the raw, unwrapped subsol remains the genuine
	        solved unknown, used as-is for checkpointing and every
	        weak-form/QOI computation elsewhere in this demo.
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
	        carries three entries (displacement, ``p_l``, ``Phi_c``), correct for
	        its own three-subsol problem -- but this variant's problem has
	        **four** subsols (displacement, ``p_l``, ``Phi_c``, then ``theta``
	        registered last, see :func:`initialise_problem`), so a fourth
	        tolerance entry is required or ``self.sol_tol[k_subsol]`` raises
	        ``IndexError`` for ``k_subsol=3`` (theta) the moment Newton's exit
	        test runs -- exactly the failure mode the monophasic theta sibling
	        hit for real with an under-sized list. The new entry reuses
	        displacement's own ``1e-6`` value as an untuned placeholder (theta
	        is a dimensionless angle in radians, not a length in meters, so the
	        "right" tolerance is not necessarily the same order of magnitude).
	"""

	project_prefix: Path = Path("./outputs_biaxial_porous_theta")
	stem_name: str = "microtissue_biaxial_porous_theta"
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
	# [displacement, p_l, Phi_c, theta] -- order matches subsol registration
	# order in initialise_problem. See the solver_parameters docstring above
	# for why base.UserInputs's 3-entry list (correct for its own 3-subsol
	# problem) would crash here with 4 subsols.
	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6, 1e-6, 1e-6, 1e-6],  # theta entry untuned -- see docstring above.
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
	"""Initialize the poromechanical problem with ``theta`` as a fourth, genuine scalar subsol.

	Mirrors ``base.initialise_problem`` for the three poro subsols
	(displacement, ``p_l``, ``Phi_c``) exactly, then adds ``theta`` as a
	fourth subsol in place of ``base``'s known (non-subsol) ``f0``/
	``f0_initial`` fields -- seeded from the *same* random planar field
	``base.build_fiber_field`` builds (converted to its angle via
	:func:`orientation_factory_methods_theta.theta_from_planar_vector`), so
	both variants start from an identical initial fiber distribution.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh (from ``base.build_mesh``).
	    domains_mf (dolfin.MeshFunction): Subdomain (volume) markers.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    points_mf (dolfin.MeshFunction): Point markers (unused here).
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem with **four**
	    subsols (displacement, ``p_l``, ``Phi_c``, theta), the known
	    ``proliferation_gate`` field, and a persistent, never-mutated
	    ``problem.theta_initial`` snapshot (for FOI comparison, mirroring
	    ``base``'s own ``problem.f0_initial``), ready for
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
	problem.pl_subsol = problem.add_scalar_subsol(
		name=user_inputs.pressure_name,
		family=user_inputs.pressure_family,
		degree=user_inputs.pressure_degree,
		init_val=0.0,
	)
	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=user_inputs.cell_fraction_degree,
		init_val=user_inputs.phi_c_init,
	)

	# Seed theta from the same random-planar-field construction base.build_fiber_field
	# uses for f0, so both variants share an identical initial fiber distribution.
	f0_initial_vector, _ = base.build_fiber_field(mesh, user_inputs)
	theta_init_expr = theta_mod.theta_from_planar_vector(f0_initial_vector)
	theta_space = dolfin.FunctionSpace(mesh, user_inputs.theta_family, user_inputs.theta_degree)
	theta_init_fun = dolfin.project(theta_init_expr, theta_space)

	# theta registered last: [displacement, p_l, Phi_c, theta] -- matches
	# UserInputs.solver_parameters["sol_tol"]'s own ordering, see that
	# field's docstring.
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
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	# Two dolfin_mech load steps, identical schedule to base -- see
	# base.UserInputs.steps docstring.
	for step in user_inputs.steps:
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt)

	problem.proliferation_gate = base.build_proliferation_gate_field(mesh, user_inputs)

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
	r"""Build the gel/pillar materials, with ``f0`` sourced from the ``theta`` subsol.

	Identical to ``base.build_materials`` -- including the **solved**,
	current (Eulerian) cell fraction weight
	``problem.phic_subsol.subfunc / problem.kinematics.J`` (unchanged,
	unrelated to the fiber-orientation substitution) -- except
	``ActiveParams.f0`` is now
	``orientation_factory_methods_theta.f0_from_theta(problem.theta_subsol.subfunc)``,
	a UFL expression built from the solved ``theta`` subsol, instead of the
	known ``dolfin.Function`` ``problem.f0``. No change to
	:mod:`fenicsoft.materials.cell.active.aniso.law` itself is needed (its
	``Parameters.f0`` is already typed ``UflExpr``).

	Args:
	    problem (dolfin_mech.problems.Problem): The problem built by
	        :func:`initialise_problem`.
	    user_inputs (UserInputs): Configuration dataclass.
	    activation_configs (Optional[Sequence[Any]]): Override for the active
	        material's per-step ``ActivePowerConfig`` schedule, mirroring
	        ``base.build_materials``'s own parameter of the same name. Defaults
	        to Stage A's own two-step ramp/hold schedule. Passed explicitly by
	        ``playground_uniaxial_release_theta.set_weak_form_and_bcs`` to
	        instead get a single ``ActivePowerConfig.constant(k_step=0, ...)``
	        -- Stage B has only one load step and inherits Stage A's already
	        fully activated state.

	Returns:
	    tuple: ``(gel_material, pillar_material, active_material)``.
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

	# Eulerian (current) cell fraction, pulled forward from the solved,
	# reference-configuration Phi_c subsol -- identical to base.build_materials.
	phi_c_eulerian = problem.phic_subsol.subfunc / problem.kinematics.J

	f0_expr = theta_mod.f0_from_theta(problem.theta_subsol.subfunc)
	active_params = ActiveParams(
		phi_c=phi_c_eulerian,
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
	r"""Assemble the poromechanical weak form, ``ThetaRelaxation``, and every BC/pin.

	Identical to ``base.set_weak_form_and_bcs`` for the ``HyperElasticity``
	operators (gel + pillar, everywhere), the poro physics
	(``FluidStress``/``DarcyGradient``/``ChangeRate`` x2/``IsotropicDiffusion``/
	``SaturatedProliferation``, restricted to gel markers only -- see
	``base``'s own module docstring, section 4, for the domain-restriction
	rationale, unchanged here), the mechanical/hydraulic/pinning BCs, and the
	``k_step`` convention (one operator/constraint per ``step_idx`` in
	``range(len(problem.steps))``, already ``base``'s own established
	pattern for its two-step ramp/hold schedule -- unlike the monophasic
	theta sibling's Stage A, no k_step wiring fix is needed here since
	``base`` already loops correctly). The fiber-remodeling QOI callback is
	replaced by a :class:`orientation_factory_methods_theta.ThetaRelaxation`
	operator, registered per (marker, step) over the *whole* mesh (gel and
	pillar markers) exactly like the ``HyperElasticity`` operators -- ``theta``
	is a genuine subsol defined everywhere (mirroring ``problem.f0``'s own
	whole-mesh scope in ``base``), so it needs a well-posed equation
	everywhere, including inside the (purely passive, otherwise
	fiber-oblivious) pillar elements.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The fully configured problem, with all
	    material/poro operators, the monolithic ``ThetaRelaxation`` operator,
	    every BC/pin, and diagnostic QOIs/FOIs registered.
	"""
	gel_material, pillar_material, _active_material = build_materials_theta(problem, user_inputs)
	geometry = base.build_geometry(user_inputs)
	all_pillar_centers = [(x, y) for x, y, _ in geometry.pillar_centers()]

	gel_free_surface = base.GelFreeSurface(
		pillar_centers=all_pillar_centers,
		lid_radius=geometry.pillar_lid_radius,
		shaft_radius=geometry.pillar_radius,
		gel_top_z=geometry.gel_thickness_z,
		x_bounds=(0.0, geometry.total_length_x),
		y_bounds=(0.0, geometry.width_y),
	)
	pillar_interior = base.PillarInterior(pillar_centers=all_pillar_centers, radius=geometry.pillar_lid_radius)

	conductivity = user_inputs.hydraulic_conductivity_tensor
	proliferation_rate = user_inputs.prol_coeff * problem.proliferation_gate

	for step_idx in range(len(problem.steps)):
		# --- Momentum balance: everywhere (gel + pillars). ---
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

		# --- Poro physics: gel markers ONLY (see base's own module docstring,
		# section 4) -- identical wiring to base.set_weak_form_and_bcs. ---
		for marker in base._GEL_MARKERS:
			gel_dv = problem.dV(int(marker))

			problem.add_operator(
				fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress(
					kinematics=problem.kinematics,
					function=problem.pl_subsol.subfunc,
					phi_c=problem.phic_subsol.subfunc,
					test=problem.displacement_subsol.dsubtest,
					measure=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				fenicsoft.operators.DarcyGradient(
					function=problem.pl_subsol.subfunc,
					test=problem.pl_subsol.dsubtest,
					conductivity=conductivity,
					dx=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				fenicsoft.operators.ChangeRate(
					function=problem.kinematics.J,
					function_old=problem.kinematics.J_old,
					test=problem.pl_subsol.dsubtest,
					dx=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				fenicsoft.operators.ChangeRate(
					function=problem.phic_subsol.subfunc,
					function_old=problem.phic_subsol.func_old,
					test=problem.phic_subsol.dsubtest,
					dx=gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				fenicsoft.operators.cell.IsotropicDiffusion(
					problem.phic_subsol.subfunc,
					problem,
					user_inputs.cellular_diffusion,
					problem.phic_subsol.dsubtest,
					gel_dv,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				fenicsoft.operators.cell.SaturatedProliferation(
					problem.phic_subsol.subfunc,
					proliferation_rate,
					user_inputs.phi_c_max,
					problem.phic_subsol.dsubtest,
					gel_dv,
				),
				k_step=step_idx,
			)

		# --- Monolithic remodeling: one ThetaRelaxation operator per (marker,
		# step), covering the whole mesh (gel + pillar markers) since theta is
		# defined everywhere -- see this function's own docstring. ---
		for marker in (*base._GEL_MARKERS, *base._PILLAR_MARKERS):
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

		# --- Mechanical BC: every pillar base clamped. ---
		for marker in base._PILLAR_BASE_MARKERS:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=int(marker),
				val=[0.0, 0.0, 0.0],
				k_step=step_idx,
			)

		# --- Hydraulic BC: p_l = 0 on the gel's own free surface. ---
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domain=gel_free_surface,
			val=0.0,
			k_step=step_idx,
		)

		# --- Regularizing pins: p_l = Phi_c = 0 strictly inside the pillar
		# footprint. ---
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
		return _active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	# subsol.func (not subfunc, not func_old) -- see the module docstring's
	# opening summary for the full real-run rationale.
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

	# FOI exports for ParaView/post-processing, mirroring base's own FOI list
	# as closely as the theta design allows -- fiber_name/fiber_initial_name
	# reuse base's own field-name strings so the reconstructed f0(theta)
	# vector lands under the exact same FOI name the non-theta case uses.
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
	# inspection in ParaView. Added alongside the raw FOIs, not instead of them.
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


def checkpoint_solution(
	problem: dolfin_mech.problems.Problem,
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> None:
	r"""Write the converged displacement, pressure, cell-fraction, and ``theta`` fields as checkpoints.

	Identical role to ``base.checkpoint_solution``, with ``theta`` (a scalar
	DG0 field) replacing the vector ``f0`` checkpoint -- genuinely simpler to
	checkpoint/transfer (a single scalar per element instead of three
	components with a unit-norm constraint to preserve across the transfer).
	See ``cut_to_core_theta.py`` for the Stage A -> Stage B transfer this
	checkpoint feeds.

	Args:
	    problem (dolfin_mech.problems.Problem): The converged Stage A problem.
	    simulation_paths (fenicsoft.io.SimulationPaths): Output path bundle.
	    user_inputs (UserInputs): Configuration dataclass.

	.. warning::
	    Uses ``subsol.func`` for every checkpoint, not ``subsol.subfunc``
	    (a UFL split view with 4 subsols -- ``.rename()`` would raise
	    ``AttributeError: 'ListTensor'/'Indexed' object has no attribute
	    'rename'``) and not ``subsol.func_old`` (proven, via real-run XDMF/H5
	    data on the monophasic theta sibling, to lag exactly one converged
	    step behind). See this module's own opening docstring and the
	    monophasic sibling's ``DESIGN.md``, section 9, for the full
	    three-attempt post-mortem this is ported from.
	"""
	fenicsoft.io.write_function_checkpoint(
		problem.displacement_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf",
		name=user_inputs.displacement_name,
	)
	fenicsoft.io.write_function_checkpoint(
		problem.pl_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_pressure_name}.xdmf",
		name=user_inputs.pressure_name,
	)
	fenicsoft.io.write_function_checkpoint(
		problem.phic_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_cell_fraction_name}.xdmf",
		name=user_inputs.cell_fraction_name,
	)
	fenicsoft.io.write_function_checkpoint(
		problem.theta_subsol.func,
		simulation_paths.results_folder / f"{user_inputs.checkpoint_theta_name}.xdmf",
		name=user_inputs.theta_name,
	)


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Run the porous Stage A (theta variant) end to end.

	Mirrors ``base.main``'s own structure (build mesh -> initialise problem ->
	assemble weak form -> solve -> checkpoint), substituting this module's own
	:func:`initialise_problem`/:func:`set_weak_form_and_bcs`/:func:`checkpoint_solution`
	and reusing ``base.solve_problem`` directly (already carries the
	``HH:MM:SS`` wall-clock timer).

	Args:
	    user_inputs (UserInputs): Configuration dataclass. Defaults to a
	        fresh instance.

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
