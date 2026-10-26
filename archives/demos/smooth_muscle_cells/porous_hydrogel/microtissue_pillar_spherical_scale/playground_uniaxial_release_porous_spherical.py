r"""Stage B, porous microtissue-pillars demo: pillar release with poromechanics + fiber remodeling.

Standalone from the monophasic demo (imports nothing from
``playground_uniaxial_release_spherical.py``), but reuses this *porous*
package's own Stage A module (:mod:`playground_biaxial_porous_spherical`) for
the shared ``UserInputs`` base, material builder, and marker tuples -- that is
internal reuse within this porous package, not a dependency on the
monophasic demo.

Mirrors Stage A's own weak form and BC treatment, restricted to a single
``GEL_CORE``/``PILLAR_CORE`` pair (the CORE-only submesh cut in
``cut_to_core_porous_spherical.py``), and seeds all **five** persistent state
variables (:math:`\mathbf{u}_s, \theta, \varphi, p_l, \Phi_c`) from that cut's
own transferred checkpoints. See
:mod:`playground_biaxial_porous_spherical`'s own module docstring for the
full physical picture and the :math:`p_l`/:math:`\Phi_c`-in-the-pillars
rationale, unchanged here.

Nondimensionalization mirrors Stage A's own (playground_biaxial_porous_spherical's own module
docstring, section "10. Nondimensionalization") exactly: whenever
:attr:`UserInputs.nondimensionalize` is True, :func:`main` rescales the CORE submesh's own
coordinates and the two SI-valued seeded prestate fields (:math:`\mathbf u_{s0},p_{l0}`) to hat
units, and :func:`set_weak_form_and_bcs` applies the identical ``scale_factor`` (value-preserving
factor / row normalization :math:`\mathcal N`) to every operator it shares with Stage A -- both
stages solve the same dimensionless system, and every exported QOI/FOI is redimensionalized back
to physical SI before export, unchanged from Stage A's own treatment.

Known Stage A/Stage B asymmetry: Stage A's own :math:`\Phi_c`-interface coupling
(``InterfaceResistance``, active there) is commented out here (both the hard-Dirichlet and soft
``InterfaceResistance`` alternatives) -- a pre-existing BC/physics modeling choice, not a
nondimensionalization gap; see :func:`set_weak_form_and_bcs`'s own commented blocks. Left as-is
pending an explicit decision on which interface treatment Stage B itself should use.
"""

import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, Tuple, Union

import cell_fraction_porous
import dolfin
import dolfin_mech
import permeability
import playground_biaxial_porous_spherical as stage_a

import fenicsoft
import fenicsoft.materials.orientation.spherical as spherical_mod
import fenicsoft.operators.cell as cell_ops
import fenicsoft.operators.cell.rotation.orientation_change as orientation_change_op
# Archived law: import it from the repository root (archives/ is not installed).
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
if _REPO_ROOT not in sys.path:
	sys.path.insert(0, _REPO_ROOT)
from archives.src.fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig  # noqa: E402
from fenicsoft.mesh_geometries.microtissue_pillars import MicrotissuePillarsMarker

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

_GEL_CORE = MicrotissuePillarsMarker.GEL_CORE
_PILLAR_CORE = MicrotissuePillarsMarker.PILLAR_CORE
_PILLAR_BASE_CORE = MicrotissuePillarsMarker.PILLAR_BASE_CORE
_SIDE_PILLARS_CORE = MicrotissuePillarsMarker.SIDE_PILLARS_CORE
_GEL_ENVELOPE_MARKERS = stage_a._GEL_ENVELOPE_MARKERS  # type: ignore[reportPrivateUsage] # FRONT/BACK/TOP/BOTTOM_GEL still apply to GEL_CORE.


@dataclass(slots=True, frozen=True)
class UserInputs(stage_a.UserInputs):
	"""Configuration for the Stage B porous (core-only, triphasic) simulation.

	Every field is inherited unchanged from
	:class:`playground_biaxial_porous_spherical.UserInputs` except the output
	naming, the step/activation schedule (a single uniaxial-hold step), and
	``xdmf_write_period`` (a scalar ``TimeInterval`` here, not Stage A's ramp/hold pair --
	see the comment on that field, below).
	"""

	project_prefix: Path = Path("./outputs_uniaxial_release_porous_spherical")
	stem_name: str = "microtissue_uniaxial_release_porous_spherical"
	stem_mesh_name: str = "microtissue_uniaxial_release_porous_spherical_mesh"
	steps: Sequence[Any] = field(
		default_factory=lambda: (
			# fenicsoft.integration.Step(duration=42000.0, init_dt=30.0, min_dt=1.0, max_dt=100, min_simu_seconds=3 * 3600),
			fenicsoft.integration.Step(duration=60.0, init_dt=30.0, min_dt=20.0),
		)
	)
	activation_configs: Sequence[Any] = field(default_factory=lambda: [ActivePowerConfig.constant(k_step=0, value=1.0)])
	# Overrides stage_a.UserInputs.xdmf_write_period's own per-step pair: this stage has only a
	# single registered step (steps above -- a uniaxial hold under the same dt acceleration/
	# deceleration as Stage A's own plateau, duration=42000.0 s), so a scalar period applies
	# uniformly to that one step, not a per-step sequence of length one.
	xdmf_write_period: Union[int, fenicsoft.integration.TimeInterval] = fenicsoft.integration.TimeInterval(840.0)


def load_core_submesh_and_prestate(
	simulation_paths: fenicsoft.io.SimulationPaths, user_inputs: UserInputs
) -> Tuple[
	dolfin.Mesh,
	dolfin.MeshFunction,
	dolfin.MeshFunction,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
]:
	"""Load the CORE submesh and all five transferred prestate fields.

	Returns:
	    Tuple: ``(submesh, sub_domains_mf, sub_boundaries_mf, u_s0, theta0, phi0, p_l0, phi_c0)``.

	Raises:
	    FileNotFoundError: If ``cut_to_core_porous_spherical.py`` has not been run yet.
	"""
	mesh_base_path = simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	submesh, sub_domains_mf, sub_boundaries_mf, _ = fenicsoft.io.load_mesh_data(mesh_base_path)

	def _read(space: dolfin.FunctionSpace, stem: str, name: str) -> dolfin.Function:
		func = dolfin.Function(space)
		checkpoint = simulation_paths.mesh_folder / f"{stem}.xdmf"
		if not checkpoint.exists():
			raise FileNotFoundError(
				f"CORE checkpoint not found: {checkpoint}. Run cut_to_core_porous_spherical.py first."
			)
		fenicsoft.io.read_function_checkpoint(func, checkpoint, name=name)
		func.rename(name, name)
		return func

	disp_space = dolfin.VectorFunctionSpace(submesh, user_inputs.displacement_family, user_inputs.displacement_degree)
	u_s0 = _read(disp_space, user_inputs.checkpoint_displacement_name, user_inputs.displacement_name)

	theta_space = dolfin.FunctionSpace(submesh, user_inputs.theta_family, user_inputs.theta_degree)
	theta0 = _read(theta_space, user_inputs.checkpoint_theta_name, user_inputs.theta_name)

	phi_space = dolfin.FunctionSpace(submesh, user_inputs.phi_family, user_inputs.phi_degree)
	phi0 = _read(phi_space, user_inputs.checkpoint_phi_name, user_inputs.phi_name)

	pressure_degree = user_inputs.displacement_degree - 1
	pressure_space = dolfin.FunctionSpace(submesh, user_inputs.pressure_family, pressure_degree)
	p_l0 = _read(pressure_space, user_inputs.checkpoint_pressure_name, user_inputs.pressure_name)

	phic_space = dolfin.FunctionSpace(submesh, user_inputs.cell_fraction_family, pressure_degree)
	phi_c0 = _read(phic_space, user_inputs.checkpoint_cell_fraction_name, user_inputs.cell_fraction_name)

	return submesh, sub_domains_mf, sub_boundaries_mf, u_s0, theta0, phi0, p_l0, phi_c0


def initialise_problem(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	initial_displacement: dolfin.Function,
	initial_theta: dolfin.Function,
	initial_phi: dolfin.Function,
	initial_pressure: dolfin.Function,
	initial_phi_c: dolfin.Function,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize Stage B's porous problem, seeding all six subsols from Stage A's prestate."""
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh=submesh, define_facet_normals=True)
	problem.set_measures(domains=sub_domains_mf, boundaries=sub_boundaries_mf, points=None)

	displacement_fe = dolfin.VectorElement(
		family=user_inputs.displacement_family, cell=submesh.ufl_cell(), degree=user_inputs.displacement_degree
	)
	problem.displacement_subsol = problem.add_subsol(
		name=user_inputs.displacement_name, fe=displacement_fe, init_fun=initial_displacement
	)

	problem.theta_subsol = problem.add_scalar_subsol(
		name=user_inputs.theta_name,
		family=user_inputs.theta_family,
		degree=user_inputs.theta_degree,
		init_fun=initial_theta,
	)
	problem.phi_subsol = problem.add_scalar_subsol(
		name=user_inputs.phi_name,
		family=user_inputs.phi_family,
		degree=user_inputs.phi_degree,
		init_fun=initial_phi,
	)
	problem.theta_initial = dolfin.Function(initial_theta.function_space())
	problem.theta_initial.assign(initial_theta)
	problem.theta_initial.rename(user_inputs.theta_initial_name, user_inputs.theta_initial_name)
	problem.phi_initial = dolfin.Function(initial_phi.function_space())
	problem.phi_initial.assign(initial_phi)
	problem.phi_initial.rename(user_inputs.phi_initial_name, user_inputs.phi_initial_name)

	problem.pressure_degree = user_inputs.displacement_degree - 1
	problem.pl_subsol = problem.add_scalar_subsol(
		name=user_inputs.pressure_name,
		family=user_inputs.pressure_family,
		degree=problem.pressure_degree,
		init_fun=initial_pressure,
	)

	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=problem.pressure_degree,
		init_fun=initial_phi_c,
	)

	cell_fraction_porous.validate_gel_saturation(user_inputs.phi_s_gel_init, user_inputs.phi_c_init)
	phi_s0_field = cell_fraction_porous.build_initial_phi_s0_field(
		submesh, sub_domains_mf, [int(_PILLAR_CORE)], user_inputs.phi_s_gel_init, name=user_inputs.phi_s0_name
	)
	problem.phi_s0 = phi_s0_field

	problem.phis_subsol = problem.add_scalar_subsol(
		name=user_inputs.substrate_smoothed_name,
		family=user_inputs.substrate_smoothed_family,
		degree=problem.pressure_degree,
		init_val=user_inputs.phi_s_gel_init,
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

	for step_idx, step in enumerate(user_inputs.steps):
		problem.add_step(Deltat=step.duration, dt_ini=step.init_dt, dt_min=step.min_dt, dt_max=step.max_dt)
		if step.min_simu_seconds is not None:
			problem.steps[step_idx].min_simu_seconds = step.min_simu_seconds

	problem.k_l_scalar = permeability.build_hydraulic_conductivity_scalar_field(
		submesh,
		sub_domains_mf,
		[int(_PILLAR_CORE)],
		user_inputs.hydraulic_conductivity_scalar,
		pillar_permeability_ratio=user_inputs.pillar_permeability_ratio,
		name=user_inputs.hydraulic_conductivity_name,
	)
	problem.k_l_tensor = permeability.as_isotropic_conductivity_tensor(problem.k_l_scalar)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem, sub_boundaries_mf: dolfin.MeshFunction, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Assemble the single-gel/single-pillar poromechanical weak form and the release clamp.

	Mirrors Stage A's own set_weak_form_and_bcs exactly (playground_biaxial_porous_spherical's own
	construction-site comment there, module docstring section "10. Nondimensionalization"): every
	operator below whose scale_factor is not identically 1.0 gets value_preserving_factor / N_row,
	so both stages solve the identical dimensionless system.
	"""
	length_scale = user_inputs.scales.length if user_inputs.nondimensionalize else 1.0
	stress_scale = user_inputs.scales.stress if user_inputs.nondimensionalize else 1.0
	time_scale = user_inputs.scales.time if user_inputs.nondimensionalize else 1.0

	gel_material, pillar_material, active_material = stage_a.build_materials(problem, user_inputs)

	operator_darcy_gradient = fenicsoft.operators.DarcyGradient(
		function=problem.pl_subsol.subfunc,
		test=problem.pl_subsol.dsubtest,
		conductivity=problem.k_l_tensor,
		dx=problem.dV,
		# Value-preserving: 2 grad()s (function, test) -> L0**2; dx -> 1/L0**3; function=p_hat
		# -> 1/mu0. Net 1/(mu0*L0); value-preserving factor = mu0*L0. Row R_p, N_p =
		# mu0*L0**3/t0; final scale_factor = (mu0*L0)/N_p = t0/L0**2.
		scale_factor=time_scale / length_scale**2,
	)
	# --- Darcy consolidation solved quasi-statically -- see
	# playground_biaxial_porous_spherical's own construction-site comment for the full rationale;
	# uncomment to restore the transient term if a future case needs it. If uncommented, add
	# scale_factor=time_scale / stress_scale (same row/derivation as Stage A's own
	# operator_change_rate_p).
	# operator_change_rate_p = fenicsoft.operators.ChangeRate(
	# 	function=problem.kinematics.J,
	# 	function_old=problem.kinematics.J_old,
	# 	test=problem.pl_subsol.dsubtest,
	# 	dx=problem.dV,
	# )
	# P_f = -(J - Phi_c) p_l F^-T -- see playground_biaxial_porous_spherical's own module docstring.
	operator_liquid_stress = fenicsoft.operators.fluid_stress.triphasic.pk1.FluidStress(
		kinematics=problem.kinematics,
		function=problem.pl_subsol.subfunc,
		phi_c=problem.phic_subsol.subfunc,
		test=problem.displacement_subsol.dsubtest,
		measure=problem.dV,
		# Value-preserving: 1 grad() (test) -> L0; measure=dV -> 1/L0**3; function=p_hat ->
		# 1/mu0. Net 1/(mu0*L0**2); value-preserving factor = mu0*L0**2. Row R_u, N_u =
		# mu0*L0**3; final scale_factor = (mu0*L0**2)/N_u = 1/L0.
		scale_factor=1.0 / length_scale,
	)
	operator_phis_projection = cell_ops.SubstrateProjection(
		phi_s_func=problem.phis_subsol.subfunc,
		test_phi_s=problem.phis_subsol.dsubtest,
		kin_j=problem.kinematics.J,
		phi_s0=problem.phi_s0,
		measure=problem.dV,
		# Value-preserving: no grad(); measure -> 1/L0**3 (phi_s_func/phi_s0/J all
		# unrescaled/physical-exact); value-preserving factor = L0**3. Row R_s, N_s = L0**3;
		# final scale_factor = L0**3/N_s = 1 -- the row normalization exactly cancels the
		# value-preserving factor for this operator.
		scale_factor=1.0,
	)

	for step_idx in range(len(problem.steps)):
		problem.add_operator(
			fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
				disp=problem.displacement_subsol.subfunc,
				disp_test=problem.displacement_subsol.dsubtest,
				material=gel_material,
				measure=problem.dV(int(_GEL_CORE)),
				k_step=step_idx,
				# Value-preserving: 1 grad() (via derivative(F, disp, disp_test)); measure ->
				# 1/L0**3. Net 1/L0**2; value-preserving factor = L0**2 (pk1 is already
				# physical-exact, built from F/J/C). Row R_u, N_u = mu0*L0**3; final
				# scale_factor = L0**2/N_u = 1/(mu0*L0).
				scale_factor=1.0 / (stress_scale * length_scale),
			),
			k_step=step_idx,
		)
		# --- Gel-only R_c and its own R_p flux contributions (single GEL_CORE measure). ---
		problem.add_operator(
			cell_ops.SaturatedHaptotaxisFluxSmooth(
				problem.phic_subsol.subfunc,
				problem.phis_subsol.subfunc,
				user_inputs.rho_s,
				problem,
				user_inputs.hapt_coeff,
				user_inputs.phi_c_max,
				problem.pl_subsol.dsubtest,
				problem.dV(int(_GEL_CORE)),
				# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
				# Net 1/L0; value-preserving factor = L0. Row R_p, N_p = mu0*L0**3/t0; final
				# scale_factor = L0/N_p = t0/(mu0*L0**2).
				scale_factor=time_scale / (stress_scale * length_scale**2),
			),
			k_step=step_idx,
		)
		problem.add_operator(
			cell_ops.IsotropicDiffusion(
				problem.phic_subsol.subfunc,
				problem,
				user_inputs.cellular_diffusion,
				problem.pl_subsol.dsubtest,
				problem.dV(int(_GEL_CORE)),
				# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
				# Net 1/L0; value-preserving factor = L0. Row R_p, N_p = mu0*L0**3/t0; final
				# scale_factor = L0/N_p = t0/(mu0*L0**2).
				scale_factor=time_scale / (stress_scale * length_scale**2),
			),
			k_step=step_idx,
		)
		problem.add_operator(
			fenicsoft.operators.ChangeRate(
				function=problem.phic_subsol.subfunc,
				function_old=problem.phic_subsol.func_old,
				test=problem.phic_subsol.dsubtest,
				dx=problem.dV(int(_GEL_CORE)),
				# Value-preserving: no grad(); dx -> 1/L0**3 (Phi_c is unrescaled/dimensionless);
				# value-preserving factor = L0**3. Row R_c (gel), N_c = L0**3/t0; final
				# scale_factor = L0**3/N_c = t0.
				scale_factor=time_scale,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			cell_ops.SaturatedProliferation(
				problem.phic_subsol.subfunc,
				user_inputs.prol_coeff,
				user_inputs.phi_c_max,
				problem.phic_subsol.dsubtest,
				problem.dV(int(_GEL_CORE)),
				# Value-preserving: no grad(); dx -> 1/L0**3; value-preserving factor = L0**3.
				# Row R_c (gel), N_c = L0**3/t0; final scale_factor = L0**3/N_c = t0.
				scale_factor=time_scale,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			cell_ops.SaturatedHaptotaxisFluxSmooth(
				problem.phic_subsol.subfunc,
				problem.phis_subsol.subfunc,
				user_inputs.rho_s,
				problem,
				user_inputs.hapt_coeff,
				user_inputs.phi_c_max,
				problem.phic_subsol.dsubtest,
				problem.dV(int(_GEL_CORE)),
				# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
				# Net 1/L0; value-preserving factor = L0. Row R_c (gel), N_c = L0**3/t0; final
				# scale_factor = L0/N_c = t0/L0**2.
				scale_factor=time_scale / length_scale**2,
			),
			k_step=step_idx,
		)
		problem.add_operator(
			cell_ops.IsotropicDiffusion(
				problem.phic_subsol.subfunc,
				problem,
				user_inputs.cellular_diffusion,
				problem.phic_subsol.dsubtest,
				problem.dV(int(_GEL_CORE)),
				# Value-preserving: 2 grad()s (inside Q, and test) -> L0**2; measure -> 1/L0**3.
				# Net 1/L0; value-preserving factor = L0. Row R_c (gel), N_c = L0**3/t0; final
				# scale_factor = L0/N_c = t0/L0**2.
				scale_factor=time_scale / length_scale**2,
			),
			k_step=step_idx,
		)

		problem.add_operator(
			fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
				disp=problem.displacement_subsol.subfunc,
				disp_test=problem.displacement_subsol.dsubtest,
				material=pillar_material,
				measure=problem.dV(int(_PILLAR_CORE)),
				k_step=step_idx,
				# Same derivation as the gel HyperElasticity instance above: final scale_factor =
				# 1/(mu0*L0).
				scale_factor=1.0 / (stress_scale * length_scale),
			),
			k_step=step_idx,
		)
		# Phi_c forced to 0 over the whole pillar interior (CG1-safe, see cell_fraction_porous).
		problem.add_operator(
			cell_fraction_porous.PillarInteriorIdentity(
				function=problem.phic_subsol.subfunc,
				test=problem.phic_subsol.dsubtest,
				measure=problem.dV(int(_PILLAR_CORE)),
				# Value-preserving: no grad(); measure -> 1/L0**3; value-preserving factor =
				# L0**3 -- the "orphan constant" case with no natural coefficient of its own to
				# fold the correction into. Row R_c (pillar), N_c = L0**3/t0 (same row as the gel
				# transport terms); dividing gives t0, which per the module docstring's own
				# practical fix (multiply by R0 = 1/t0 to remove the bare leftover constant this
				# term would otherwise carry) becomes final scale_factor = t0 * (1/t0) = 1.
				scale_factor=1.0,
			),
			k_step=step_idx,
		)

		for marker in (_GEL_CORE, _PILLAR_CORE):
			problem.add_operator(
				orientation_change_op.OrientationChange(
					angle=problem.theta_subsol.subfunc,
					angle_old=problem.theta_subsol.func_old,
					test=problem.theta_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=active_material.p_act,
					dx=problem.dV(int(marker)),
					f0_builder=lambda th: spherical_mod.f0_from_theta_phi(th, problem.phi_subsol.subfunc),
					# Value-preserving: no grad() (theta is DG0, no spatial coupling term); dx ->
					# 1/L0**3; value-preserving factor = L0**3 (kinematics.C is already
					# physical-exact). Row R_theta,phi, N = L0**3/t0; final scale_factor =
					# L0**3/N = t0.
					scale_factor=time_scale,
				),
				k_step=step_idx,
			)
			problem.add_operator(
				orientation_change_op.OrientationChange(
					angle=problem.phi_subsol.subfunc,
					angle_old=problem.phi_subsol.func_old,
					test=problem.phi_subsol.dsubtest,
					kinematics=problem.kinematics,
					tau=user_inputs.remodel_tau,
					activation=active_material.p_act,
					dx=problem.dV(int(marker)),
					f0_builder=lambda ph: spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, ph),
					# Same derivation as the theta OrientationChange instance above: final
					# scale_factor = t0.
					scale_factor=time_scale,
				),
				k_step=step_idx,
			)

		problem.add_operator(operator=operator_darcy_gradient, k_step=step_idx)
		# problem.add_operator(operator=operator_change_rate_p, k_step=step_idx)  # quasi-static Darcy, see above.
		problem.add_operator(operator=operator_liquid_stress, k_step=step_idx)
		problem.add_operator(operator=operator_phis_projection, k_step=step_idx)

	# --- Displacement BC: only the four PILLAR_BASE_CORE pillars remain clamped (release). ---
	for step_idx in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=sub_boundaries_mf,
			sub_domain_id=int(_PILLAR_BASE_CORE),
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

	# --- p_l = 0 on whichever native gel-envelope tags survive on the CORE submesh
	# (FRONT_GEL/BACK_GEL/TOP_GEL/BOTTOM_GEL; LEFT_GEL/RIGHT_GEL only ever tagged
	# GEL_SIDE_LEFT/RIGHT, so they simply match no facets here -- harmless). ---
	for step_idx in range(len(problem.steps)):
		for marker in _GEL_ENVELOPE_MARKERS:
			problem.add_constraint(
				V=problem.pl_subsol.fs,
				sub_domains=sub_boundaries_mf,
				sub_domain_id=int(marker),
				val=0.0,
				k_step=step_idx,
			)

	# --- Phi_c Dirichlet BC at the native SIDE_PILLARS_CORE interface, commented out -- see
	# playground_biaxial_porous_spherical's own module docstring, section 5.2's note, for the full
	# rationale (forcing phi_c to exactly 0.0 at the interface may itself contribute to the
	# negative-phi_c/convergence difficulties seen on this case). Left off for now -- phi_c gets
	# FEM's usual natural (zero-flux) boundary condition at the interface instead. Uncomment
	# either this block (hard 0.0) or the InterfaceResistance-based alternative just below (soft,
	# allows a jump) if a future case needs the interface value actively constrained.
	# for step_idx in range(len(problem.steps)):
	# 	problem.add_constraint(
	# 		V=problem.phic_subsol.fs,
	# 		sub_domains=sub_boundaries_mf,
	# 		sub_domain_id=int(_SIDE_PILLARS_CORE),
	# 		val=0.0,
	# 		k_step=step_idx,
	# 	)

	# --- Alternative: soft InterfaceResistance coupling of phi_c towards 0.0 at the same
	# interface, instead of a hard Dirichlet BC (see playground_biaxial_porous_spherical's own
	# commented alternative for the full rationale).
	for step_idx in range(len(problem.steps)):
		problem.add_operator(
			operator=fenicsoft.operators.InterfaceResistance(
				p_pore=problem.phic_subsol.subfunc,
				p_test=problem.phic_subsol.dsubtest,
				p_lumen=0.0,
				resistance=1.0,  # TODO: tune, or add a UserInputs field to make this configurable.
				# If uncommented: scale_factor=time_scale / length_scale (same row-by-analogy
				# treatment as Stage A's own InterfaceResistance instance -- not part of the
				# reference note's own Eq. system, treated as another R_c row contribution).
				measure=problem.dS(int(_SIDE_PILLARS_CORE)),
				# Value-preserving: no grad(); measure=dS is a *facet* (2D) measure -> 1/L0**2,
				# not 1/L0**3; value-preserving factor = L0**2 (p_pore=phi_c is unrescaled).
				# Not part of the LaTeX note's own Eq. system (an additional interface
				# mechanism, see the module docstring section 5.2); treated as another R_c row
				# contribution by analogy, N_c = L0**3/t0; final scale_factor = L0**2/N_c =
				# t0/L0.
				scale_factor=time_scale / length_scale,
			),
			k_step=step_idx,
		)

	# The CORE submesh's own coordinates are rescaled to X_hat = X / L0 whenever
	# nondimensionalize is True (see main), so every point-based probe below must be given in
	# the same hat coordinates -- dividing by length_scale (1.0 when not nondimensionalizing)
	# does that.
	qoi_probe_point = [c / length_scale for c in user_inputs.core_top_center_point]

	def _current_cellular_activation(_: float) -> float:
		return active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=qoi_probe_point,
		update_type="direct",
	)
	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=length_scale * problem.displacement_subsol.func[2],
		point=qoi_probe_point,
		update_type="direct",
	)
	problem.pl_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name="core_top_center_pressure",
		expr=stress_scale * problem.pl_subsol.func,
		point=qoi_probe_point,
		update_type="direct",
	)

	problem.add_foi(
		name=user_inputs.foi_jacobian_name, expr=problem.kinematics.J, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_name, expr=problem.theta_subsol.subfunc, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_initial_name, expr=problem.theta_initial, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.phi_name, expr=problem.phi_subsol.subfunc, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.phi_initial_name, expr=problem.phi_initial, fs=problem.sfoi_fs, update_type="project"
	)

	theta_disp_deg, phi_disp_deg = spherical_mod.canonical_theta_phi_degrees(
		problem.theta_subsol.subfunc, problem.phi_subsol.subfunc
	)
	theta_disp_deg_ini, phi_disp_deg_ini = spherical_mod.canonical_theta_phi_degrees(
		problem.theta_initial, problem.phi_initial
	)
	problem.add_foi(
		name=user_inputs.theta_disp_degrees_name, expr=theta_disp_deg, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.phi_disp_degrees_name, expr=phi_disp_deg, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.theta_disp_degrees_initial_name,
		expr=theta_disp_deg_ini,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.phi_disp_degrees_initial_name, expr=phi_disp_deg_ini, fs=problem.sfoi_fs, update_type="project"
	)

	problem.add_foi(
		name=user_inputs.theta_wrapped_degrees_name,
		expr=spherical_mod.wrapped_theta_degrees(problem.theta_subsol.subfunc),
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.theta_wrapped_degrees_initial_name,
		expr=spherical_mod.wrapped_theta_degrees(problem.theta_initial),
		fs=problem.sfoi_fs,
		update_type="project",
	)

	problem.add_foi(
		name=user_inputs.fiber_name,
		expr=spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc),
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.fiber_initial_name,
		expr=spherical_mod.f0_from_theta_phi(problem.theta_initial, problem.phi_initial),
		fs=problem.vfoi_fs,
		update_type="project",
	)

	phi_c = problem.phic_subsol.subfunc
	jac = problem.kinematics.J
	phi_f_euler = 1.0 - (phi_c + problem.phi_s0) / jac
	problem.add_foi(name=user_inputs.fluid_fraction_name, expr=phi_f_euler, fs=problem.sfoi_fs, update_type="project")
	problem.add_foi(name=user_inputs.phi_s0_name, expr=problem.phi_s0, fs=problem.sfoi_fs, update_type="project")
	problem.add_foi(
		name=user_inputs.hydraulic_conductivity_name, expr=problem.k_l_scalar, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(name=user_inputs.cell_fraction_name, expr=phi_c, fs=problem.sfoi_fs, update_type="project")
	# Redimensionalized to physical Pa (raw pl_subsol.subfunc is p_hat = p_l / mu0 whenever
	# nondimensionalize is True; stress_scale is 1.0 otherwise, so this is a no-op then).
	problem.add_foi(
		name=user_inputs.pressure_name,
		expr=stress_scale * problem.pl_subsol.subfunc,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	# Redimensionalized to physical metres (raw displacement_subsol.subfunc is u_hat = u_s / L0
	# whenever nondimensionalize is True) -- the field to actually inspect in ParaView, since the
	# raw "displacement" subsol output is dimensionless in that case.
	problem.add_foi(
		name=user_inputs.displacement_physical_name,
		expr=length_scale * problem.displacement_subsol.subfunc,
		fs=problem.vfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.cell_cauchy_name, expr=active_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.gel_cauchy_name, expr=gel_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)
	# sigma_f = -(1 - phi_c/J) * p_l * I -- see Stage A's own set_weak_form_and_bcs for the full derivation
	# (Cauchy form of P_f = -(J - Phi_c) * p_l * F^-T). gel_cauchy already sums P_eff + P_c, so adding
	# this fluid term gives the genuine total Cauchy stress -- the complete R_u integrand, nothing left out.
	fluid_cauchy = -(1.0 - phi_c / jac) * (stress_scale * problem.pl_subsol.subfunc) * problem.kinematics.I
	problem.add_foi(
		name=user_inputs.total_cauchy_name,
		expr=gel_material.cauchy + fluid_cauchy,
		fs=problem.mfoi_fs,
		update_type="project",
	)

	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, simulation_paths: fenicsoft.io.SimulationPaths, user_inputs: UserInputs
) -> bool:
	r"""Run the Newton/load-stepping solve to completion, writing XDMF/QOI output as it goes.

	Same :class:`dolfin_mech.core.NonlinearSolver` + :class:`fenicsoft.integration.DecimatedTimeIntegrator`
	pattern as Stage A's own :func:`playground_biaxial_porous_spherical.solve_problem` (see that
	function's own docstring) -- ``UserInputs.solver_parameters``/``integrator_parameters`` are
	inherited unchanged from :class:`stage_a.UserInputs`, except ``xdmf_write_period`` itself
	(``100`` by default here, overriding Stage A's own ``(1, 100)`` per-step pair -- see that
	field's own comment on :class:`UserInputs`): this single ``duration=42000.0`` step is just
	as prone to producing a huge results ``.xdmf``/``.h5`` pair as Stage A's own long hold is,
	and its own last converged substep is likewise always kept regardless of the decimation.

	Args:
	    problem (dolfin_mech.problems.Problem): The fully assembled problem, after
	        ``set_weak_form_and_bcs`` and :func:`stage_a.apply_initial_bcs`.
	    simulation_paths (fenicsoft.io.SimulationPaths): Output-folder layout for this run.
	    user_inputs (UserInputs): Simulation configuration (``solver_parameters``, ``integrator_parameters``,
	        ``xdmf_write_period``).

	Returns:
	    bool: True if the Newton/load-stepping solve reached completion successfully; False otherwise.
	"""
	integrator = fenicsoft.integration.DecimatedTimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(problem=problem, parameters=user_inputs.solver_parameters),
		parameters=user_inputs.integrator_parameters,
		print_out=str(simulation_paths.outputs_base_name),  # type: ignore
		print_sta=str(simulation_paths.outputs_base_name),  # type: ignore
		write_qois=str(simulation_paths.results_base_name),  # type: ignore
		write_sol=str(simulation_paths.results_base_name),  # type: ignore
		write_period=user_inputs.xdmf_write_period,
		stagnation_plateau_relative_error=user_inputs.stagnation_plateau_relative_error,
	)

	begin_t = time.time()
	success = integrator.integrate()
	comm.Barrier()
	elapsed_s = time.time() - begin_t

	if rank == 0:
		hours, remainder = divmod(int(elapsed_s), 3600)
		minutes, seconds = divmod(remainder, 60)
		logging.getLogger(__name__).info(
			f"Solve wall-clock time: {hours:02d}h{minutes:02d}m{seconds:02d}s ({elapsed_s:.1f}s total, "
			f"success={success})."
		)

	return success


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	r"""Load the CORE submesh + full porous prestate and run Stage B porous to convergence.

	Mirrors Stage A's own mesh/prestate nondimensionalization (module docstring, "Nondimensionalization"
	section) exactly, so both stages solve the identical dimensionless system: whenever
	``user_inputs.nondimensionalize`` is True, the CORE submesh's own coordinates are rescaled
	in place, in memory, to :math:`\hat X = X/L_0` right after loading (never written back to
	the on-disk submesh files, so this has no effect on any other reader of them), and the two
	SI-valued prestate fields transferred from Stage A's own checkpoints (``u_s0`` in metres,
	``p_l0`` in pascals -- both guaranteed physical SI, see
	:mod:`playground_biaxial_porous_spherical`'s own ``checkpoint_solution``) are divided by
	:math:`L_0`/:math:`\mu_0` respectively, so they seed the dimensionless
	:math:`\hat{\mathbf u}_s,\hat p_l` subsols :func:`initialise_problem` builds -- not the
	physical fields directly, which would otherwise be a factor of
	:math:`L_0`/:math:`\mu_0` off from what those subsols actually represent whenever
	nondimensionalize is True. ``theta0``/``phi0``/``phi_c0`` need no such conversion (already
	dimensionless, unrescaled in both stages). There is no equivalent of Stage A's own
	mesh-restore-before-checkpoint step here since Stage B has no downstream consumer of its own
	submesh coordinates.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	submesh, sub_domains_mf, sub_boundaries_mf, u_s0, theta0, phi0, p_l0, phi_c0 = load_core_submesh_and_prestate(
		simulation_paths, user_inputs
	)

	if user_inputs.nondimensionalize:
		length_scale = user_inputs.scales.length
		stress_scale = user_inputs.scales.stress
		submesh.coordinates()[:] /= length_scale
		submesh.bounding_box_tree().build(submesh)
		u_s0.vector()[:] /= length_scale
		p_l0.vector()[:] /= stress_scale

	problem = initialise_problem(
		submesh, sub_domains_mf, sub_boundaries_mf, u_s0, theta0, phi0, p_l0, phi_c0, user_inputs
	)
	problem = set_weak_form_and_bcs(problem, sub_boundaries_mf, user_inputs)
	stage_a.apply_initial_bcs(problem)

	success = solve_problem(problem, simulation_paths, user_inputs)
	return success


if __name__ == "__main__":
	fenicsoft.io.configure_logging(rank)
	sim_success = main()

	import os

	sys.stdout.flush()
	sys.stderr.flush()

	if not sim_success:
		comm.Abort(errorcode=1)

	os._exit(0)
