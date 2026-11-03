r"""Stage B (spherical variant): pillar release with monolithic fiber remodeling.

Reproduces the "biaxial-to-uniaxial" pillar release of the microtissue pipeline,
utilizing a two-angle spherical fiber-angle :math:`(\theta, \phi)` formulation:
starting from the converged Stage A (BMT, all pillars clamped) solution computed by
``playground_biaxial_spherical.py``, this script discards the two side patches
and re-solves on the reduced, ``CORE``-only mesh.

1. Three-script, MPI-safe pipeline
-------------------------------------
This demo is the final stage of the three-script spherical pipeline:

1. ``playground_biaxial_spherical.py`` (``mpirun -n P ...``) -- Stage A: solves the
   full, all-clamped BMT problem, then checkpoints :math:`\mathbf{u}_s` and
   the spherical angles :math:`\theta` and :math:`\phi` to XDMF.
2. ``cut_to_core_spherical.py`` (``python cut_to_core_spherical.py`` -- **never** under
   ``mpirun``) -- reloads Stage A's mesh, extracts the ``CORE``-only submesh,
   transfers :math:`\mathbf{u}_s`, :math:`\theta`, and :math:`\phi` onto it,
   and writes to XDMF.
3. **This script** (``mpirun -n Q python playground_uniaxial_release_spherical.py``)
   -- Stage B: loads the CORE mesh and transferred fields written by the cut
   script, builds a new problem with the reduced Dirichlet clamp (only
   ``PILLAR_BASE_CORE``), seeds :math:`\mathbf{u}_s`/:math:`\theta`/:math:`\phi` from the
   loaded checkpoints, and continues the monolithic simulation.

2. What "prestate" means here
----------------------------------------------------------
For the hyperelastic material used, the stress is an algebraic function of the
deformation gradient and the current fiber direction. If fibers were fixed,
transferring :math:`\mathbf{u}_s` alone would be sufficient. However, because
fiber orientations :math:`\theta` and :math:`\phi` dynamically remodel, they are
genuine persistent state variables. Skipping their transfer would silently discard
Stage A's entire reorientation history. Therefore, all three fields are seeded.

The cellular volume fraction :math:`\phi_c(\mathbf{x})` needs no such transfer:
it is a prescribed spatial profile. Stage B simply rebuilds it directly on the
``CORE`` submesh via ``stage_a.build_cell_fraction_field(submesh, user_inputs)``.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, Tuple

import dolfin
import dolfin_mech
import playground_biaxial_spherical as stage_a  # noqa: E402

import fenicsoft
import fenicsoft.materials.orientation.spherical as spherical_mod  # noqa: E402
import fenicsoft.operators.cell.rotation.orientation_change as orientation_change_op  # noqa: E402
from fenicsoft import integration
from fenicsoft.mesh_geometries import MicrotissuePillarsMarker

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(slots=True, frozen=True)
class UserInputs(stage_a.UserInputs):
	"""Configuration parameters for the Stage B (spherical variant, core-only) simulation.

	Every field is inherited unchanged from :class:`playground_biaxial_spherical.UserInputs`
	(including family, degree, and output names) except the output naming and the
	step schedule below, which models a release transient followed by a uniaxial hold.

	Attributes:
	    project_prefix (Path): Root directory for this variant's own outputs.
	    stem_name (str): Base filename for this variant's own output files.
	    qoi_max_alignment_potential_name (str): Diagnostic direct-QOI probe reporting
	        ``max(Q(theta, phi))`` over the whole submesh.
	    qoi_min_jacobian_name (str): Diagnostic direct-QOI probe reporting ``min(J)``
	        (``J = det(F)``) over the whole submesh.
	    foi_alignment_potential_name (str): Diagnostic spatial FOI exporting ``Q(theta, phi)``.
	    foi_jacobian_name (str): Diagnostic spatial FOI exporting ``J = det(F)``.
	    steps (Sequence[fenicsoft.integration.Step]): Defines the load schedule. Step 0 is a
	        short 10 s release transient; Step 1 is the extended uniaxial hold.
	    activation_configs (Sequence[Any]): Active material's per-step ``ActivePowerConfig`` schedule.
	"""

	project_prefix: Path = Path("./outputs_uniaxial_release_spherical")
	stem_name: str = "microtissue_uniaxial_release_spherical"
	qoi_max_alignment_potential_name: str = "max_alignment_potential"
	qoi_min_jacobian_name: str = "min_jacobian"
	foi_alignment_potential_name: str = "alignment_potential_field"
	foi_jacobian_name: str = "jacobian_field"
	steps: Sequence[integration.Step] = field(
		default_factory=lambda: (
			# step 0: uniaxial hold
			integration.Step(duration=42000.0, init_dt=500.0, min_dt=20.0),
			# integration.Step(duration=1000.0, init_dt=1000.0, min_dt=20.0),  # debug
		)
	)

	activation_configs: Sequence[Any] = field(
		default_factory=lambda: [
			stage_a.ActivePowerConfig.constant(k_step=step_idx, value=stage_a.UserInputs().activation_fin)
			for step_idx in range(1)
		]
	)


def initialise_problem(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	initial_displacement: dolfin.Function,
	initial_theta: dolfin.Function,
	initial_phi: dolfin.Function,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initialize Stage B's problem, seeding displacement, ``theta``, and ``phi`` subsols.

	Args:
	    submesh (dolfin.Mesh): The ``CORE``-only submesh, reloaded safely under MPI.
	    sub_domains_mf (dolfin.MeshFunction): The submesh's projected domain tags.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    initial_displacement (dolfin.Function): Stage A's displacement field,
	        transferred onto the CORE submesh.
	    initial_theta (dolfin.Function): Stage A's (possibly remodeled) polar
	        fiber-angle field, transferred onto the CORE submesh.
	    initial_phi (dolfin.Function): Stage A's (possibly remodeled) azimuthal
	        fiber-angle field, transferred onto the CORE submesh.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: An initialized problem with three subsols
	    (displacement, theta, phi) seeded from Stage A's transferred prestate, and
	    the known ``cell_fraction`` field rebuilt directly on ``submesh``.
	"""
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=submesh, define_facet_normals=True)
	problem.set_measures(domains=sub_domains_mf, boundaries=sub_boundaries_mf, points=None)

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

	problem.cell_fraction = stage_a.build_cell_fraction_field(submesh, user_inputs, sub_domains_mf)

	return problem


def set_weak_form_and_bcs(
	problem: dolfin_mech.problems.Problem,
	sub_boundaries_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Assemble the single-gel/single-pillar weak form, the paired ``OrientationChange`` operators, and release clamp.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem to populate.
	    sub_boundaries_mf (dolfin.MeshFunction): The submesh's projected boundary tags.
	    user_inputs (UserInputs): Configuration dataclass.

	Returns:
	    dolfin_mech.problems.Problem: The problem with all material operators, the
	    paired (theta, phi) ``OrientationChange`` operators, the core-pillar-only Dirichlet
	    constraint, and diagnostic QOIs/FOIs registered.
	"""
	gel_material, pillar_material, active_material = stage_a.build_materials_spherical(
		problem,
		user_inputs,
	)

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

	for step_idx in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=sub_boundaries_mf,
			sub_domain_id=int(MicrotissuePillarsMarker.PILLAR_BASE_CORE),
			val=[0.0, 0.0, 0.0],
			k_step=step_idx,
		)

	for step_idx in range(len(problem.steps)):
		for marker in (MicrotissuePillarsMarker.GEL_CORE, MicrotissuePillarsMarker.PILLAR_CORE):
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
				),
				k_step=step_idx,
			)

	def _current_cellular_activation(_: float) -> float:
		return active_material.current_activation

	problem.add_qoi(
		name=user_inputs.qoi_cellular_activation_name,
		expr=_current_cellular_activation,
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	def _max_alignment_potential(_: float) -> float:
		"""Direct-QOI probe: max of f0.C.f0 over the whole mesh."""
		f0_expr = spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc)
		alignment_potential = dolfin.inner(dolfin.dot(problem.kinematics.C, f0_expr), f0_expr)
		q_dg0 = dolfin.project(alignment_potential, problem.sfoi_fs)
		return float(q_dg0.vector().max())

	def _min_jacobian(_: float) -> float:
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

	_f0_expr_foi = spherical_mod.f0_from_theta_phi(problem.theta_subsol.subfunc, problem.phi_subsol.subfunc)
	q_expr_foi = dolfin.inner(dolfin.dot(problem.kinematics.C, _f0_expr_foi), _f0_expr_foi)

	problem.add_foi(
		name=user_inputs.foi_alignment_potential_name,
		expr=q_expr_foi,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.foi_jacobian_name,
		expr=problem.kinematics.J,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	problem.displacement_subsol.func.set_allow_extrapolation(True)
	problem.add_qoi(
		name=user_inputs.qoi_disp_z_name,
		expr=problem.displacement_subsol.func[2],
		point=list(user_inputs.core_top_center_point),
		update_type="direct",
	)

	# Core fiber angle variables FOIs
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

	# Diagnostic canonical/wrapped degrees
	canon_theta, canon_phi = spherical_mod.canonical_theta_phi_degrees(
		problem.theta_subsol.subfunc, problem.phi_subsol.subfunc
	)
	problem.add_foi(
		name=user_inputs.theta_disp_degrees_name,
		expr=canon_theta,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.phi_disp_degrees_name,
		expr=canon_phi,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	canon_theta_init, canon_phi_init = spherical_mod.canonical_theta_phi_degrees(
		problem.theta_initial, problem.phi_initial
	)
	problem.add_foi(
		name=user_inputs.theta_disp_degrees_initial_name,
		expr=canon_theta_init,
		fs=problem.sfoi_fs,
		update_type="project",
	)
	problem.add_foi(
		name=user_inputs.phi_disp_degrees_initial_name,
		expr=canon_phi_init,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	# Azimuthal-only, period-pi wrap (no equator branch cut -- safe for a single ParaView
	# Slice/Plane, see fenicsoft.materials.orientation.spherical.wrapped_theta_degrees).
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

	# 3D Vector field FOIs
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

	problem.add_foi(
		name=user_inputs.cell_fraction_name, expr=problem.cell_fraction, fs=problem.sfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.cell_cauchy_name, expr=active_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)
	problem.add_foi(
		name=user_inputs.gel_cauchy_name, expr=gel_material.cauchy, fs=problem.mfoi_fs, update_type="project"
	)

	return problem


def load_core_submesh_and_prestate(
	simulation_paths: fenicsoft.io.SimulationPaths,
	user_inputs: UserInputs,
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function, dolfin.Function]:
	"""Load the CORE submesh and its transferred prestate, written by ``cut_to_core_spherical.py``.

	Args:
	    simulation_paths (fenicsoft.io.SimulationPaths): Stage B's own output path bundle.
	    user_inputs (UserInputs): Stage B configuration.

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function, dolfin.Function]:
	    ``(submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta, initial_phi)``.

	Raises:
	    FileNotFoundError: If ``cut_to_core_spherical.py`` has not been run yet.
	"""
	mesh_base_path = simulation_paths.mesh_folder / user_inputs.stem_mesh_name

	submesh, sub_domains_mf, sub_boundaries_mf, _ = fenicsoft.io.load_mesh_data(mesh_base_path)

	disp_space = dolfin.VectorFunctionSpace(submesh, user_inputs.displacement_family, user_inputs.displacement_degree)
	initial_displacement = dolfin.Function(disp_space)
	displacement_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_displacement_name}.xdmf"
	if not displacement_checkpoint.exists():
		raise FileNotFoundError(
			f"CORE displacement checkpoint not found: {displacement_checkpoint}. Run cut_to_core_spherical.py first."
		)
	fenicsoft.io.read_function_checkpoint(
		initial_displacement, displacement_checkpoint, name=user_inputs.displacement_name
	)

	theta_space = dolfin.FunctionSpace(submesh, user_inputs.theta_family, user_inputs.theta_degree)
	initial_theta = dolfin.Function(theta_space)
	theta_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_theta_name}.xdmf"
	if not theta_checkpoint.exists():
		raise FileNotFoundError(
			f"CORE theta checkpoint not found: {theta_checkpoint}. Run cut_to_core_spherical.py first."
		)
	fenicsoft.io.read_function_checkpoint(initial_theta, theta_checkpoint, name=user_inputs.theta_name)
	initial_theta.rename(user_inputs.theta_name, user_inputs.theta_name)

	phi_space = dolfin.FunctionSpace(submesh, user_inputs.phi_family, user_inputs.phi_degree)
	initial_phi = dolfin.Function(phi_space)
	phi_checkpoint = simulation_paths.mesh_folder / f"{user_inputs.checkpoint_phi_name}.xdmf"
	if not phi_checkpoint.exists():
		raise FileNotFoundError(f"CORE phi checkpoint not found: {phi_checkpoint}. Run cut_to_core_spherical.py first.")
	fenicsoft.io.read_function_checkpoint(initial_phi, phi_checkpoint, name=user_inputs.phi_name)
	initial_phi.rename(user_inputs.phi_name, user_inputs.phi_name)

	return submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta, initial_phi


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Load the CORE submesh + transferred prestate and run Stage B (spherical variant) to convergence.

	Args:
	    user_inputs (UserInputs): Stage B configuration.

	Returns:
	    bool: True if Stage B's integration converged successfully.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta, initial_phi = (
		load_core_submesh_and_prestate(simulation_paths, user_inputs)
	)

	problem = initialise_problem(
		submesh, sub_domains_mf, sub_boundaries_mf, initial_displacement, initial_theta, initial_phi, user_inputs
	)
	problem = set_weak_form_and_bcs(problem, sub_boundaries_mf, user_inputs)

	success = stage_a.solve_problem(problem, simulation_paths, user_inputs)
	if not success and rank == 0:
		import logging

		logging.getLogger(__name__).error("Stage B (uniaxial release, spherical variant) integration failed.")

	if success and rank == 0:
		import logging

		logging.getLogger(__name__).info(
			"Stage B (BUMT spherical variant, side patches released, core clamp only) simulation finished successfully."
		)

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
