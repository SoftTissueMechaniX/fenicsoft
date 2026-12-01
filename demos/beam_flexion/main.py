r"""Neo-Hookean beam clamped at one end, bent by a rigid rotation of the other end in one step.

Beam :math:`[0, L] \times [0, W] \times [0, H]`; LEFT clamped, RIGHT rotated by :math:`\tau \theta` about the
:math:`y` axis through its centre :math:`(L, \cdot, z_c = H/2)`, :math:`\tau: 0 \to 1` in one step:

.. image:: /_static/resources/beam_flexion_bcs.svg
	:alt: Beam clamped on LEFT, rigid rotation theta imposed on RIGHT, u_z probed at mid-span
	:width: 80%
	:align: center

.. math::
	\Psi = C_1 (\bar I_1 - 3) + \frac{\kappa}{2} (J - 1)^2, \qquad
	R_u = \int_{\Omega_0} \mathbf P : \nabla\delta\mathbf u \,\mathrm dV = 0

.. math::
	\text{RIGHT:} \quad u_x = \tau\, (z - z_c) \sin\theta, \qquad u_z = \tau\, (z - z_c) (\cos\theta - 1)

:math:`u_x` and :math:`u_z` vary over the face: each is imposed with
:func:`fenicsoft.constraints.add_expression_constraint` (an Expression in ``dtau``, see
:class:`~fenicsoft.constraints.ExpressionFaceConstraint`); :math:`u_y` is free. The field is linear in
:math:`\tau`: only :math:`\tau = 1` is the exact rotation.

QOIs: :math:`u_x(L, W/2, H)` (imposed, :math:`= \tfrac{H}{2} \sin\theta` at the end) and
:math:`u_z(L/2, W/2, H/2)`, close for small :math:`\theta` to the Euler-Bernoulli value of a beam with
:math:`w(0) = w'(0) = w(L) = 0`, :math:`w'(L) = -\theta`: :math:`w(L/2) = \theta L / 8`.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft.constraints import add_expression_constraint
from fenicsoft.mesh_geometries import BoxGeometry, BoxMarker, BoxMeshGenerator, GmshKeys, MeshOptions


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Inputs of the demo.

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the outputs.
	    stem_mesh_name: Base name of the mesh files.
	    length: :math:`L`.
	    width: :math:`W`.
	    height: :math:`H`.
	    mesh_min_size: Minimal mesh size.
	    mesh_max_size: Maximal mesh size.
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    displacement_degree: Degree of :math:`\mathbf u` (and of the RIGHT Expressions).
	    foi_degree: Degree of the output fields.
	    quadrature_degree: Quadrature degree.
	    mu: Shear modulus :math:`\mu = 2 C_1`.
	    kappa: :math:`\kappa`.
	    theta: End rotation :math:`\theta` (rad).
	    step: Loading step (duration, time increments).
	    solver_parameters: ``dolfin_mech`` solver parameters.
	    integrator_parameters: ``dolfin_mech`` integrator parameters.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "beam_flexion"
	stem_mesh_name: str = "beam_mesh"

	length: float = 10.0
	width: float = 1.0
	height: float = 1.0
	mesh_min_size: float = 0.25
	mesh_max_size: float = 0.5

	displacement_family: str = "CG"
	displacement_name: str = "U"
	displacement_degree: int = 2
	foi_degree: int = 0
	quadrature_degree: int = 4

	mu: float = 1.0
	kappa: float = 1.0e2

	theta: float = math.pi / 12.0
	step: fenicsoft.integration.Step = fenicsoft.integration.Step(duration=1.0, init_dt=0.1, min_dt=0.01)

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6],
			"n_iter_max": 32,
		}
	)

	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 1.5,
			"decel_coeff": 1.5,
		}
	)


def main():
	r"""Run the demo: mesh, problem, solve."""
	user_inputs = UserInputs()

	geometry = BoxGeometry(
		length=user_inputs.length,
		width=user_inputs.width,
		height=user_inputs.height,
	)

	mesh_options = MeshOptions(
		min_size=user_inputs.mesh_min_size,
		max_size=user_inputs.mesh_max_size,
		extra_opts={
			GmshKeys.OPTIMIZE_NETGEN: 1,
		},
	)

	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)

	with BoxMeshGenerator(geometry, mesh_options, simulation_paths.mesh_folder) as generator:
		msh_file = generator.generate(user_inputs.stem_mesh_name)

	fenicsoft.io.convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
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
	problem.add_foi(expr=problem.kinematics.F, fs=problem.mfoi_fs, name="F")
	problem.add_foi(expr=problem.kinematics.J, fs=problem.sfoi_fs, name="J")
	problem.add_foi(expr=problem.kinematics.E, fs=problem.mfoi_fs, name="E")

	mat_iso = fenicsoft.materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics,
		parameters=fenicsoft.materials.iso.neo_hooke.Parameters.from_shear_modulus(mu=user_inputs.mu),
		name="matrix",
	)
	mat_vol = fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics,
		parameters=fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=dolfin.Constant(user_inputs.kappa)),
		name="volumetric_penalty",
	)

	problem.add_operator(
		fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=mat_iso + mat_vol,
			measure=problem.dV,
		)
	)

	step = fenicsoft.integration.add_step(problem, user_inputs.step)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=BoxMarker.LEFT,
		val=[0.0, 0.0, 0.0],
	)

	# RIGHT: rigid rotation theta about y through (L, ., z_c), ramped by tau: 0 -> 1 over the step.
	rotation_parameters = {"theta": user_inputs.theta, "zc": 0.5 * user_inputs.height}
	for component, cppcode in (
		(0, "dtau*(x[2] - zc)*sin(theta)"),  # u_x
		(2, "dtau*(x[2] - zc)*(cos(theta) - 1.0)"),  # u_z
	):
		add_expression_constraint(
			problem,
			problem.displacement_subsol.fs.sub(component),
			cppcode,
			boundaries,
			int(BoxMarker.RIGHT),
			k_step=step,
			parameters=rotation_parameters,
			val_ini=0.0,
			val_fin=1.0,
			degree=user_inputs.displacement_degree,
		)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)

	problem.add_qoi(
		name="end_top_displacement_x",
		expr=problem.displacement_subsol.subfunc[0],
		point=[user_inputs.length, 0.5 * user_inputs.width, user_inputs.height],
		update_type="direct",
	)

	problem.add_qoi(
		name="mid_span_deflection",
		expr=problem.displacement_subsol.subfunc[2],
		point=[0.5 * user_inputs.length, 0.5 * user_inputs.width, 0.5 * user_inputs.height],
		update_type="direct",
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters=user_inputs.solver_parameters,
		),
		parameters=user_inputs.integrator_parameters,
		print_sta=str(simulation_paths.outputs_base_name),  # type:ignore
		write_qois=str(simulation_paths.results_base_name),  # type:ignore
		write_sol=str(simulation_paths.results_base_name),  # type:ignore
	)

	try:
		success = integrator.integrate()
	finally:
		integrator.close()  # flush and release the results XDMF/HDF5 and the .dat files
	assert success, "Error: Integrator failed! Aborting!"


if __name__ == "__main__":
	main()
	fenicsoft.io.exit_now(0)
