# ----------------------------------- #
# Author:          Thomas Lavigne       #
# Affiliation:     LMS, Polytechnique   #
# Fund:            ANR ROSALY           #
# Date:            18-12-2025           #
# ----------------------------------- #

r"""Terzaghi consolidation in plane strain, in a single step.

Rectangle :math:`[0, L] \times [0, W]` saturated with an incompressible fluid, loaded at :math:`t = 0` by
:math:`p_0` on its drained left face:

.. image:: /_static/resources/terzaghi_plane_strain.svg
	:alt: Plane-strain rectangle loaded by p0 at x = 0 (drained), u_x = 0 at x = L, rollers on y = 0 and y = W
	:width: 100%
	:align: center

Initial state: :math:`\mathbf u = \mathbf 0`, :math:`p = p_0` (undrained), except on the drained face where
:math:`p = 0` from :math:`t = 0` (BC applied to the initial vector).

Equations (reference configuration, St Venant--Kirchhoff skeleton, incompressible constituents)
-----------------------------------------------------------------------------------------------
.. math::
	R_u &= \int_{\Omega_0} \big(\mathbf P_{eff} - J p\, \mathbf F^{-T}\big) : \nabla\delta\mathbf u \,\mathrm dV
	       + \int_{x=0} p_0\, J\mathbf F^{-T}\mathbf N\cdot\delta\mathbf u \,\mathrm dS = 0 \\
	R_p &= \int_{\Omega_0} \dot J\,\delta p + \mathbf K_L \nabla p \cdot \nabla \delta p \,\mathrm dV = 0

:math:`\mathbf K_L = k\, J\mathbf C^{-1}` (``materials.permeability.constant``): pull-back of the isotropic
current conductivity :math:`k\,\mathbf I`, :math:`k = k_{int}/\eta`.

Validation
----------
Terzaghi's solution (``terzaghi_analytics.py``), with :math:`T_v = c_v (t - t_{start}) / L^2`:

.. math::
	p_T(x, t) = \frac{4 p_0}{\pi}\sum_{k \ge 1} \frac{(-1)^{k-1}}{2k-1}
	\cos\Big(\frac{(2k-1)\pi}{2} \frac{L-x}{L}\Big) \exp\Big(-\Big[\frac{(2k-1)\pi}{2}\Big]^2 T_v\Big),
	\qquad e(t) = \lVert p - p_T \rVert_{L^2(\Omega_0)}
"""

import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech
import numpy
import pandas

from fenicsoft import integration, io, materials, operators
from fenicsoft.debug.mesh import get_mesh_object_size_stats
from fenicsoft.mesh_geometries import (
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMarker,
	RectangleMeshGenerator,
)

project_root = str(Path(__file__).resolve().parents[3])
if project_root not in sys.path:
	sys.path.insert(0, project_root)


import demos.analytical_consolidation_1D.post_process as post_process  # noqa: E402

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# --------------------------------------------------------- #
#                     Core Orchestration                    #
# --------------------------------------------------------- #


@dataclass(frozen=True)
class UserInputs:
	r"""Inputs of the demo (SI units).

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of results and logs.
	    stem_mesh_name: Base name of the mesh files.
	    regenerate_mesh: Regenerate the mesh even if it exists.
	    length: :math:`L`.
	    width: :math:`W`.
	    min_char_length: Minimal mesh size.
	    max_char_length: Maximal mesh size.
	    load_magnitude: :math:`p_0`.
	    quadrature_degree: Quadrature degree.
	    sol_tol: Newton tolerances ``[u, p]``.
	    function_degree: Degree :math:`k` of :math:`\mathbf u` (:math:`p`: :math:`k - 1`).
	    foi_degree: Degree of the output fields.
	    steps: Time steps.
	    hydraulic_conductivity_scalar: :math:`k`.
	    kirchhoff_params: Skeleton parameters :math:`(E, \nu)`.
	    time_integrator_param: Adaptive time-stepping parameters.
	    n_iter_max: Maximal Newton iterations.
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    pressure_family: Element family of :math:`p`.
	    pressure_name: Name of :math:`p`.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "consolidation_1D"
	stem_mesh_name: str = "rectangle_mesh"
	regenerate_mesh: bool = False
	length: float = 1e-4
	width: float = 1e-5
	min_char_length: float = 1e-4 / 50
	max_char_length: float = 1e-4 / 50

	load_magnitude: float = 100.0
	quadrature_degree: int = 4

	sol_tol: Any = field(default_factory=lambda: [1e-10, 1e-10])
	function_degree: int = 2
	foi_degree: int = 0

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: [
			integration.Step(duration=15.0, init_dt=15 / 150, min_dt=15 / 150),
		]
	)

	hydraulic_conductivity_scalar: float = 1.8e-15 / 1e-2

	kirchhoff_params: materials.iso.kirchhoff.Parameters = materials.iso.kirchhoff.Parameters.from_young_poisson(
		young=5e3,
		poisson=0.4,
	)

	time_integrator_param: Any = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)

	n_iter_max: int = 10

	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	pressure_family: str = "CG"
	pressure_name: str = "liquid_pressure"


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	r"""Run the demo: mesh, problem, solve, post-processing (MPI-aware).

	Args:
	    user_inputs: Inputs.

	Returns:
	    True if the time integration completed.
	"""
	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	geometry_config = RectangleGeometry(length=user_inputs.length, width=user_inputs.width)

	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		msh_file = None
		if rank == 0:
			if simulation_paths.mesh_folder.exists():
				shutil.rmtree(simulation_paths.mesh_folder)
				simulation_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			begin_t = time.time()

			mesh_options = MeshOptions(
				min_size=user_inputs.min_char_length,
				max_size=user_inputs.max_char_length,
				generate_quads=False,
				extra_opts={
					GmshKeys.TERMINAL: 0,
					GmshKeys.OPTIMIZE_NETGEN: 1,
				},
			)

			with RectangleMeshGenerator(geometry_config, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=True)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()

		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)

	get_mesh_object_size_stats(mesh)

	begin_t_fem = time.time()

	# Initialization and Assembly
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)

	kirchhoff_material = materials.iso.kirchhoff.Constitutive(
		kinematics=problem.kinematics, parameters=user_inputs.kirchhoff_params, name="kirchoff"
	)

	problem = set_boundary_dirichlet(problem, boundaries_mf)
	problem = set_boundary_neumann(problem)
	problem = set_weak_form(problem, user_inputs, material=kirchhoff_material)
	problem = set_qois_fois(problem, geometry_config, user_inputs)

	# Solve
	success = solve_problem(
		problem, simulation_paths.results_base_name, simulation_paths.outputs_base_name, user_inputs
	)

	# Execution time logging
	end_t = time.time()
	elapsed = end_t - begin_t_fem
	t_hours, rem = divmod(elapsed, 3600)
	tmin, tsec = divmod(rem, 60)

	if rank == 0:
		logging.getLogger(__name__).info(f"FEM operated in {int(t_hours)}h {int(tmin)}m {tsec:.2f}s.")

	# Post-process results
	if success:
		post_processing(problem, simulation_paths.results_base_name, simulation_paths.images_folder, geometry_config)

	return success


# --------------------------------------------------------- #
#                     Mesh & Problem Setup                  #
# --------------------------------------------------------- #


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Build the :math:`(\mathbf u, p)` problem with :math:`P_k / P_{k-1}` elements (LBB-stable) and its steps.

	Args:
	    mesh: Mesh.
	    domains_mf: Cell markers.
	    boundaries_mf: Facet markers.
	    points_mf: Point markers.
	    user_inputs: Inputs.

	Returns:
	    Problem with subsols, kinematics and steps.
	"""
	problem = dolfin_mech.problems.Problem()
	problem.left_pressure = user_inputs.load_magnitude

	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(
		domains=domains_mf,
		boundaries=boundaries_mf,
		points=points_mf,
	)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	problem.displacement_degree = user_inputs.function_degree
	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=problem.displacement_degree,
	)

	problem.pressure_degree = problem.displacement_degree - 1
	problem.pl_subsol = problem.add_scalar_subsol(
		name=user_inputs.pressure_name,
		family=user_inputs.pressure_family,
		degree=problem.pressure_degree,
		init_val=problem.left_pressure,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	integration.add_steps(problem, user_inputs.steps)

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	r"""Apply the Dirichlet BCs, also to the initial vector.

	* :math:`p = 0` on LEFT (drained).
	* :math:`u_y = 0` on FRONT and BACK, :math:`u_x = 0` on RIGHT.

	Args:
	    problem: Problem.
	    boundaries_mf: Facet markers.

	Returns:
	    The problem.
	"""
	# Displacement BCs
	for index_step in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=RectangleMarker.LEFT,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(1),
			sub_domains=boundaries_mf,
			sub_domain_id=RectangleMarker.BACK,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(1),
			sub_domains=boundaries_mf,
			sub_domain_id=RectangleMarker.FRONT,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(0),
			sub_domains=boundaries_mf,
			sub_domain_id=RectangleMarker.RIGHT,
			val=0.0,
			k_step=index_step,
		)

	# ensure consistency between BCs and initial conditions (global + initial step)
	for constraint in problem.constraints:
		constraint.bc.apply(problem.sol_func.vector())
	if len(problem.steps) > 0:
		for constraint in problem.steps[0].constraints:
			constraint.bc.apply(problem.sol_func.vector())

	return problem


def set_boundary_neumann(problem: dolfin_mech.problems.Problem) -> dolfin_mech.problems.Problem:
	r"""Apply the load :math:`p_0` on LEFT (``dolfin_mech.operators.loading.SurfacePressure``), at every step.

	Args:
	    problem: Problem.

	Returns:
	    The problem.
	"""
	operator_neumann = dolfin_mech.operators.loading.SurfacePressure(
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(RectangleMarker.LEFT)),
		P_val=problem.left_pressure,
	)
	problem.add_operator(operator=operator_neumann, k_step=0)
	return problem


def set_weak_form(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	material: materials.ConstitutiveLaw[materials.MaterialParameters],
) -> dolfin_mech.problems.Problem:
	r"""Register :math:`R_u` and :math:`R_p` (module docstring).

	:math:`R_u`: skeleton stress (``material``) + ``FluidStress``; :math:`R_p`: ``ChangeRate`` (:math:`\dot J`)
	+ ``DarcyGradient``.

	Args:
	    problem: Problem.
	    user_inputs: Inputs (:math:`k`).
	    material: Skeleton constitutive law.

	Returns:
	    The problem.
	"""
	problem.hydraulic_conductivity_scalar = user_inputs.hydraulic_conductivity_scalar
	problem.permeability = materials.permeability.constant.Permeability(  # K_L = (k/eta) J C^-1
		problem.kinematics,
		materials.permeability.constant.Parameters(conductivity_0=user_inputs.hydraulic_conductivity_scalar),
	)
	problem.mat_params = material.parameters

	operator_darcy_gradient = operators.DarcyGradient(
		function=problem.pl_subsol.subfunc,
		test=problem.pl_subsol.dsubtest,
		conductivity=problem.permeability.tensor,
		dx=problem.dV,
	)

	operator_change_rate = operators.ChangeRate(
		function=problem.kinematics.J,
		function_old=problem.kinematics.J_old,
		test=problem.pl_subsol.dsubtest,
		dx=problem.dV,
	)

	operator_solid_stress = operators.hyper_elasticity.pk2.HyperElasticity(
		disp=problem.displacement_subsol.subfunc,
		disp_test=problem.displacement_subsol.dsubtest,
		material=material,
		measure=problem.dV,
	)

	operator_liquid_stress = operators.fluid_stress.pk2.FluidStress(
		kinematics=problem.kinematics,
		function=problem.pl_subsol.subfunc,
		test=problem.displacement_subsol.dsubtest,
		measure=problem.dV,
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=operator_darcy_gradient, k_step=index_step)
		problem.add_operator(operator=operator_change_rate, k_step=index_step)
		problem.add_operator(operator=operator_solid_stress, k_step=index_step)
		problem.add_operator(operator=operator_liquid_stress, k_step=index_step)

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem, geometry_config: RectangleGeometry, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Register the outputs.

	FOI: current conductivity :math:`\mathbf k = J^{-1}\mathbf F \mathbf K_L \mathbf F^T = k\,\mathbf I`.
	QOIs: :math:`p` at :math:`x = L`, :math:`u_x` at :math:`x = 0`, mean :math:`k_{xx}` on RIGHT.

	Args:
	    problem: Problem.
	    geometry_config: Rectangle geometry (probe positions).
	    user_inputs: Inputs.

	Returns:
	    The problem.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	k_l_cur_expr = (1.0 / problem.kinematics.J) * dolfin.dot(
		problem.kinematics.F,
		dolfin.dot(problem.permeability.tensor, problem.kinematics.F.T),
	)
	e1 = dolfin.Constant((1.0, 0.0))

	problem.add_foi(expr=k_l_cur_expr, fs=problem.mfoi_fs, name="K_l_curr", update_type="project")

	k_l_curr_xx_foi = problem.add_foi(
		expr=dolfin.inner(e1, dolfin.dot(k_l_cur_expr, e1)),
		fs=problem.sfoi_fs,
		name="K_l_curr_xx",
		update_type="project",
	)
	problem.add_foi(
		expr=problem.permeability.tensor,
		fs=problem.mfoi_fs,
		name="K_l_ref",
		update_type="project",
	)

	# ------------------------- Qois ------------------------- #
	problem.add_qoi(
		name="pressure_right",
		expr=problem.pl_subsol.subfunc,
		point=[geometry_config.length, geometry_config.width / 2],
		update_type="direct",
	)

	problem.add_qoi(
		name="Displacement",
		expr=problem.displacement_subsol.subfunc[0],
		point=[0, geometry_config.width / 2],
		update_type="direct",
	)

	surf_local = dolfin.assemble(dolfin.Constant(1.0) * problem.dS(int(RectangleMarker.RIGHT)))
	computed = 1.0
	surf_global = dolfin.MPI.sum(dolfin.MPI.comm_world, surf_local) / dolfin.MPI.sum(dolfin.MPI.comm_world, computed)

	problem.add_qoi(
		name="klxxds",
		expr=1 / surf_global * dolfin.inner(e1, dolfin.dot(k_l_cur_expr, e1)) * problem.dS(int(RectangleMarker.RIGHT)),
	)

	problem.add_qoi(
		name="k_l_curr_bottom_xx",
		expr=k_l_curr_xx_foi.func,
		point=[geometry_config.length, geometry_config.width / 2],
		update_type="direct",
	)
	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, results_base_name: Path, outputs_base_name: Path, user_inputs: UserInputs
) -> bool:
	r"""Solve with Newton and the adaptive time integrator (:math:`\Delta t` doubled or halved).

	Args:
	    problem: Problem.
	    results_base_name: Prefix of the XDMF and QOI files.
	    outputs_base_name: Prefix of the ``.sta`` and ``.out`` logs.
	    user_inputs: Inputs.

	Returns:
	    True if the integration completed.

	Raises:
	    AssertionError: If the integration fails.
	"""
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={
			"sol_tol": user_inputs.sol_tol,
			"n_iter_max": user_inputs.n_iter_max,
		},
		relax_type="constant",
		write_iter=False,
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.time_integrator_param,
		print_out=str(outputs_base_name),  # type: ignore
		print_sta=str(outputs_base_name),  # type: ignore
		write_qois=str(results_base_name) + "-qois",  # type: ignore
		write_sol=str(results_base_name),  # type: ignore
	)

	success = integrator.integrate()
	assert success, "Integration failed. Aborting."
	integrator.close()
	comm.Barrier()

	return success


def post_processing(
	problem: dolfin_mech.problems.Problem,
	results_base_name: Path,
	images_folder: Path,
	geometry_config: RectangleGeometry,
) -> None:
	r"""Compare with Terzaghi: :math:`p`, :math:`u` and :math:`e(t)` plots (rank 0).

	.. math::
		c_v = k M, \qquad M = \frac{E (1 - \nu)}{(1 + \nu)(1 - 2\nu)}

	Args:
	    problem: Solved problem.
	    results_base_name: Prefix of the ``.dat`` and ``.xdmf`` files.
	    images_folder: Folder of the figures.
	    geometry_config: Rectangle geometry.
	"""
	longitudinal_modulus = materials.get_longitudinal_modulus_young_poisson(
		float(problem.mat_params.young), float(problem.mat_params.poisson)
	)
	if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
		dolfin.info(f"Longitudinal modulus value M = {longitudinal_modulus:.4f}")

	cv = problem.hydraulic_conductivity_scalar * longitudinal_modulus
	begin_t_post_proc = time.time()
	t_list = None
	dat_file = str(results_base_name) + "-qois.dat"

	comm.Barrier()
	if rank == 0:
		if Path(dat_file).exists():
			df_dat = pandas.read_csv(
				dat_file,
				sep=r"\s+",
				skiprows=1,
				names=["t", "pressure_right", "Displacement", "klxxds", "k_l_curr_bottom_xx"],
			)
			t_list = df_dat["t"].values
			pl_list = df_dat["pressure_right"].values
			u_list = df_dat["Displacement"].values
			k_l_curr_bottom_xx = df_dat["k_l_curr_bottom_xx"].values
			klxxds = df_dat["klxxds"].values

			post_process.plot_p_vs_p_analytics(
				pl_list,
				t_list,
				str(images_folder) + "/" + "pressure_vs_time.png",
				geometry_config.length,
				[geometry_config.length, geometry_config.width / 2],
				problem.left_pressure,
				cv,
				0.0,
				200,
			)

			post_process.plot_data(
				u_list,
				t_list,
				("Axial displacement (m)", "time (s)"),
				str(images_folder) + "/" + "displacement_vs_time.png",
			)

			post_process.plot_data(
				k_l_curr_bottom_xx[1:],
				t_list[1:],
				("k_l_curr_bottom_xx", "time (s)"),
				str(images_folder) + "/" + "k_l_curr_bottom_xx.png",
			)

			post_process.plot_data(
				klxxds[1:],
				t_list[1:],
				("klxxds", "time (s)"),
				str(images_folder) + "/" + "klxxds.png",
			)
		else:
			logging.getLogger(__name__).error(f"QoI file not found: {dat_file}")

	comm.Barrier()
	t_list = comm.bcast(t_list, root=0)

	# Error computation (only single rank for now)
	nb_ranks = dolfin.MPI.sum(dolfin.MPI.comm_world, 1.0)

	if nb_ranks <= 1 and t_list is not None:
		function_space = problem.pl_subsol.fs.collapse()

		# Capture the result in a single variable to avoid unpacking errors
		error_result = post_process.compute_l2_error(
			function_space,
			t_list,
			geometry_config.length,
			problem.left_pressure,
			cv,
			0.000001,
			200,
			str(results_base_name),
			"liquid_pressure",
		)
		l2_errors, times_plotted = error_result
		if l2_errors:
			post_process.plot_data(
				l2_errors,
				times_plotted,
				("L2 Error Norm (Pa) ; P_0 = 100 Pa", "Time (t)"),
				str(images_folder / "L2_error_vs_time.png"),
			)
			print(f"Success. Plot saved to {images_folder / str('L2_error_vs_time.png')}")

			msg = (
				f"L2 error in pressure: min: {numpy.min(l2_errors):.4e}, mean: {numpy.mean(l2_errors):.4e},"
				f"max: {numpy.max(l2_errors):.4e}, std: {numpy.std(l2_errors):.4e}"
			)
			print(msg)
		else:
			print("Warning: L2 error computation returned None. Check if result files exist.")

	end_t = time.time()
	elapsed = end_t - begin_t_post_proc
	t_hours, rem = divmod(elapsed, 3600)
	tmin, tsec = divmod(rem, 60)
	if rank == 0:
		logging.getLogger(__name__).info(f"Post processing operated in {int(t_hours)}h {int(tmin)}m {tsec:.2f}s.")


# ----------------------------------- #
#            Main Script              #
# ----------------------------------- #
if __name__ == "__main__":
	io.configure_logging(rank)

	# FE Solving & Post-Proc
	sim_success = main()
	io.exit_now(0 if sim_success else 1)
