# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #


"""-----------------------------------.

This module simulates pure haptotaxis of cells within a hydrogel
using FEniCS/dolfin and dolfin_mech.
"""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import dolfin
import dolfin_mech

from fenicsoft import io, operators
from fenicsoft.mesh_geometries import (
	CylinderGeometry,
	CylinderMeshGenerator,
	GmshKeys,
	MeshOptions,
)

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


# =====================================================================
# CONFIGURATION
# =====================================================================
@dataclass(frozen=True)
class UserInputs:
	"""Configuration parameters for the pure haptotaxis simulation.

	Attributes:
	    project_prefix: Base directory for output files.
	    stem_name: Base name for the simulation outputs.
	    stem_mesh_name: Base name for the mesh files.
	    regenerate_mesh: Flag to force mesh regeneration.
	    radius: Radius of the cylinder geometry.
	    height: Height of the cylinder geometry.
	    min_char_length: Minimum characteristic length for the mesh.
	    max_char_length: Maximum characteristic length for the mesh.
	    loc_bc: Local boundary condition coordinates (x, y, z).
	    steps: Sequence of simulation steps.
	    v_ci: Cell intrinsic velocity.
	    hapt_coeff: Pure haptotaxis coefficient.
	    rho_s: Density of the solid phase.
	    phi_c_init: Initial central cell volume fraction.
	    phi_c_max: Maximum cell volume fraction.
	    quadrature_degree: Quadrature degree for integration.
	    n_iter_max: Maximum number of nonlinear solver iterations.
	    sol_tol: Tolerances for the solver (1 single unknown: Phi_c).
	    time_integrator_param: Parameters for the time integrator.
	    cell_fraction_family: Finite element family (e.g. "CG", "DG") for the cell fraction subsol.
	    cell_fraction_name: Name given to the cell fraction subsol.
	    cell_fraction_degree: Polynomial degree for the cell fraction subsol.
	    dummy_displacement_family: Finite element family (e.g. "CG", "DG") for the dummy (zero)
	        displacement function used to build the kinematics.
	    dummy_displacement_name: Name given to the dummy (zero) displacement function.
	    dummy_displacement_degree: Polynomial degree for the dummy (zero) displacement function.
	"""

	project_prefix: Path = Path("./outputs_cells_playground")
	stem_name: str = "haptotaxis_test"
	stem_mesh_name: str = "cylinder_mesh"
	regenerate_mesh: bool = True

	radius: float = 3e-3
	height: float = 1.5e-3
	min_char_length: float = radius / 15
	max_char_length: float = radius / 15
	loc_bc: tuple[float, float, float] = (0.0, 0.0, 0.0)

	# Simulation parameters (1 single 10-day step for clear observation)
	steps: Sequence[io.Step] = field(
		default_factory=lambda: [
			io.Step(duration=30.0, init_dt=0.1, min_dt=0.01),
		]
	)

	# Biological parameters
	v_ci: float = 2e-6
	hapt_coeff: float = 1e-4
	diff_coeff: float = 1e-6
	prol_coeff: float = 0.25
	rho_s: float = 1.0
	phi_c_init: float = 0.01
	phi_c_max: float = 0.05

	quadrature_degree: int = 4
	n_iter_max: int = 10

	cell_fraction_family: str = "CG"
	cell_fraction_name: str = "cell_fraction"
	cell_fraction_degree: int = 1
	dummy_displacement_family: str = "CG"
	dummy_displacement_name: str = "zero_displacement"
	dummy_displacement_degree: int = 1

	sol_tol: list[float] = field(default_factory=lambda: [1e-6])
	time_integrator_param: dict[str, int] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)


# =====================================================================
# 3. MAIN ROUTINE
# =====================================================================
def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Executes the pure haptotaxis simulation.

	Initializes the mesh, sets up the FEniCS/dolfin_mech problem,
	applies static fields and initial conditions, and runs the time integration.

	Args:
	    user_inputs: An instance of UserInputs containing simulation parameters.
	        Defaults to the standard UserInputs().

	Returns:
	    bool: True if the integration completes successfully, False otherwise.
	"""
	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"
	geometry_config = CylinderGeometry(radius=user_inputs.radius, height=user_inputs.height)

	# --- Meshing ---
	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		if rank == 0:
			if simulation_paths.mesh_folder.exists():
				shutil.rmtree(simulation_paths.mesh_folder)
			simulation_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			mesh_options = MeshOptions(
				min_size=user_inputs.min_char_length,
				max_size=user_inputs.max_char_length,
				generate_quads=False,
				extra_opts={GmshKeys.TERMINAL: 0, GmshKeys.OPTIMIZE_NETGEN: 1},
			)

			with CylinderMeshGenerator(geometry_config, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=False)
		comm.Barrier()

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, _, _ = io.mesh.load_mesh_data(xdmf_base_path)

	# --- dolfin_mech Problem Initialization ---
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh)
	problem.set_measures(domains=domains_mf)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=user_inputs.cell_fraction_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	fs_vec = dolfin.VectorFunctionSpace(
		mesh, user_inputs.dummy_displacement_family, user_inputs.dummy_displacement_degree
	)
	u_dummy = dolfin.Function(fs_vec, name=user_inputs.dummy_displacement_name)
	problem.kinematics = dolfin_mech.kinematics.Kinematics(U=u_dummy, U_old=u_dummy)

	for element in user_inputs.steps:
		problem.add_step(Deltat=element.duration, dt_ini=element.init_dt, dt_min=element.min_dt)

	# --- Creation of static field Phi_s (Linear gradient along Z) ---
	# Denser at the bottom (Z=0): 0.05. Less dense at the top (Z=h): 0.01.
	phis_expr = dolfin.Expression("0.01 + 0.04 * (h - x[2]) / h", h=user_inputs.height, degree=1)
	phis_func = dolfin.interpolate(phis_expr, problem.phic_subsol.fs)

	# --- Initialization of Phi_c (A blob in the center to observe its movement) ---
	x0, y0, z0 = user_inputs.loc_bc
	z_mid = z0 + user_inputs.height / 2.0
	r_blob = user_inputs.radius / 4.0

	phic_ini_expr = dolfin.Expression(
		"A * exp(-(pow(x[0]-x0, 2) + pow(x[1]-y0, 2) + pow(x[2]-z_mid, 2)) / pow(R, 2))",
		A=user_inputs.phi_c_init,
		x0=x0,
		y0=y0,
		z_mid=z_mid,
		R=r_blob,
		degree=1,
	)
	phi_c_init_func = dolfin.interpolate(phic_ini_expr, problem.phic_subsol.fs)
	problem.phic_subsol.func.vector()[:] = phi_c_init_func.vector()
	problem.phic_subsol.func_old.vector()[:] = phi_c_init_func.vector()

	static_phis_path = str(xdmf_base_path) + "_static_phis.xdmf"
	with dolfin.XDMFFile(comm, static_phis_path) as f:
		phis_func.rename("Static_Phi_s", "Collagen gradient")
		f.write(phis_func, 0.0)

	operator_rate = operators.ChangeRate(
		function=problem.phic_subsol.subfunc,
		function_old=problem.phic_subsol.func_old,
		test=problem.phic_subsol.dsubtest,
		dx=problem.dV,
	)

	operator_proliferation = operators.cell.SaturatedProliferation(
		problem.phic_subsol.subfunc,
		user_inputs.prol_coeff,
		user_inputs.phi_c_max,
		problem.phic_subsol.dsubtest,
		problem.dV,
	)

	operator_haptotaxis = operators.cell.SaturatedHaptotaxisFlux(
		problem.phic_subsol.subfunc,
		phis_func,
		user_inputs.rho_s,
		problem,
		user_inputs.hapt_coeff,
		user_inputs.phi_c_max,
		problem.phic_subsol.dsubtest,
		problem.dV,
	)

	# operator_proliferation = operators.cell.Proliferation(
	# 	problem.phic_subsol.subfunc, user_inputs.prol_coeff, problem.phic_subsol.dsubtest, problem.dV
	# )

	# operator_haptotaxis = operators.cell.HaptotaxisFlux(
	# 	problem.phic_subsol.subfunc,
	# 	phis_func,
	# 	user_inputs.rho_s,
	# 	problem,
	# 	user_inputs.hapt_coeff,
	# 	problem.phic_subsol.dsubtest,
	# 	problem.dV,
	# )

	operator_diffusion = operators.cell.IsotropicDiffusion(
		problem.phic_subsol.subfunc,
		problem,
		user_inputs.diff_coeff,
		problem.phic_subsol.dsubtest,
		problem.dV,
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=operator_rate, k_step=index_step)
		problem.add_operator(operator=operator_haptotaxis, k_step=index_step)
		problem.add_operator(operator=operator_diffusion, k_step=index_step)
		problem.add_operator(operator=operator_proliferation, k_step=index_step)

	# --- Solver ---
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
		print_out=str(simulation_paths.outputs_base_name),  # type: ignore
		print_sta=str(simulation_paths.outputs_base_name),  # type: ignore
		write_sol=str(simulation_paths.results_base_name),  # type: ignore
	)

	success = integrator.integrate()
	integrator.close()

	if rank == 0:
		logging.getLogger(__name__).info(f"Haptotaxis test completed successfully: {success}")

	return success


if __name__ == "__main__":
	io.configure_logging(rank)
	main(UserInputs())
