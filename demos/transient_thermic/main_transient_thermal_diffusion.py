# ----------------------------------- #
# Author:        Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:          ANR ROSALY           #
# Date:          18-12-2025           #
# ----------------------------------- #
#
"""Execute a transient thermal diffusion simulation on a rectangle.

This module sets up and solves a 2D heat equation problem using dolfin_mech.
It covers automated mesh generation with GMSH, finite element assembly,
time integration, and automated post-processing of temperature quantities
of interest (QoIs).

Author:
    Thomas Lavigne (LMS, Polytechnique)
Date:
    18-12-2025
"""

#
import logging
import time
from pathlib import Path

#
import dolfin
import dolfin_mech
import matplotlib
import pandas
import post_process

#
import rosaly_hydrogels
from rosaly_hydrogels.debug.mesh import get_mesh_object_size_stats
from rosaly_hydrogels.mesh_geometries import (
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMarker,
	RectangleMeshGenerator,
)

#
# Configure matplotlib
matplotlib.use("Agg")
#
# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
#
# --- ADD THESE LINES TO SILENCE FENICS INTERNALS ---
logging.getLogger("ffc").setLevel(logging.WARNING)
logging.getLogger("FFC").setLevel(logging.WARNING)
logging.getLogger("ufl").setLevel(logging.WARNING)
logging.getLogger("dolfin").setLevel(logging.WARNING)
#
# Get MPI communicator and rank
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)
#
if rank != 0:
	logging.getLogger().setLevel(logging.ERROR)
else:
	logging.getLogger().setLevel(logging.INFO)
	print("dolfin version: ", dolfin.__version__)


#
# ----------------------------------- #
#           Specific functions        #
# ----------------------------------- #
#
def main() -> bool:
	"""Execute the FEM solving process for thermal diffusion.

	This function initializes the dolfin_mech problem, sets up function spaces,
	defines kinematics/steps, applies boundary conditions, and integrates
	the variational form over time.

	Returns:
	    bool: True if the time integration completed successfully, False otherwise.

	"""
	# ------------------------- Initialise ------------------------- #
	if rank == 0:
		logger.info("Start FEM solving.")
	# initialize
	problem = dolfin_mech.Problem()
	# load mesh
	problem.set_mesh(mesh, define_facet_normals=True)
	# identify dV and dS based on tags
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)
	#
	problem.set_quadrature_degree(quadrature_degree=quadrature_degree)
	#
	# ------------------------- unknowns ------------------------- #
	# set subsols
	# temperature and initial value
	temp_init = initial_temp
	problem.temp_degree = 1
	problem.temp_subsol = problem.add_scalar_subsol(
		name="temperature", family="CG", degree=problem.temp_degree, init_val=temp_init
	)
	#
	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()
	#
	# ------------------------- Kinematics ------------------------- #
	#
	# do not exist here
	#
	# ------------------------- Step ------------------------- #
	#
	for element in steps:
		problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])
	#
	# ------------------------- Dirichlet BCs ------------------------- #
	#
	# BCs for all steps:
	for index_step, _step_step in enumerate(problem.steps):
		problem.add_constraint(
			V=problem.temp_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=RectangleMarker.LEFT,
			val=0.0,
			k_step=index_step,
		)
	# ensure consistency between BCs and initial conditions (global + initial step)
	for constraint in problem.constraints:
		constraint.bc.apply(problem.sol_func.vector())
	if len(problem.steps) > 0:
		for constraint in problem.steps[0].constraints:
			constraint.bc.apply(problem.sol_func.vector())

	#
	# ------------------------- Neumann BCs ------------------------- #
	#
	#
	# ------------------------- Residual / Weak form ------------------------- #
	class OperatorThermalDiffusion(dolfin_mech.Operator):
		"""Define the variational form for thermal diffusion using Implicit Euler."""

		def __init__(self, problem: dolfin_mech.Problem, k: float, rho_cp: float):
			"""Initialize the operator with thermal conductivity and heat capacity.

			Args:
			    problem (dolfin_mech.Problem): The mechanics problem container.
			    k (float): Thermal conductivity.
			    rho_cp (float): Volumetric heat capacity.

			"""
			super().__init__()
			# Récupération des fonctions inconnues (T) et de test (v)
			temp = problem.temp_subsol.subfunc
			v = problem.temp_subsol.dsubtest
			temp_n = problem.temp_subsol.func_old  # Température au pas précédent

			self.measure = problem.dV
			self.tv_dt = dolfin_mech.TimeVaryingConstant(0.0)
			dt = self.tv_dt.val

			# Forme variationnelle (Euler Implicite)
			# Terme de stockage + Terme de conduction
			self.res_form = (
				rho_cp * (temp - temp_n) / dt * v * self.measure
				+ k * dolfin.dot(dolfin.grad(temp), dolfin.grad(v)) * self.measure
			)

		def set_dt(self, dt: float):
			"""Update the time step value in the weak form without recompilation."""
			self.tv_dt.set_value(dt)
			# print(float(self.tv_dt.val))

	k_therm = 0.6
	rho_cp = 4.1e6
	op_therm = OperatorThermalDiffusion(problem, k_therm, rho_cp)
	problem.add_operator(operator=op_therm, k_step=0)
	#
	# ------------------------- Qois ------------------------- #
	#
	problem.add_qoi(
		name="temp_right",
		expr=problem.temp_subsol.subfunc,
		point=[geometry_config.length, geometry_config.width / 2],
		update_type="direct",
	)
	#
	problem.add_qoi(
		name="temp_middle",
		expr=problem.temp_subsol.subfunc,
		point=[geometry_config.length / 2, geometry_config.width / 2],
		update_type="direct",
	)
	#
	problem.add_qoi(
		name="temp_left",
		expr=problem.temp_subsol.subfunc,
		point=[0.0, geometry_config.width / 2],
		update_type="direct",
	)
	#
	#
	# ------------------------- Solver & Integrator ------------------------- #
	solver = dolfin_mech.NonlinearSolver(
		problem=problem,
		parameters={
			"sol_tol": solver_param["sol_tol"] * len(problem.subsols),
			"n_iter_max": solver_param["n_iter_max"],
			"linear_solver_type": "petsc",
		},
		relax_type="constant",
		write_iter=False,
	)
	#
	out_out = str(outputs_base_name)
	out_sol = str(results_base_name)
	#
	integrator = dolfin_mech.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=time_integrator_param,
		print_out=out_out,  # type: ignore
		print_sta=out_out,  # type: ignore
		write_qois=out_sol + "-qois",  # type: ignore
		write_sol=out_sol,  # type: ignore
	)
	#
	success = integrator.integrate()
	assert success, "Integration failed. Aborting."
	#
	integrator.close()
	#
	comm.Barrier()
	#
	return success


#
# ----------------------------------- #
#              Main Script            #
# ----------------------------------- #
#
if __name__ == "__main__":
	begin_t = time.time()
	#
	# ------------------------- Environment ------------------------- #
	project_prefix = Path("./outputs")
	#
	mesh_folder = project_prefix / "mesh"
	results_folder = project_prefix / "results"
	images_folder = project_prefix / "images"
	#
	for folder in [mesh_folder, results_folder, images_folder]:
		folder.mkdir(parents=True, exist_ok=True)
		#
	outputs_base_name = project_prefix / "temperature_diffusion"
	results_base_name = results_folder / "temperature_diffusion"
	#
	# ------------------------- User inputs ------------------------- #
	#
	# -------------------------- Geometry --------------------------- #
	#
	geometry_config = RectangleGeometry(
		length=1e-4,
		width=1e-5,
	)
	#
	mesh_options = MeshOptions(
		min_size=geometry_config.length / 50,
		max_size=geometry_config.length / 50,
		# it is hard to load the quads. try "Transfinite" (structured grid) algorithm in Gmsh: triangles recommended
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 0,  # "General.Terminal"
			GmshKeys.OPTIMIZE_NETGEN: 1,  # Legacy format
		},
	)
	#
	# ------------------ Initial conditions ------------------- #
	initial_temp = 100.0  # [degrees celcius]
	#
	# ---------------------- FE Problem ----------------------- #
	quadrature_degree = 4
	#
	steps = [
		{"duration": 1, "dt_ini": 1 / 20, "dt_min": 1 / 20},
		# {"duration":5 , "dt_ini":5/100, "dt_min":5/200},
	]
	#
	solver_param = {"sol_tol": [1e-16], "n_iter_max": 32}
	#
	time_integrator_param = {"n_iter_for_accel": 4, "n_iter_for_decel": 16, "accel_coeff": 2, "decel_coeff": 2}
	#
	# ------------------------- Mesh generation and loading ------------------------- #
	msh_file = None
	#
	# considering we generate on 1 CPU (default gmsh)
	if rank == 0:
		with RectangleMeshGenerator(geometry_config, mesh_options, mesh_folder) as generator:
			msh_file = generator.generate(filename=Path("rectangle_mesh"))
		rosaly_hydrogels.io.convert_msh_to_xdmf(msh_file, prune_z=True)
	#
	# Wait for Rank 0 to finish writing files to disk
	comm.Barrier()
	msh_file = comm.bcast(msh_file, root=0)
	xdmf_base_path = str(msh_file.parent / f"{msh_file.stem}")
	mesh, domains_mf, boundaries_mf, points_mf = rosaly_hydrogels.io.mesh.load_mesh_data(xdmf_base_path)
	#
	mean_h, std_dev_h = get_mesh_object_size_stats(mesh)
	#
	dolfin.info("-" * 30)
	dolfin.info(f"Mesh Statistics for: {msh_file.stem}")
	dolfin.info(f"Mean Element Size:   {mean_h:.4e}")
	dolfin.info(f"Std Dev Size:        {std_dev_h:.4e}")
	dolfin.info("-" * 30)
	if rank == 0:
		logger.info(f"Mesh creation and loading completed in {time.time() - begin_t:.2f} seconds.")
	#
	# ------------------ FE Solving ------------------- #
	begin_t_fem = time.time()
	#
	success = main()
	#
	end_t = time.time()
	t_hours = int((end_t - begin_t_fem) // 3600)
	tmin = int(((end_t - begin_t_fem) % 3600) // 60)
	tsec = int(((end_t - begin_t_fem) % 3600) % 60)
	if rank == 0:
		logger.info(f"FEM operated in {t_hours:.2f} h {tmin:.2f} min {tsec:.2f} seconds.")
	#
	# ------------------ Post-Processing ------------------- #
	#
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
				names=["t", "temp_right", "temp_middle", "temp_left"],
			)
			t_list, tr_list, tm_list = df_dat["t"].values, df_dat["temp_right"].values, df_dat["temp_middle"].values
			tl_list = df_dat["temp_left"].values
		else:
			logger.error(f"QoI file not found: {dat_file}")
	comm.Barrier()
	t_list = comm.bcast(t_list, root=0)
	#
	if rank == 0:
		#
		post_process.plot_data(
			tr_list,  # type: ignore
			t_list,
			["Temperature right (°C)", "time (s)"],
			str(images_folder) + "/" + "temp_right.png",
		)
		#
		post_process.plot_data(
			tm_list,  # type: ignore
			t_list,
			["Temperature middle (°C)", "time (s)"],
			str(images_folder) + "/" + "temp_middle.png",
		)
		#
		post_process.plot_data(
			tl_list,  # type: ignore
			t_list,
			["Temperature left (°C)", "time (s)"],
			str(images_folder) + "/" + "temp_left.png",
		)
	end_t = time.time()
	t_hours = int((end_t - begin_t_post_proc) // 3600)
	tmin = int(((end_t - begin_t_post_proc) % 3600) // 60)
	tsec = int(((end_t - begin_t_post_proc) % 3600) % 60)
	if rank == 0:
		logger.info(f"Post processing operated in {t_hours:.2f} h {tmin:.2f} min {tsec:.2f} seconds.")
# EoF
