# ----------------------------------- #
# Author:          Thomas Lavigne       #
# Affiliation:     LMS, Polytechnique   #
# Fund:            ANR ROSALY           #
# Date:            18-12-2025           #
# ----------------------------------- #

r"""Execute a two-step transient thermal diffusion simulation on a rectangle.

This module provides a structured implementation of a heat equation solver
using FEniCS wrapper [dolfin_mech](https://github.com/mgenet/dolfin_mech)
([docs](https://th0maslavigne.github.io/dolfin_mech_doc/)).
It simulates temperature evolution in a solid medium with a Dirichlet boundary condition at the left inlet.

This module models a 2D heat equation where an initially uniform temperature
field ($100^{\circ}C$) is subjected to a sudden boundary temperature drop
at the inlet ($x=0$). The simulation is split into two temporal phases to
capture the initial perturbation and subsequent long-term diffusion.

Mathematical Formulation
------------------------
The transient heat equation is solved using an Implicit Euler scheme:

$$\rho C_p \frac{T - T_n}{\Delta t} - \nabla \cdot (k \nabla T) = 0$$

**Unknowns:**
    * Temperature: $T \in H^1(\Omega)$

Boundary Conditions
-------------------
* **Step 0 (Impulse):** Left boundary ($x=0$) transitions from $T_{initial}$ to $0.0$.
* **Step 1 (Diffusion):** Left boundary is maintained at $T = 0.0$.
* **Other boundaries:** Adiabatic (natural $\nabla T \cdot \mathbf{n} = 0$).

Initial Conditions
------------------
* **Temperature:** $T(x, y, t=0) = 100.0$ throughout the domain $\Omega$.
"""

import logging
import shutil
import time
from pathlib import Path
from typing import Tuple

import dolfin
import dolfin_mech
import matplotlib
import pandas

import rosaly_hydrogels
from rosaly_hydrogels.debug.mesh import get_mesh_object_size_stats
from rosaly_hydrogels.mesh_geometries import (
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMarker,
	RectangleMeshGenerator,
)

# Configure matplotlib for headless environments
matplotlib.use("Agg")

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# --------------------------------------------------------- #
#                     Core Orchestration                    #
# --------------------------------------------------------- #


def main(
	mesh_folder: Path,
	images_folder: Path,
	outputs_base_name: Path,
	results_base_name: Path,
) -> bool:
	"""Orchestrates the two-step thermal FEM simulation.

	Args:
	----
		mesh_folder: Path to store mesh files.
		images_folder: Path to store plots.
		outputs_base_name: Prefix for general output files.
		results_base_name: Prefix for simulation result files.

	Returns:
	-------
		bool: True if the integration was successful.

	"""
	(
		mesh,
		domains_mf,
		boundaries_mf,
		points_mf,
		geometry_config,
	) = create_mesh(mesh_folder)

	begin_t_fem = time.time()

	# Initialization and Assembly
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf)
	problem = set_boundary_dirichlet(problem, boundaries_mf)
	problem = set_weak_form(problem)
	problem = set_qois(problem, geometry_config)

	# Solve
	success = solve_problem(problem, results_base_name, outputs_base_name)

	# Execution time logging
	elapsed = time.time() - begin_t_fem
	t_hours, rem = divmod(elapsed, 3600)
	tmin, tsec = divmod(rem, 60)

	if rank == 0:
		logging.getLogger(__name__).info(f"FEM operated in {int(t_hours)}h {int(tmin)}m {tsec:.2f}s.")

	# Post-process results
	if success:
		post_processing(results_base_name, images_folder)

	return success


# --------------------------------------------------------- #
#                 Environment & Pre-processing              #
# --------------------------------------------------------- #


def configure_environment(project_prefix: Path, base_name: str) -> Tuple[Path, Path, Path, Path, Path]:
	"""Initialize the simulation workspace and established path conventions."""
	if rank == 0:
		if project_prefix.exists():
			shutil.rmtree(project_prefix)

	comm.Barrier()
	mesh_folder = project_prefix / "mesh"
	results_folder = project_prefix / "results"
	images_folder = project_prefix / "images"

	if rank == 0:
		for folder in [mesh_folder, results_folder, images_folder]:
			folder.mkdir(parents=True, exist_ok=True)

	comm.Barrier()
	outputs_base_name = project_prefix / base_name
	results_base_name = results_folder / base_name

	return mesh_folder, results_folder, images_folder, outputs_base_name, results_base_name


def configure_logging(rank: int) -> logging.Logger:
	"""Configure global logging behavior and suppress FEniCS-specific verbosity."""
	logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
	logger = logging.getLogger(__name__)

	for component in ["ffc", "FFC", "ufl", "dolfin"]:
		logging.getLogger(component).setLevel(logging.WARNING)

	if rank != 0:
		logging.getLogger().setLevel(logging.ERROR)
	else:
		logging.getLogger().setLevel(logging.INFO)
		print("dolfin version: ", dolfin.__version__)
	return logger


# --------------------------------------------------------- #
#                     Mesh & Problem Setup                  #
# --------------------------------------------------------- #


def create_mesh(
	mesh_folder: Path,
) -> Tuple[
	dolfin.Mesh,
	dolfin.MeshFunction,
	dolfin.MeshFunction,
	dolfin.MeshFunction,
	RectangleGeometry,
]:
	"""Generate a discretized rectangular domain and initialize mesh markers.

	This function orchestrates the full mesh pipeline: defining geometry,
	invoking GMSH for triangulation, converting raw MSH data to XDMF for
	high-performance parallel reading, and loading MeshFunctions for
	boundary conditions and domain subdomains.

	.. note::
	    **Parallel Execution:** Mesh generation and XDMF conversion occur
	    exclusively on Rank 0. A global MPI barrier and broadcast ensure that
	    all ranks wait for the filesystem to be ready before collectively
	    loading the mesh via dolfin-native parallel I/O.

	Args:
	----
	    mesh_folder (Path): Directory where GMSH (.msh) and XDMF files
	        will be generated or retrieved.

	Returns:
	-------
	    Tuple: A 5-element tuple containing:
	        * ``mesh`` (dolfin.Mesh): The parallel-distributed mesh object.
	        * ``domains_mf`` (dolfin.MeshFunction): Cell markers for physical subdomains.
	        * ``boundaries_mf`` (dolfin.MeshFunction): Facet markers for BC application (e.g., $x=0$, $x=L$).
	        * ``points_mf`` (dolfin.MeshFunction): Vertex markers for point-wise constraints.
	        * ``geometry_config`` (RectangleGeometry): The geometric parameters (length, width) used.

	Example:
	-------
	    >>> mesh, _, boundaries, _, config = create_mesh(Path("./mesh"))
	    >>> print(f"Domain Length: {config.length}")

	"""
	begin_t = time.time()
	# Problem-specific dimensions: L = 1e-4, W = 1e-5
	geometry_config = RectangleGeometry(length=1e-4, width=1e-5)

	mesh_options = MeshOptions(
		min_size=geometry_config.length / 50,
		max_size=geometry_config.length / 50,
		generate_quads=False,
		extra_opts={
			GmshKeys.TERMINAL: 0,
			GmshKeys.OPTIMIZE_NETGEN: 1,
		},
	)
	msh_file = None

	if rank == 0:
		with RectangleMeshGenerator(geometry_config, mesh_options, mesh_folder) as generator:
			msh_file = generator.generate(filename=Path("rectangle_mesh"))
		rosaly_hydrogels.io.convert_msh_to_xdmf(msh_file, prune_z=True)

	comm.Barrier()
	msh_file = comm.bcast(msh_file, root=0)
	xdmf_base_path = str(msh_file.parent / f"{msh_file.stem}")
	(
		mesh,
		domains_mf,
		boundaries_mf,
		points_mf,
	) = rosaly_hydrogels.io.mesh.load_mesh_data(xdmf_base_path)
	mean_h, std_dev_h = get_mesh_object_size_stats(mesh)

	dolfin.info("-" * 30)
	dolfin.info(f"Mesh Statistics for: {msh_file.stem}")
	dolfin.info(f"Mean Element Size:   {mean_h:.4e}")
	dolfin.info(f"Std Dev Size:        {std_dev_h:.4e}")
	dolfin.info("-" * 30)

	if rank == 0:
		logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f} seconds.")

	return mesh, domains_mf, boundaries_mf, points_mf, geometry_config


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
) -> dolfin_mech.Problem:
	"""Construct the thermal problem object and two-step temporal sequence."""
	quadrature_degree = 4
	problem = dolfin_mech.Problem()

	# Initial condition value
	problem.initial_temp = 100.0

	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)
	problem.set_quadrature_degree(quadrature_degree=quadrature_degree)

	problem.temp_degree = 1
	problem.temp_subsol = problem.add_scalar_subsol(
		name="temperature", family="CG", degree=problem.temp_degree, init_val=problem.initial_temp
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	# Two-step definition: Step 0 (Fast impulse), Step 1 (Long-term diffusion)
	steps = [
		{"duration": 0.00001, "dt_ini": 0.00001 / 1, "dt_min": 0.00001 / 1},
		{"duration": 1.0, "dt_ini": 1 / 20, "dt_min": 1 / 20},
	]

	for step in steps:
		problem.add_step(Deltat=step["duration"], dt_ini=step["dt_ini"], dt_min=step["dt_min"])

	return problem


def set_boundary_dirichlet(problem: dolfin_mech.Problem, boundaries_mf: dolfin.MeshFunction) -> dolfin_mech.Problem:
	"""Apply two-phase Dirichlet BCs to the temperature field."""
	# Step 0: Linear transition from Initial Temp to 0.0
	problem.add_constraint(
		V=problem.temp_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=RectangleMarker.LEFT,
		val_ini=problem.initial_temp,
		val_fin=0.0,
		k_step=0,
	)

	# Step 1: Fixed at 0.0
	problem.add_constraint(
		V=problem.temp_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=RectangleMarker.LEFT,
		val=0.0,
		k_step=1,
	)

	return problem


class OperatorThermalDiffusion(dolfin_mech.Operator):
	r"""Define the governing variational statement for transient thermal diffusion.

	This operator implements the weak form of the heat equation using a
	First-Order Implicit Euler temporal discretization. It balances the
	rate of internal energy change (storage) with heat conduction (Fourier's Law).

	**Mathematical Formulation:**
	The residual form $\mathcal{R}_T$ is defined as:

	$$\mathcal{R}_T = \int_{\Omega} \left( \rho C_p \frac{T - T_n}{\Delta t} v
	+ k \nabla T \cdot \nabla v \right) d\Omega = 0$$

	where:
	    * $T$ is the temperature at the current time step.
	    * $T_n$ is the temperature at the previous time step.
	    * $v$ is the scalar test function.
	    * $\Delta t$ is the time increment.
	"""

	def __init__(self, problem: dolfin_mech.Problem, k: float, rho_cp: float):
		r"""Initialize the thermal diffusion operator.

		Args:
		----
		    problem (dolfin_mech.Problem): The mechanics problem container holding
		        the temperature sub-solution and measures.
		    k (float): Thermal conductivity of the medium ($W \cdot m^{-1} \cdot K^{-1}$).
		    rho_cp (float): Volumetric heat capacity ($\rho \cdot C_p$, in $J \cdot m^{-3} \cdot K^{-1}$).

		"""
		super().__init__()
		temp = problem.temp_subsol.subfunc
		temp_n = problem.temp_subsol.func_old
		v = problem.temp_subsol.dsubtest

		self.measure = problem.dV
		self.tv_dt = dolfin_mech.TimeVaryingConstant(1.0)  # Placeholder
		dt = self.tv_dt.val

		# Storage + Conduction
		self.res_form = (
			rho_cp * (temp - temp_n) / dt * v * self.measure
			+ k * dolfin.dot(dolfin.grad(temp), dolfin.grad(v)) * self.measure
		)

	def set_dt(self, dt: float):
		r"""Update the time step value in the weak form.

		This method is called by the dolfin_mech TimeIntegrator at each increment
		to ensure the temporal term remains accurate during adaptive stepping.

		Args:
		----
		    dt (float): The current time increment $\Delta t$.

		"""
		self.tv_dt.set_value(dt)


def set_weak_form(problem: dolfin_mech.Problem) -> dolfin_mech.Problem:
	"""Define and register the thermal operator for all steps."""
	k_therm = 0.6
	rho_cp = 4.1e6

	op_therm = OperatorThermalDiffusion(problem, k_therm, rho_cp)

	for k_step in range(len(problem.steps)):
		problem.add_operator(operator=op_therm, k_step=k_step)

	return problem


def set_qois(problem: dolfin_mech.Problem, geometry_config: RectangleGeometry) -> dolfin_mech.Problem:
	"""Define temperature monitoring probes."""
	pts = {
		"temp_right": [geometry_config.length, geometry_config.width / 2],
		"temp_middle": [geometry_config.length / 2, geometry_config.width / 2],
		"temp_left": [0.0, geometry_config.width / 2],
	}

	for name, coord in pts.items():
		problem.add_qoi(
			name=name,
			expr=problem.temp_subsol.subfunc,
			point=coord,
			update_type="direct",
		)
	return problem


def solve_problem(problem: dolfin_mech.Problem, results_base_name: Path, outputs_base_name: Path) -> bool:
	"""Execute the temporal integration."""
	solver_param = {"sol_tol": [1e-16], "n_iter_max": 32}
	time_integrator_param = {"n_iter_for_accel": 4, "n_iter_for_decel": 16, "accel_coeff": 2, "decel_coeff": 2}

	solver = dolfin_mech.NonlinearSolver(
		problem=problem,
		parameters={
			"sol_tol": solver_param["sol_tol"] * len(problem.subsols),
			"n_iter_max": solver_param["n_iter_max"],
			"linear_solver_type": "petsc",
		},
		relax_type="constant",
	)

	integrator = dolfin_mech.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=time_integrator_param,
		print_out=str(outputs_base_name),  # type:ignore
		print_sta=str(outputs_base_name),  # type:ignore
		write_qois=str(results_base_name) + "-qois",  # type:ignore
		write_sol=str(results_base_name),  # type:ignore
	)

	success = integrator.integrate()
	integrator.close()
	comm.Barrier()
	return success


def post_processing(results_base_name: Path, images_folder: Path) -> None:
	"""Generate plots from the QoI data file."""
	dat_file = str(results_base_name) + "-qois.dat"

	if rank == 0:
		if Path(dat_file).exists():
			df = pandas.read_csv(
				dat_file, sep=r"\s+", skiprows=1, names=["t", "temp_right", "temp_middle", "temp_left"]
			)

			for loc in ["right", "middle", "left"]:
				import sys

				parent_dir = str(Path(__file__).resolve().parent.parent)
				if parent_dir not in sys.path:
					sys.path.append(parent_dir)

				import post_process  # noqa: E402

				post_process.plot_data(
					df[f"temp_{loc}"].values,  # type:ignore
					df["t"].values,  # type:ignore
					(f"Temperature {loc} (°C)", "time (s)"),
					str(images_folder / f"temp_{loc}.png"),
				)
		else:
			logging.getLogger(__name__).error(f"QoI file not found: {dat_file}")


# ----------------------------------- #
#            Main Script              #
# ----------------------------------- #

if __name__ == "__main__":
	logger = configure_logging(rank)

	project_prefix = Path("./outputs")
	(
		mesh_f,
		res_f,
		img_f,
		out_bn,
		res_bn,
	) = configure_environment(project_prefix, "temperature_diffusion_2steps")

	sim_success = main(mesh_f, img_f, out_bn, res_bn)
# EoF
