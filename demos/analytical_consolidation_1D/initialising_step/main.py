# ----------------------------------- #
# Author:          Thomas Lavigne       #
# Affiliation:     LMS, Polytechnique   #
# Fund:            ANR ROSALY           #
# Date:            18-12-2025           #
# ----------------------------------- #

r"""Baseline implementation of Monolithic Small-Strain Poromechanics.

This module provides a reference implementation of a coupled poromechanical system
using FEniCS wrapper [dolfin_mech](https://github.com/mgenet/dolfin_mech)
([docs](https://th0maslavigne.github.io/dolfin_mech_doc/)).
It is designed to model the interaction between fluid pressure and
solid deformation in a porous medium, specifically simulating a 1D-style
compression test (Terzaghi's problem) in a 2D domain $\Omega$ of boundary $\partial \Omega$.

.. image:: ./resources/geometry_bcs.png
   :align: center
   :alt: Geometry and Boundary Conditions
   :width: 600px

Problem Description
-------------------
The simulation considers a rectangular domain of length $L$. An external pressure
$\mathcal{P}_{ext}$ is applied at the left boundary ($x=0$), while the fluid is
allowed to drain ($p^f = 0$). The right, top, and bottom boundaries are
constrained to prevent normal fluid flow and specific solid displacements.

Mathematical Formulation
------------------------
The problem is formulated in the reference configuration using a monolithic approach
where the displacement and pressure fields are solved simultaneously.

**Unknowns:**
    * Solid displacement: $\mathbf{u} \in [H^1(\Omega)]^{dim}$
    * Fluid pressure: $p \in L^2(\Omega)$

**Mass Balance (Continuity Equation):**
    The rate of change in fluid content is balanced by the flux (Darcy's Law):

    $$\mathcal{R}_p = \int_{\Omega_0} \left( \dot{J} \delta p
    + \nabla_X p \cdot \mathbf{K} \cdot \nabla_X (\delta p) \right) dV = 0$$

**Momentum Balance (Equilibrium Equation):**
    The total stress is decomposed into effective solid stress and fluid pressure
    (Biot's theory):

    $$\mathcal{R}_u = \int_{\Omega_0} \left( \mathbf{P}_{\text{eff}}
    - J p \mathbf{F}^{-T} \right) : \nabla_X (\delta \mathbf{u}) \, dV
    - \int_{\partial \Omega_{0, N}} \mathbf{t}_0 \cdot \delta \mathbf{u} \, dA = 0$$

Boundary Conditions
-------------------
* **At $x = 0$ (Inlet):** External traction $\mathcal{P}_{ext}$ applied; drained condition $p^f = 0$.
* **At $x = L$ (Outlet):** Fixed solid displacement $\mathbf{u} = \mathbf{0}$; no normal fluid flow.
* **Top/Bottom Walls:** No normal solid displacement $u_y = 0$; no normal fluid flow.

Initial Conditions
------------------
To simulate the instantaneous loading of a saturated medium, the fluid pressure
field is initialized to be in equilibrium with the applied external load:

* **Fluid Pressure:** $p(x, y, t=0) = \mathcal{P}_{ext}$ throughout the domain $\Omega$.
* **Displacement:** $\mathbf{u}(x, y, t=0) = \mathbf{0}$.



This setup ensures that at the first increment, the fluid carries the entire
applied load, which then dissipates over time as drainage occurs at $x = 0$.
"""

import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Tuple

import dolfin
import dolfin_mech
import numpy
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

parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
	sys.path.append(parent_dir)


import post_process  # noqa: E402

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
	"""Orchestrates the FEM simulation and post-processing.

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
	problem = set_boundary_neumann(problem)
	problem = set_weak_form(problem)
	problem = set_qois_fois(problem, geometry_config)

	# Solve
	success = solve_problem(problem, results_base_name, outputs_base_name)

	# Execution time logging
	end_t = time.time()
	elapsed = end_t - begin_t_fem
	t_hours, rem = divmod(elapsed, 3600)
	tmin, tsec = divmod(rem, 60)

	if rank == 0:
		logging.getLogger(__name__).info(f"FEM operated in {int(t_hours)}h {int(tmin)}m {tsec:.2f}s.")

	# Post-process results
	if success:
		post_processing(problem, results_base_name, images_folder, geometry_config, mesh)

	return success


# --------------------------------------------------------- #
#                 Environment & Pre-processing              #
# --------------------------------------------------------- #


def configure_environment(project_prefix: Path, base_name: str) -> Tuple[Path, Path, Path, Path, Path]:
	"""Initialize the simulation workspace and establish path conventions.

	This function sets up a standardized directory structure for poromechanical
	simulations. It ensures that output directories exist and provides
	fully qualified paths for mesh files, XDMF results, and plot exports.

	.. note::
	    This function is MPI-aware. Directory creation is performed exclusively
	    by the root process (rank 0), followed by a global barrier to ensure
	    all processes proceed only once the filesystem is ready.

	Args:
	----
	    project_prefix (Path): The root directory where the simulation
	        workspace will be established.
	    base_name (str): The common naming prefix used for generated
	        files (e.g., 'poromechanics_case_01').

	Returns:
	-------
	    Tuple[Path, Path, Path, Path, Path]: A collection of paths structured as:
	        * ``mesh_folder``: Path to store generated .msh and .xml meshes.
	        * ``results_folder``: Path for simulation data (XDMF/HDF5).
	        * ``images_folder``: Path for exported PNGs and Matplotlib plots.
	        * ``outputs_base_name``: Root-level file prefix for general logs.
	        * ``results_base_name``: Result-specific prefix (includes the results folder).

	Example:
	-------
	    >>> mesh, res, img, out_prefix, res_prefix = configure_environment(Path("./sim"), "test")
	    >>> print(res_prefix)
	    PosixPath('sim/results/test')

	"""
	if rank == 0:
		if project_prefix.exists():
			logging.getLogger(__name__).info(f"Cleaning project directory: {project_prefix}")
			shutil.rmtree(project_prefix)

	# Ensure all ranks wait until Rank 0 has finished deleting the folder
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
	"""Configure global logging behavior and suppress FEniCS-specific verbosity.

	This function streamlines console output for parallel execution. It sets a
	standard timestamped format, silences noisy underlying libraries (FFC, UFL),
	and ensures that only the root process provides high-level progress updates.

	.. note::
	    To prevent interleaved output in parallel environments, this function
	    demotes all non-root ranks to ``ERROR`` level logging, effectively
	    restricting ``INFO`` and ``WARNING`` messages to Rank 0.

	Args:
	----
	    rank (int): The MPI rank of the current process (typically from
	        ``comm.Get_rank()``).

	Returns:
	-------
	    logging.Logger: A configured logger instance for the current module.

	Example:
	-------
	    >>> logger = configure_logging(comm.Get_rank())
	    >>> logger.info("Assembling stiffness matrix...")
	    # Only prints once, even if running on 64 cores.

	"""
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
	r"""Construct the poromechanical problem object, defining function spaces and time steps.

	This function configures the mixed finite element formulation and the
	temporal discretization. It specifically implements a Taylor-Hood-like
	element pair to ensure numerical stability between displacement and pressure.

	.. note::
	    **Element Stability:** The displacement field uses $P_2$ (quadratic)
	    Lagrange elements, while the liquid pressure uses $P_1$ (linear) elements.
	    This $\mathbb{P}_k / \mathbb{P}_{k-1}$ pairing satisfies the
	    Ladyshenskaya-Babuška-Brezzi (LBB) condition, preventing pressure
	    oscillations (spurious modes).

	**Time Stepping Strategy:**
	    1. **Initial Impulse:** A near-instantaneous step ($10^{-6}$ s) to
	       establish the initial undrained pressurized state.
	    2. **Consolidation:** A long-term phase (15 s) to observe the
	       dissipation of pore pressure and subsequent solid deformation.

	Args:
	----
	    mesh (dolfin.Mesh): The triangulated domain.
	    domains_mf (dolfin.MeshFunction): Subdomain markers (cell-wise).
	    boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
	    points_mf (dolfin.MeshFunction): Point markers for singular constraints.

	Returns:
	-------
	    dolfin_mech.Problem: A fully initialized problem container including:
	        * **Sub-solutions:** Displacement ($\mathbf{u}$) and Pressure ($p$).
	        * **Kinematics:** Updates for finite strain/displacement.
	        * **Time Sequence:** A list of configured simulation increments.

	"""
	quadrature_degree = 4
	steps = [
		{"duration": 0.000001, "dt_ini": 0.000001, "dt_min": 0.000001},
		{"duration": 15, "dt_ini": 15 / 200, "dt_min": 15 / 200},
	]

	problem = dolfin_mech.Problem()
	problem.left_pressure = 100

	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(
		domains=domains_mf,
		boundaries=boundaries_mf,
		points=points_mf,
	)
	problem.set_quadrature_degree(quadrature_degree=quadrature_degree)

	problem.displacement_degree = 2
	problem.displacement_subsol = problem.add_vector_subsol(
		name="displacement", family="CG", degree=problem.displacement_degree
	)

	problem.pressure_degree = problem.displacement_degree - 1
	problem.pl_subsol = problem.add_scalar_subsol(
		name="liquid_pressure",
		family="CG",
		degree=problem.pressure_degree,
		init_val=problem.left_pressure,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = dolfin_mech.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	for element in steps:
		problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])

	return problem


def set_boundary_dirichlet(problem: dolfin_mech.Problem, boundaries_mf: dolfin.MeshFunction) -> dolfin_mech.Problem:
	r"""Apply Dirichlet boundary conditions to the displacement and pressure fields.

	This function implements the constraints depicted in the problem geometry,
	handling the transition from an initially pressurized state to a drained
	boundary at the inlet ($x=0$).

	**Pressure Boundary Conditions:**
	    * **Step 0 (Impulse):** Pressure at the LEFT boundary transitions from
	      the initial value ($\mathcal{P}_{ext}$) to $0.0$ to initiate
	      the drainage process.
	    * **Step 1 (Consolidation):** The LEFT boundary is maintained at $p^f = 0$.

	**Displacement Boundary Conditions (Roller & Fixed):**
	    * **BACK/FRONT (Top/Bottom):** $u_y = 0$ is enforced, simulating a
	      confined condition (no-slip/roller) where expansion is only 1D.
	    * **RIGHT ($x=L$):** $u_x = 0$ is enforced, representing a rigid
	      impermeable wall.

	Args:
	----
	    problem (dolfin_mech.Problem): The problem container to update.
	    boundaries_mf (dolfin.MeshFunction): Facet markers identifying the
	        LEFT, RIGHT, FRONT, and BACK boundaries.

	Returns:
	-------
	    dolfin_mech.Problem: The problem object with updated Dirichlet
	        constraints assigned to specific time steps.

	"""
	# Pressure BCs
	problem.add_constraint(
		V=problem.pl_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=RectangleMarker.LEFT,
		val_ini=problem.left_pressure,  # Fixed from initial_pressure
		val_fin=0.0,
		k_step=0,
	)
	problem.add_constraint(
		V=problem.pl_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=RectangleMarker.LEFT,
		val=0.0,
		k_step=1,
	)

	# Displacement BCs
	for index_step in range(len(problem.steps)):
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

	return problem


def set_boundary_neumann(problem: dolfin_mech.Problem) -> dolfin_mech.Problem:
	r"""Apply external mechanical traction (Neumann condition) to the inlet boundary.

	This function implements the external pressure loading $\mathcal{P}_{ext}$
	on the left boundary ($x=0$). This load represents the total stress
	applied to the poromechanical system, which is initially balanced by
	pore pressure and gradually transferred to the solid skeleton.

	.. image:: ./resources/geometry_bcs.png
	   :align: center
	   :width: 400px

	**Operator Details:**
	    * **Type:** ``SurfacePressureLoadingOperator`` acting on the solid phase.
	    * **Target:** The LEFT facet marker (defined in ``RectangleMarker``).
	    * **Magnitude:** Set to ``problem.left_pressure``, maintaining a
	      constant total stress across both the impulse and consolidation steps.

	Args:
	----
	    problem (dolfin_mech.Problem): The problem container holding the
	        kinematics and displacement test functions.

	Returns:
	-------
	    dolfin_mech.Problem: The problem with the Neumann surface loading
	        operators registered for all simulation steps.

	"""
	operator_neumann = dolfin_mech.SurfacePressureLoadingOperator(
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(RectangleMarker.LEFT)),
		P_val=problem.left_pressure,
	)
	problem.add_operator(operator=operator_neumann, k_step=0)
	problem.add_operator(operator=operator_neumann, k_step=1)
	return problem


def set_weak_form(problem: dolfin_mech.Problem) -> dolfin_mech.Problem:
	r"""Define the governing variational statements for coupled poromechanics.

	This function assembles the weak form by registering operators for the
	solid phase equilibrium and fluid mass conservation. It implements a
	fully coupled formulation where the Jacobian $J$ links volumetric
	deformation to fluid content changes.

	**Constitutive Models:**
	    * **Solid Phase:** St. Venant-Kirchhoff hyperelasticity (PK2 formulation)
	      modeling the effective stress of the porous skeleton.
	    * **Fluid Phase:** Isotropic Darcy flow characterized by hydraulic
	      conductivity $\mathbf{K}_l$.

	**Operators Overview:**
	    * ``DarcyGradient``: Models pore pressure diffusion ($-\nabla p \cdot \mathbf{K} \cdot \nabla \delta p$).
	    * ``ChangeRate``: Couples kinematics to mass balance via the rate of change
	      of the determinant of the transformation gradient ($\dot{J}$).
	    * ``HyperElasticityOperator``: Computes the internal virtual work of the
	      solid matrix.
	    * ``FluidStress``: Accounts for the fluid pressure contribution to the
	      total stress ($J p \mathbf{F}^{-T}$).

	Args:
	----
	    problem (dolfin_mech.Problem): The problem container to populate
	        with weak form operators.

	Returns:
	-------
	    dolfin_mech.Problem: The problem with the full set of governing
	        equations applied to all time steps.

	"""
	problem.hydraulic_conductivity_scalar = 1.8e-15 / 1e-2  # [$m^2 Pa^{-1} s^{-1}$]

	mat_params = {
		"model": "Kirchhoff",
		"parameters": {"E": 5e3, "nu": 0.4},
		"flow": {
			"K_l": dolfin.as_tensor(
				[
					[problem.hydraulic_conductivity_scalar, 0],
					[0, problem.hydraulic_conductivity_scalar],
				]
			)
		},
	}
	problem.mat_params = mat_params

	operator_darcy_gradient = rosaly_hydrogels.operators.DarcyGradient(
		function=problem.pl_subsol.subfunc,
		test=problem.pl_subsol.dsubtest,
		conductivity=mat_params["flow"]["K_l"],
		dx=problem.dV,
	)

	operator_change_rate = rosaly_hydrogels.operators.ChangeRate(
		function=problem.kinematics.J,
		function_old=problem.kinematics.J_old,
		test=problem.pl_subsol.dsubtest,
		dx=problem.dV,
	)

	operator_solid_stress = dolfin_mech.HyperElasticityOperator(
		U=problem.displacement_subsol.subfunc,
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		material_model=mat_params["model"],
		material_parameters=mat_params["parameters"],
		measure=problem.dV,
		formulation="PK2",
	)

	operator_liquid_stress = rosaly_hydrogels.operators.FluidStress(
		kinematics=problem.kinematics,
		function=problem.pl_subsol.subfunc,
		displacement=problem.displacement_subsol.subfunc,
		test=problem.displacement_subsol.dsubtest,
		measure=problem.dV,
		formulation="PK2",
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=operator_darcy_gradient, k_step=index_step)
		problem.add_operator(operator=operator_change_rate, k_step=index_step)
		problem.add_operator(operator=operator_solid_stress, k_step=index_step)
		problem.add_operator(operator=operator_liquid_stress, k_step=index_step)

	return problem


def set_qois_fois(problem: dolfin_mech.Problem, geometry_config: RectangleGeometry) -> dolfin_mech.Problem:
	r"""Define Fields of Interest (FOIs) and Quantities of Interest (QOIs) for post-processing.

	This function sets up the diagnostic variables required to evaluate the
	simulation's physical validity. It defines spatial tensor fields (FOIs)
	and scalar "probes" (QOIs) at critical geometric locations.

	**Hydraulic Conductivity Mapping:**
	    The permeability tensor is mapped from the reference configuration to
	    the current configuration using the Piola transformation:
	    $$\mathbf{k}_{curr} = \frac{1}{J} \mathbf{F} \cdot \mathbf{K}_{ref} \cdot \mathbf{F}^T$$
	    This accounts for the geometric changes in pore structure during compression.

	**Quantities of Interest (Monitoring Probes):**
	    * **Pressure Right:** Pore pressure monitored at the impermeable wall ($x=L$).
	    * **Displacement:** Horizontal settlement monitored at the loading inlet ($x=0$).
	    * **Permeability Flux:** Integrated $x$-component of the current conductivity
	      across the right boundary.

	Args:
	----
	    problem (dolfin_mech.Problem): The problem container to update.
	    geometry_config (RectangleGeometry): Geometric parameters used to
	        locate probe points (e.g., $L$, $W$).

	Returns:
	-------
	    dolfin_mech.Problem: The problem object with registered FOIs for
	        XDMF export and QOIs for time-series logging.

	"""
	problem.set_foi_finite_elements_DG(degree=0)
	problem.set_foi_function_spaces()

	k_l_cur_expr = (1.0 / problem.kinematics.J) * dolfin.dot(
		problem.kinematics.F,
		dolfin.dot(problem.mat_params["flow"]["K_l"], problem.kinematics.F.T),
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
		expr=problem.mat_params["flow"]["K_l"],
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


def solve_problem(problem: dolfin_mech.Problem, results_base_name: Path, outputs_base_name: Path) -> bool:
	"""Execute the temporal integration of the poromechanical system.

	This function instantiates the nonlinear Newton-Raphson solver and the
	adaptive time-integrator. It manages the iterative solution of the coupled
	system across the specified time steps, handling file I/O for both
	spatial fields (XDMF) and scalar quantities of interest (DAT).

	**Solver Configuration:**
	    * **Newton-Raphson:** Uses a constant relaxation approach with a strict
	      tolerance ($10^{-10}$) across all sub-solutions (displacement and pressure).
	    * **Adaptive Time-Stepping:** The integrator monitors the number of
	      iterations required for convergence. It "accelerates" (doubles $dt$)
	      if the system converges quickly and "decelerates" (halves $dt$)
	      if the nonlinearities prove difficult to resolve.

	**Output Management:**
	    * ``results_base_name``: Primary path for spatial solution fields
	      and field-of-interest (FOI) data.
	    * ``outputs_base_name``: Destination for solver statistics (``.sta``)
	      and convergence logs (``.out``).

	Args:
	----
	    problem (dolfin_mech.Problem): The fully configured poromechanical
	        problem with weak forms, BCs, and FOIs.
	    results_base_name (Path): Prefix for XDMF and HDF5 solution data.
	    outputs_base_name (Path): Prefix for solver performance metadata.

	Returns:
	-------
	    bool: True if the entire temporal sequence reached completion successfully.

	Raises:
	------
	    AssertionError: If the integrator fails to converge within the
	        minimum time-step limits.

	"""
	solver_param = {"sol_tol": [1e-10], "n_iter_max": 32}
	time_integrator_param = {
		"n_iter_for_accel": 4,
		"n_iter_for_decel": 16,
		"accel_coeff": 2,
		"decel_coeff": 2,
	}

	solver = dolfin_mech.NonlinearSolver(
		problem=problem,
		parameters={
			"sol_tol": solver_param["sol_tol"] * len(problem.subsols),
			"n_iter_max": solver_param["n_iter_max"],
		},
		relax_type="constant",
		write_iter=False,
	)

	integrator = dolfin_mech.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=time_integrator_param,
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
	problem: dolfin_mech.Problem,
	results_base_name: Path,
	images_folder: Path,
	geometry_config: RectangleGeometry,
	mesh: dolfin.Mesh,
) -> None:
	r"""Perform automated data analysis, V&V comparison, and visualization.

	This function processes the raw simulation output by:
	1. Calculating the **Longitudinal Modulus** ($M$) and **Consolidation
	   Coefficient** ($c_v$) from material parameters.
	2. Extracting Quantities of Interest (QOIs) from generated data files.
	3. Generating comparison plots between numerical results and the
	   **Terzaghi analytical solution**.
	4. Computing temporal $L^2$ error norms to quantify solver accuracy.

	**Consolidation Theory:**
	    The rate of pressure dissipation is governed by:
	    $$c_v = k \cdot M = k \cdot \frac{E(1-\nu)}{(1+\nu)(1-2\nu)}$$
	    where $k$ is the hydraulic conductivity.

	.. note::
	    **MPI Handling:** Plotting and file reading are restricted to Rank 0 to
	    prevent filesystem conflicts. The time-step list is broadcast to all
	    ranks to facilitate parallel error computation where applicable.

	Args:
	----
	    problem (dolfin_mech.Problem): The solved problem containing
	        material parameters.
	    results_base_name (Path): Prefix for the ``.dat`` and ``.xdmf`` files.
	    images_folder (Path): Destination directory for PNG plots.
	    geometry_config (RectangleGeometry): Geometric metadata for
	        analytical scaling.
	    mesh (dolfin.Mesh): The computational mesh used for error projections.

	"""
	longitudinal_modulus = rosaly_hydrogels.materials.get_longitudinal_modulus_young_poisson(
		problem.mat_params["parameters"]["E"], problem.mat_params["parameters"]["nu"]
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
	configure_logging(rank)

	project_prefix = Path("./outputs")
	(
		mesh_f,
		res_f,
		img_f,
		out_bn,
		res_bn,
	) = configure_environment(project_prefix, "consolidation_1D")

	# FE Solving & Post-Proc
	sim_success = main(mesh_f, img_f, out_bn, res_bn)
