# ----------------------------------- #
# Author:		  Thomas Lavigne	   #
# Affiliation:	 LMS, Polytechnique   #
# Fund:			ANR ROSALY		   #
# Date:			18-12-2025		   #
# ----------------------------------- #

r"""Inflation of a Poromechanical domain.

This module provides a reference implementation of a coupled poromechanical system.
It is designed to model the interaction between fluid pressure and
solid deformation in a porous medium, specifically simulating the inflation of a
hydrogel block from an internal microchannel (cylindrical inclusion).

.. image:: /_static/resources/bcs_hydrogel.png
   :align: center
   :alt: Geometry and Boundary Conditions
   :width: 600px

Problem Description
-------------------
The simulation considers a 3D domain :math:`\Omega_0` (Box) containing a cylindrical
void representing a vessel. A gradient pressure
:math:`\mathcal{P}_{ext} = P_0 + \Delta P (\mathbf{X} - \mathbf{X}_0) \cdot \mathbf{N}_0`
is applied at the internal vessel boundary.

**Physics & Diagnostics:**

    * **Finite Strain:** Formulated in the reference configuration using a monolithic u-p coupling.

    * **Constitutive Modeling:** Uses a Neo-Hookean hyperelastic matrix for the solid phase and Darcy's law for fluid.

    * **State Variables:** Exports Green-Lagrange strain (:math:`\mathbf{E}_{gl}`)
		and Cauchy stress tensors (Total and Solid-only) to monitor structural integrity.

    * **Deformation Tracking:** Probes the internal channel wall at cardinal positions
		(top, bottom, front, back) to reconstruct 3D deformation profiles.

Strong Form
-----------
Equations are derived assuming incompressibility of both solid grains and fluid phases.

**1. Momentum Balance (Total Mixture):**

.. math::
	\nabla \cdot \boldsymbol{\sigma}_{\text{tot}} + \mathbf{f} = \mathbf{0}
	\quad \text{with} \quad \boldsymbol{\sigma}_{\text{tot}} = \boldsymbol{\sigma}_{s}^{\text{eff}} - p \mathbf{I}

**2. Mass Conservation (Global Continuity):**

.. math::
	\nabla \cdot \mathbf{v}^s - \nabla \cdot (\mathbf{k} \nabla p^f ) = 0

Weak Form
---------
The problem is solved using a Taylor-Hood-like element pair (:math:`P_k / P_{k-1}`)
to satisfy the LBB stability condition.

**Momentum Balance:**

.. math::
   \mathcal{R}_u = \int_{\Omega_0} \left( \mathbf{P}_{\text{eff}}
   - J p \mathbf{F}^{-T} \right) : \nabla_X (\delta \mathbf{u}) \, d\Omega_0
   - \int_{\partial \Omega_{0, N}} \mathbf{t}_0 \cdot \delta \mathbf{u} \, d\partial \Omega_0 = 0

**Mass Balance:**

.. math::
   \mathcal{R}_p = \int_{\Omega_0} \left( \dot{J} \delta p
   + \nabla_X p \cdot \mathbf{K} \cdot \nabla_X (\delta p) \right) d\Omega_0 = 0

Boundary Conditions
-------------------
* **Inlet/Internal:** Surface pressure gradient applied to the cylinder wall.
* **Top Face:** Drained condition (:math:`p^f = 0`).
* **Bottom Face:** Fully clamped (:math:`\mathbf{u} = \mathbf{0}`).
* **Lateral Faces:** Normal displacement restricted (:math:`u_n = 0`).

Initial Conditions
------------------
* **Fluid Pressure:** :math:`p(x, y, t=0) = 0` (Initially unpressurized).
* **Displacement:** :math:`\mathbf{u}(x, y, t=0) = \mathbf{0}`.
"""

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import dolfin
import dolfin_mech
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rosaly_hydrogels import io, operators
from rosaly_hydrogels.debug.mesh import get_mesh_object_size_stats
from rosaly_hydrogels.mesh_geometries import (
	CubeMinusCylinderGeometry,
	CubeMinusCylinderMarker,
	CubeMinusCylinderMeshGenerator,
	GmshKeys,
	MeshOptions,
	RefinementZone,
)

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# --------------------------------------------------------- #
# Core Orchestration					#
# --------------------------------------------------------- #


@dataclass(frozen=True)
class UserInputs:
	"""Configuration parameters for the 3D hydrogel inflation simulation.

	This class centralizes geometric, material, and numerical settings for
	simulating a microchannel (cylinder) embedded within a hydrogel block (box).
	It is based on the experimental setup described in Dessalles et al. (2022),
	using a reduced domain for computational efficiency.

	"The hydrogel block formed inside the housing chamber was 15×2×3 mm (L×W×H)...
	The microchannel was positioned far from all walls... ~400μm from the bottom
	coverslip, 1 mm from the side walls..."
	[Dessalles et al 2022](https://doi.org/10.1088/1758-5090/ac2baa)

	Attributes:
		project_prefix (Path): Root directory for simulation outputs.
		stem_name (str): Base filename for results and logs.
		stem_mesh_name (str): Filename for the generated Gmsh mesh.
		regenerate_mesh (bool): If True, forces mesh regeneration even if files exist.

		length_box (float): Longitudinal dimension of the hydrogel block (m).
		width_box (float): Transverse dimension (width) of the hydrogel block (m).
		height_box (float): Vertical dimension (height) of the hydrogel block (m).
		vessel_center (Tuple): (x, y, z) coordinates for the start of the microchannel.
		vessel_vector (Tuple): Vector (dx, dy, dz) defining the channel orientation/length.
		vessel_radius (float): Radius of the microchannel (m).

		min_char_length (float): Minimum element size for the mesh (m).
		max_char_length (float): Maximum element size for the mesh (m).
		refinement_cylinder (Tuple): Mesh refinement parameters specifically for the
			cylinder interface (e.g., thickness, inner size, outer size).
		gmsh_extra_opts (dict): Dictionary of Gmsh-specific configuration keys
			(e.g., meshing algorithms, tolerances).

		initial_pressure (float): Magnitude of the initial internal pressure load (Pa).
		inlet_pressure (float): Magnitude of the inlet gradient pressure load (Pa).
		delta_gradient_pressure (float): Magnitude of the DP gradient pressure load (Pa).
		quadrature_degree (int): Integration degree for the weak form assembly.
		sol_tol (list[float]): Absolute solver tolerances for [displacement, pressure].
		function_degree (int): FE degree for displacement (Pressure is degree - 1).
		foi_degree (int): Field of Interest (FOI) finite element degree.

		steps (Sequence[dict[str, float]]): Temporal phases defining duration,
			initial time-step, and minimum time-step.
		hydraulic_conductivity_scalar (float): Effective hydraulic conductivity.
		hydraulic_conductivity_matrix (Any): Dolfin tensor representation of
			anisotropic permeability.
		mat_params (dict[str, Any]): Constitutive model type (e.g., 'Kirchhoff')
			and associated elastic parameters (E, nu).
		time_integrator_param (dict[str, int]): Parameters for adaptive time-stepping
			(acceleration/deceleration thresholds and coefficients).
		n_iter_max (int): Maximum allowed Newton-Raphson iterations per time step.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "hydrogel_inflation"
	stem_mesh_name: str = "cubeminuscylinder_mesh"
	regenerate_mesh: bool = False
	# length_box: float = 15e-3
	# width_box: float = 2e-3
	# height_box: float = 3e-3
	# vessel_center: Tuple = (0, 1e-3, 4e-4)
	# vessel_vector: Tuple = (15e-3, 0, 0)
	# vessel_radius: float = 120e-6 / 2
	# min_char_length: float = 1e-4 / 10
	# max_char_length: float = 5e-4
	# refinement_cylinder: Tuple = (3e-5, 1.5e-4, 6e-4)
	length_box: float = 4e-3
	width_box: float = 1e-3
	height_box: float = 2e-3
	vessel_center: Tuple[float, float, float] = (0, 0.5e-3, 3e-4)
	vessel_vector: Tuple[float, float, float] = (4e-3, 0, 0)
	vessel_radius: float = 120e-6 / 2
	min_char_length: float = 2e-5
	max_char_length: float = 1e-3
	refinement_cylinder: Tuple[float, float, float] = (3e-5, 5e-5, 2e-4)

	gmsh_extra_opts: Any = field(
		default_factory=lambda: {
			GmshKeys.TERMINAL: 1,  # Keep this 1 to monitor the cylinder surface progress
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay: Excellent for high-quality triangles
			GmshKeys.ALGORITHM_3D: 10,  # HXT: Fast 3D tetrahedral meshing
			GmshKeys.OPTIMIZE_NETGEN: 1,  # High-quality tet optimization
			GmshKeys.GEOMETRY_TOLERANCE: 1e-8,
		}
	)

	initial_pressure: float = 0.0
	inlet_pressure: float = 100
	delta_gradient_pressure: float = 70
	quadrature_degree: int = 4

	sol_tol: Any = field(default_factory=lambda: [1e-10, 1e-10])
	function_degree: int = 2
	foi_degree: int = 0

	steps: Sequence[Any] = field(
		default_factory=lambda: [
			{"duration": 15, "dt_ini": 15 / 3, "dt_min": 15 / 3},
		]
	)

	hydraulic_conductivity_scalar: float = 1.8e-15 / 1e-2
	hydraulic_conductivity_matrix: Any = dolfin.as_tensor(
		[
			[1.8e-15 / 1e-2, 0, 0],
			[0, 1.8e-15 / 1e-2, 0],
			[0, 0, 1.8e-15 / 1e-2],
		]
	)

	mat_params: Any = field(
		default_factory=lambda: {
			"model": "NH",  # "Kirchhoff",
			"parameters": {"E": 5e3, "nu": 0.4},
		}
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


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Orchestrates the poromechanical FEM simulation and post-processing.

	This function coordinates the full simulation lifecycle: environment setup,
	mesh generation (conditional), problem assembly, solving, and post-processing.
	It is MPI-aware, ensuring filesystem operations and data synchronization
	are handled correctly across multiple processes.

	Args:
		user_inputs (UserInputs): Instance of UserInputs dataclass containing
			geometric, material, and solver parameters. Defaults to a standard
			UserInputs configuration.

	Returns:
		bool: True if the simulation and temporal integration reached completion
			successfully; False otherwise.
	"""
	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	geometry_config = CubeMinusCylinderGeometry(
		length=user_inputs.length_box,
		width=user_inputs.width_box,
		height=user_inputs.height_box,
		cyl_center=user_inputs.vessel_center,
		cyl_vector=user_inputs.vessel_vector,
		cyl_radius=user_inputs.vessel_radius,
	)

	refinements: List[RefinementZone] = [
		RefinementZone(
			marker=CubeMinusCylinderMarker.CYL_WALL,
			min_size=user_inputs.refinement_cylinder[0],
			dist_min=user_inputs.refinement_cylinder[1],
			dist_max=user_inputs.refinement_cylinder[2],
		),
	]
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
					GmshKeys.TERMINAL: 1,  # Keep this 1 to monitor the cylinder surface progress
					GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay: Excellent for high-quality triangles
					GmshKeys.ALGORITHM_3D: 10,  # HXT: Fast 3D tetrahedral meshing
					GmshKeys.OPTIMIZE_NETGEN: 1,  # High-quality tet optimization
					GmshKeys.GEOMETRY_TOLERANCE: 1e-8,
				},
				refinements=refinements,
			)

			with CubeMinusCylinderMeshGenerator(
				geometry_config, mesh_options, simulation_paths.mesh_folder
			) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=False)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)

	get_mesh_object_size_stats(mesh)

	begin_t_fem = time.time()

	# Initialization and Assembly
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)
	problem = set_boundary_dirichlet(problem, boundaries_mf)
	problem = set_boundary_neumann(problem)
	problem = set_weak_form(problem, user_inputs)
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

	if success and rank == 0:
		# Note: TimeIntegrator appends "-qois.dat" to the write_qois path
		qoi_path = Path(f"{simulation_paths.results_base_name}-qois.dat")
		plot_3d_channel(
			dat_file=qoi_path,
			length=geometry_config.length,
			radius=geometry_config.cyl_radius,
			y_c=geometry_config.cyl_center[1],
			z_c=geometry_config.cyl_center[2],
			output_path=simulation_paths.images_folder / "channel_3d_deformation.png",
		)

	return success


# --------------------------------------------------------- #
# Mesh & Problem Setup				  #
# --------------------------------------------------------- #


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Initializes the poromechanical problem, function spaces, and time steps.

	This function sets up the mixed finite element formulation (u-p coupling)
	and the temporal discretization. It implements a Taylor-Hood-like element
	pair to ensure numerical stability.

	Note:
		**Element Stability:** The displacement field uses :math:`P_k` Lagrange
		elements, while the liquid pressure uses :math:`P_{k-1}` elements. This
		pairing satisfies the Ladyshenskaya-Babuška-Brezzi (LBB) condition,
		preventing spurious pressure oscillations.



	**Time Stepping Strategy:**

		1. **Consolidation:** A long-term phase to observe the dissipation
		   of pore pressure and skeletal deformation.

	Args:
		mesh (dolfin.Mesh): The computational domain mesh.
		domains_mf (dolfin.MeshFunction): Subdomain markers for cell-wise data.
		boundaries_mf (dolfin.MeshFunction): Facet markers for BC application.
		points_mf (dolfin.MeshFunction): Point markers for singular constraints.
		user_inputs (UserInputs): Configuration dataclass containing degrees
			of freedom and time-step definitions.

	Returns:
		dolfin_mech.problems.Problem: An initialized problem container with sub-solutions,
			kinematics, and the configured time sequence.
	"""
	problem = dolfin_mech.problems.Problem()
	problem.inlet_pressure = user_inputs.inlet_pressure
	problem.delta_gradient_pressure = user_inputs.delta_gradient_pressure

	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(
		domains=domains_mf,
		boundaries=boundaries_mf,
		points=points_mf,
	)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	problem.displacement_degree = user_inputs.function_degree
	problem.displacement_subsol = problem.add_vector_subsol(
		name="displacement", family="CG", degree=problem.displacement_degree
	)

	problem.pressure_degree = problem.displacement_degree - 1
	problem.pl_subsol = problem.add_scalar_subsol(
		name="liquid_pressure",
		family="CG",
		degree=problem.pressure_degree,
		init_val=user_inputs.initial_pressure,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	for element in user_inputs.steps:
		problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	r"""Applies 3D Dirichlet boundary conditions for displacement and liquid pressure.

	This function defines the essential constraints for a hydrogel block constrained
	within a housing chamber. It ensures structural stability by fixing the base
	and applying roller-like conditions to the lateral walls, while setting a
	drained condition at the top surface.

	**Displacement Boundary Conditions:**

	    * **Lateral Walls (LEFT/RIGHT):** :math:`u_x = 0`. Restricts expansion in the x-direction.
	    * **Confined Walls (FRONT/BACK):** :math:`u_y = 0`. Restricts expansion in the y-direction.
	    * **Base (BOTTOM):** :math:`\mathbf{u} = \mathbf{0}`. Fully clamped support representing coverslip interface.

	**Pressure Boundary Conditions:**

	    * **Upper Interface (TOP):** :math:`p = 0.0`. Represents a drained condition at the open top of the hydrogel.
	    * **Others:** Implicitly zero-flux (impermeable) unless specified as a Neumann load (inside the microchannel).

	Consistency between Initial Conditions (IC) and Boundary Conditions (BC)
	is enforced by applying the constraints directly to the initial solution vector.

	Args:
	    problem (dolfin_mech.problems.Problem): The poromechanical problem container
	        storing solution functions and steps.
	    boundaries_mf (dolfin.MeshFunction): Facet markers identifying the
	        geometric boundaries (LEFT, RIGHT, FRONT, BACK, BOTTOM, TOP).

	Returns:
	    dolfin_mech.problems.Problem: The problem object with step-specific
	        Dirichlet constraints registered.
	"""
	for index_step in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(0),
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.LEFT,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(0),
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.RIGHT,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(1),
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.FRONT,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(1),
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.BACK,
			val=0.0,
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.BOTTOM,
			val=[0.0, 0.0, 0.0],
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.TOP,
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
	r"""Applies a pressure gradient load to the internal microchannel surface.

	This function implements a Neumann boundary condition on the inner wall of the
	cylinder (microchannel). Unlike a uniform surface pressure, this operator
	allows for a pressure that varies spatially, simulating the hydraulic gradient
	experienced by the hydrogel during perfusion.

	**Loading Details:**

	    * **Type:** ``SurfacePressureGradient`` acting on the displacement field.
	    * **Target:** The ``CYL_WALL`` facet marker (internal microchannel surface).
	    * **Reference Point (X0):** The longitudinal position where the base pressure :math:`P_0` is defined.
	    * **Gradient (DP):** The rate of change of pressure along the axis defined by :math:`N_0`.

	The resulting total stress on the boundary is expressed as:

	.. math::
	    P(x) = P_0 + \nabla P \cdot (X - X_0)

	Args:
	    problem (dolfin_mech.problems.Problem): The poromechanical problem container
	        containing kinematics, mesh data, and loading parameters.

	Returns:
	    dolfin_mech.problems.Problem: The problem object with the Neumann gradient
	        loading operator registered for the first simulation step.
	"""
	operator_neumann = dolfin_mech.operators.loading.SurfacePressureGradient(
		X=dolfin.SpatialCoordinate(problem.mesh),
		U=problem.displacement_subsol.subfunc,
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)),
		# possibility to get TimeVaryingConstant variables see the doc
		X0_val=[0.0, 0.0, 0.0],
		N0_val=[1.0, 0.0, 0.0],
		P0_val=problem.inlet_pressure,
		DP_val=problem.delta_gradient_pressure,
	)
	problem.add_operator(operator=operator_neumann, k_step=0)
	return problem


def set_weak_form(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> dolfin_mech.problems.Problem:
	r"""Defines the governing variational statements for coupled poromechanics.

	This function assembles the weak form by registering operators for solid
	phase equilibrium and fluid mass conservation. It implements a monolithic
	finite strain formulation where the Jacobian :math:`J` links volumetric
	deformation to fluid content changes.

	**Constitutive Models:**

		* **Solid Phase:** St. Venant-Kirchhoff hyperelasticity (PK2 formulation)
		  modeling the effective stress of the porous skeleton.
		* **Fluid Phase:** Isotropic Darcy flow characterized by hydraulic
		  conductivity :math:`\mathbf{K}_l`.



	**Operators Overview:**

		* ``DarcyGradient``: Models pore pressure diffusion
		  (:math:`-\nabla p \cdot \mathbf{K} \cdot \nabla \delta p`).
		* ``ChangeRate``: Couples kinematics to mass balance via the rate of
		  change of the determinant of the deformation gradient (:math:`\dot{J}`).
		* ``HyperElasticityOperator``: Computes the internal virtual work
		  of the solid matrix (effective stress).
		* ``FluidStress``: Accounts for the fluid pressure contribution to
		  the total stress (:math:`J p \mathbf{F}^{-T}`).

	Args:
		problem (dolfin_mech.problems.Problem): The problem container to populate
			with weak form operators.
		user_inputs (UserInputs): Configuration dataclass containing material
			properties and conductivity tensors.

	Returns:
		dolfin_mech.problems.Problem: The problem object with governing equations
			assigned to all simulation steps.
	"""
	problem.hydraulic_conductivity_scalar = user_inputs.hydraulic_conductivity_scalar

	problem.mat_params = user_inputs.mat_params

	operator_darcy_gradient = operators.DarcyGradient(
		function=problem.pl_subsol.subfunc,
		test=problem.pl_subsol.dsubtest,
		conductivity=user_inputs.hydraulic_conductivity_matrix,
		dx=problem.dV,
	)

	operator_change_rate = operators.ChangeRate(
		function=problem.kinematics.J,
		function_old=problem.kinematics.J_old,
		test=problem.pl_subsol.dsubtest,
		dx=problem.dV,
	)

	operator_solid_stress = dolfin_mech.operators.HyperElasticity(
		U=problem.displacement_subsol.subfunc,
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		material_model=problem.mat_params["model"],
		material_parameters=problem.mat_params["parameters"],
		measure=problem.dV,
		formulation="PK2",
	)

	operator_liquid_stress = operators.FluidStress(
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


def set_qois_fois(
	problem: dolfin_mech.problems.Problem, geometry_config: CubeMinusCylinderGeometry, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Defines FOIs for Strain, Total/Solid Stress, and Cylinder wall probes."""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	# --- 1. Green-Lagrange Strain ---
	# problem.kinematics.E is the Green-Lagrange strain tensor
	e_gl = problem.kinematics.E
	problem.add_foi(expr=e_gl, fs=problem.mfoi_fs, name="e_gl", update_type="project")

	# Von Mises Strain (Scalar invariant of the strain tensor)
	identity = dolfin.Identity(problem.mesh.geometry().dim())
	e_dev = e_gl - (1 / 3) * dolfin.tr(e_gl) * identity
	von_mises_strain = dolfin.sqrt(3 / 2 * dolfin.inner(e_dev, e_dev))
	problem.add_foi(expr=von_mises_strain, fs=problem.sfoi_fs, name="von_mises_strain", update_type="project")

	# --- 2. Material & Cauchy Stress (Solid and Total) ---
	# Instantiate the material law directly from dolfin_mech
	young = problem.mat_params["parameters"]["E"]
	nu = problem.mat_params["parameters"]["nu"]

	# Calculate C1 (shear-related parameter)
	c1_val = young / (4 * (1 + nu))

	# Correct instantiation: pass a dict containing 'C1'
	material = dolfin_mech.materials.elastic.NeoHookean(kinematics=problem.kinematics, parameters={"C1": c1_val})

	# S is the Second Piola-Kirchhoff (PK2) effective stress of the solid phase
	s_eff = material.Sigma
	ftranso = problem.kinematics.F
	detftransfo = problem.kinematics.J

	# Solid Cauchy Stress: sigma_s = (1/J) * F * S_eff * F.T
	sigma_s = (1.0 / detftransfo) * dolfin.dot(ftranso, dolfin.dot(s_eff, ftranso.T))
	problem.add_foi(expr=sigma_s, fs=problem.mfoi_fs, name="sigma_solid", update_type="project")

	# Total Cauchy Stress: sigma_tot = sigma_s - p*I
	sigma_tot = sigma_s - problem.pl_subsol.subfunc * identity
	problem.add_foi(expr=sigma_tot, fs=problem.mfoi_fs, name="sigma_total", update_type="project")

	# Von Mises Stress (Solid phase)
	s_dev_s = sigma_s - (1 / 3) * dolfin.tr(sigma_s) * identity
	von_mises_sigma_s = dolfin.sqrt(3 / 2 * dolfin.inner(s_dev_s, s_dev_s))
	problem.add_foi(expr=von_mises_sigma_s, fs=problem.sfoi_fs, name="von_mises_sigma_s", update_type="project")

	# --- 3. Cylinder Wall Probes (QOIs for line plotting) ---
	n_points = 20
	x_coords = [i * geometry_config.length / (n_points - 1) for i in range(n_points)]
	y_c, z_c = geometry_config.cyl_center[1], geometry_config.cyl_center[2]
	radius = geometry_config.cyl_radius

	line_configs = {
		"top": [y_c, z_c + radius],
		"bottom": [y_c, z_c - radius],
		"front": [y_c + radius, z_c],
		"back": [y_c - radius, z_c],
	}

	for label, (py, pz) in line_configs.items():
		for i, px in enumerate(x_coords):
			# We add one QOI per component (0, 1, 2)
			for j in range(3):
				problem.add_qoi(
					name=f"disp_cyl_{label}_{i}_{j}",  # Added {j} to the name
					expr=problem.displacement_subsol.subfunc[j],  # Single scalar component
					point=[px, py, pz],
					update_type="direct",
				)

	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, results_base_name: Path, outputs_base_name: Path, user_inputs: UserInputs
) -> bool:
	r"""Executes the temporal integration of the poromechanical system.

	This function instantiates the nonlinear Newton-Raphson solver and the
	adaptive time-integrator. It manages the iterative solution of the coupled
	system across the specified time steps, handling file I/O for both
	spatial fields (XDMF) and scalar quantities of interest (DAT).

	**Solver Configuration:**

		* **Newton-Raphson:** Uses a constant relaxation approach with a strict
		  tolerance across all sub-solutions (displacement and
		  pressure).
		* **Adaptive Time-Stepping:** The integrator monitors the number of
		  iterations required for convergence. It "accelerates" (doubles :math:`dt`)
		  if the system converges quickly and "decelerates" (halves :math:`dt`)
		  if nonlinearities prove difficult to resolve.



	**Output Management:**

		* ``results_base_name``: Primary path for spatial solution fields
		  and field-of-interest (FOI) data.
		* ``outputs_base_name``: Destination for solver statistics (``.sta``)
		  and convergence logs (``.out``).

	Args:
		problem (dolfin_mech.problems.Problem): The fully configured poromechanical
			problem with weak forms, BCs, and FOIs.
		results_base_name (Path): Prefix for XDMF and HDF5 solution data.
		outputs_base_name (Path): Prefix for solver performance metadata.
		user_inputs (UserInputs): Configuration dataclass containing solver
			tolerances and adaptive step parameters.

	Returns:
		bool: True if the entire temporal sequence reached completion
			successfully.

	Raises:
		AssertionError: If the integrator fails to converge within the
			minimum time-step limits specified in `user_inputs`.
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


def plot_3d_channel(
	dat_file: str | Path,
	length: float,
	radius: float,
	y_c: float,
	z_c: float,
	n_pts: int = 20,
	output_path: Path | None = None,
) -> None:
	"""Generates 3D profiles of the deformed microchannel using probed QOI data.

	Args:
	    dat_file: Path to the .dat file containing displacement QOIs.
	    length: Longitudinal length of the domain.
	    radius: Reference radius of the cylinder.
	    y_c: Y-coordinate of the cylinder center.
	    z_c: Z-coordinate of the cylinder center.
	    n_pts: Number of probe points along the length.
	    output_path: Optional path to save the generated figure.
	"""
	# Read the QOI file
	df = pd.read_csv(dat_file, sep=r"\s+", skiprows=1)

	fig = plt.figure(figsize=(12, 8))
	ax = fig.add_subplot(111, projection="3d")

	colors = {"top": "r", "bottom": "b", "front": "g", "back": "y"}
	refs = {
		"top": [y_c, z_c + radius],
		"bottom": [y_c, z_c - radius],
		"front": [y_c + radius, z_c],
		"back": [y_c - radius, z_c],
	}

	x_ref = np.linspace(0, length, n_pts)

	for label in ["top", "bottom", "front", "back"]:
		# Extract displacement vectors for the final time increment
		# The indices _0, _1, _2 correspond to ux, uy, uz
		ux = [df[f"disp_cyl_{label}_{i}_0"].iloc[-1] for i in range(n_pts)]
		uy = [df[f"disp_cyl_{label}_{i}_1"].iloc[-1] for i in range(n_pts)]
		uz = [df[f"disp_cyl_{label}_{i}_2"].iloc[-1] for i in range(n_pts)]

		# Apply displacement to reference coordinates
		curr_x = x_ref + ux
		curr_y = refs[label][0] + uy
		curr_z = refs[label][1] + uz

		# Plot deformed profile
		ax.plot(curr_x, curr_y, curr_z, color=colors[label], label=f"Deformed {label}", lw=3)
		# Plot reference (undeformed) dashed line for visual comparison
		ax.plot(x_ref, [refs[label][0]] * n_pts, [refs[label][1]] * n_pts, "k--", alpha=0.3)

	ax.set_xlabel("X - Length [m]")
	ax.set_ylabel("Y - Width [m]")
	ax.set_zlabel("Z - Height [m]")
	ax.set_title("3D Microchannel Deformation Profiles")
	ax.legend()

	if output_path:
		plt.savefig(output_path)
		logging.getLogger(__name__).info(f"3D Plot saved to {output_path}")

	# Use plt.show() only if in an interactive environment
	# plt.show()


# ----------------------------------- #
# Main Script			  #
# ----------------------------------- #
if __name__ == "__main__":
	io.configure_logging(rank)

	# FE Solving & Post-Proc
	sim_success = main()
