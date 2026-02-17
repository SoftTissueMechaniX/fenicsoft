# ----------------------------------- #
# Author:          Thomas Lavigne       #
# Affiliation:     LMS, Polytechnique   #
# Fund:            ANR ROSALY           #
# Date:            18-12-2025           #
# ----------------------------------- #

r"""Baseline implementation of Poromechanics.

This module provides a reference implementation of a coupled poromechanical system.
It is designed to model the interaction between fluid pressure and
solid deformation in a porous medium, specifically simulating a hydrogel inflation from an internal channel
in a 3D domain :math:`\Omega_0` of boundary :math:`\partial \Omega_0`.

.. image:: /_static/resources/bcs_hydrogel.png
   :align: center
   :alt: Geometry and Boundary Conditions
   :width: 600px

Problem Description
-------------------
The simulation considers a Cube domain of length :math:`Lx,\,L_y,\,L_z`. A gradient pressure
:math:`\mathcal{P}_{ext} = P_0 + \Delta P (\mathbf{x} - \mathbf{X}_0) \cdot \mathbf{N}_0` is applied at the
vessel boundary, while the fluid is
allowed to drain (:math:`p^f = 0`) on the top surface. The bottom is glued and lateral faces have prevented
normal displacements.

	- :math:`P_0` is the reference pressure at point :math:`\mathbf{X}_0`.
	- :math:`\Delta P` is the pressure gradient magnitude.
	- :math:`\mathbf{N}_0` is the direction of the gradient.
	- :math:`\mathbf{x}` is the current position (:math:`\mathbf{X} + \mathbf{u}`).

Strong Form
-----------
The governing equations are derived under the assumption of **incompressibility of both the solid grains and the fluid
phase** (:math:`\rho^{s_0} = {\rho}^s` and :math:`\rho^f = {\rho}^{f_0}`).

**1. Momentum Balance (Total Mixture):**

Summing the momentum conservation of both phases and neglecting inertial terms (quasi-static):


.. math::

   \nabla \cdot \boldsymbol{\sigma}_{\text{tot}} + \mathbf{f} = \mathbf{0}
   \quad \text{with} \quad \boldsymbol{\sigma}_{\text{tot}} = \boldsymbol{\sigma}_{s}^{\text{eff}} - p \mathbf{I}

**2. Mass Conservation (Global Continuity):**

The global continuity equation is obtained by summing the mass conservation equations for the solid and fluid phases
(:math:`\frac{D\bullet}{D t}` being the material derivative):

* **Solid phase:** :math:`-\frac{D\phi^f}{Dt} + (1-\phi^f) \nabla \cdot \mathbf{v}^s = 0`
* **Fluid phase:** :math:`\frac{D\phi^f}{Dt} + \phi^f \nabla \cdot \mathbf{v}^s + \nabla \cdot \mathbf{q} = 0`
* **Darcy flux:** :math:`\mathbf{q} = \phi^f(\mathbf{v}^f - \mathbf{v}^s) = -\mathbf{k} \nabla p^f`

Summing these eliminates the porosity rate :math:`\dot{\phi}^f`, yielding the
final continuity equation used in the solver:

.. math::
   \nabla \cdot \mathbf{v}^s - \nabla \cdot (\mathbf{k} \nabla p^f ) = 0


Weak Form
------------------------
The problem is formulated in the reference configuration using a monolithic approach
where the displacement and pressure fields are solved simultaneously.

**Unknowns:**

* Solid displacement: :math:`\mathbf{u} \in [H^1(\Omega)]^{dim}`
* Fluid pressure: :math:`p \in L^2(\Omega)`

**Mass Balance (Continuity Equation):**
The rate of change in fluid content is balanced by the flux (Darcy's Law):

.. math::
   \mathcal{R}_p = \int_{\Omega_0} \left( \dot{J} \delta p
   + \nabla_X p \cdot \mathbf{K} \cdot \nabla_X (\delta p) \right) d\Omega_0 = 0

**Momentum Balance (Equilibrium Equation):**
The total stress is decomposed into effective solid stress and fluid pressure
(Biot's theory):

.. math::
   \mathcal{R}_u = \int_{\Omega_0} \left( \mathbf{P}_{\text{eff}}
   - J p \mathbf{F}^{-T} \right) : \nabla_X (\delta \mathbf{u}) \, d\Omega_0
   - \int_{\partial \Omega_{0, N}} \mathbf{t}_0 \cdot \delta \mathbf{u} \, d\partial \Omega_0 = 0

Boundary Conditions
-------------------
* **At** :math:`x = 0` **(Inlet):** External traction :math:`\mathcal{P}_{ext}` applied; drained cond :math:`p^f = 0`.
* **At** :math:`x = L` **(Outlet):** Fixed solid displacement :math:`\mathbf{u} = \mathbf{0}`; no normal fluid flow.
* **Top/Bottom Walls:** No normal solid displacement :math:`u_y = 0`; no normal fluid flow.

Initial Conditions
------------------
To simulate the instantaneous loading of a saturated medium, the fluid pressure
field is initialized to be in equilibrium with the applied external load:

* **Fluid Pressure:** :math:`p(x, y, t=0) = \mathcal{P}_{ext}` throughout the domain :math:`\Omega_0`.
* **Displacement:** :math:`\mathbf{u}(x, y, t=0) = \mathbf{0}`.

This setup ensures that at the first increment, the fluid carries the entire
applied load, which then dissipates over time as drainage occurs at :math:`x = 0`.

Analytical Solution
-------------------
The evaluation follows the standard 1D consolidation solution:

.. math::
   p_{terzaghi}(z, t) = \frac{4 p_0}{\pi}\sum_{k=1}^{\infty} \frac{(-1)^{k-1}}{2k-1}
   \cos\left(\frac{(2k-1)\pi}{2} \frac{L-x}{L}\right)
   \exp\left(-\left[\frac{(2k-1)\pi}{2}\right]^2 T_v\right)

where the time factor :math:`T_v` is:

.. math::
   T_v = \frac{c_v (t - t_{start})}{L^2}

The error norm (:math:`L^2`) is computed in the whole domain using FEniCS:

.. math::
   Error_{L2} = \int_{\Omega_0} ||p_{model} - p_{terzaghi}|| \, \mathrm{d}\Omega_0
"""

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import dolfin
import dolfin_mech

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
#                     Core Orchestration                    #
# --------------------------------------------------------- #


@dataclass(frozen=True)
class UserInputs:
	"""Configuration parameters for the 1D consolidation simulation.

	This class centralizes all geometric, material, and numerical settings.
	It uses a frozen dataclass to ensure parameters remain constant throughout
	the simulation execution.

	"The hydrogel block formed inside the housing
	chamber was 15×2×3 mm (L×W×H); therefore,
	the length-to-diameter ratio of the 120μmdiameter
	microchannel inside the chamber was 100.
	The microchannel was positioned far from all walls
	of the chamber: ∼400μm from the bottom coverslip,
	1 mm from the side walls, and more than
	2 mm from the open top of the hydrogel (figure 1(a)
	and S1)."

	Attributes:
	    project_prefix (Path): Root directory for simulation outputs.
	    stem_name (str): Base filename for results and logs.
	    stem_mesh_name (str): Filename for the generated Gmsh mesh.
	    regenerate_mesh (bool): If True, ignores existing mesh files and forces
	        regeneration.
	    length (float): Longitudinal dimension of the domain (m).
	    width (float): Transverse dimension of the domain (m).
	    min_char_length (float): Minimum element size for the mesh.
	    max_char_length (float): Maximum element size for the mesh.
	    load_magnitude (float): Magnitude of the external pressure load (Pa).
	    quadrature_degree (int): Integration degree for the weak form assembly.
	    sol_tol (list[float]): Absolute solver tolerances for [displacement, pressure].
	    function_degree (int): FE degree for displacement (Pressure is degree - 1).
	    foi_degree (int): Field of interest FE degree
	    steps (Sequence[dict[str, float]]): Temporal phases defining duration and
	        time-step constraints.
	    hydraulic_conductivity_scalar (float): Effective hydraulic conductivity.
	    hydraulic_conductivity_matrix (Any): Dolfin tensor representation of permeability.
	    mat_params (dict[str, Any]): Constitutive model type and elastic parameters.
	    time_integrator_param (dict[str, int]): Adaptive time-stepping control parameters.
	    n_iter_max (int): Maximum allowed Newton-Raphson iterations per step.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "hydrogel_inflation"
	stem_mesh_name: str = "cubeminuscylinder_mesh"
	regenerate_mesh: bool = True
	length_box: float = 15e-3
	width_box: float = 2e-3
	height_box: float = 3e-3
	vessel_center: Tuple = (0, 1e-3, 4e-4)
	vessel_vector: Tuple = (15e-3, 0, 0)
	vessel_radius: float = 120e-6 / 2
	min_char_length: float = 1e-4 / 10
	max_char_length: float = 5e-4
	refinement_cylinder: Tuple = (3e-5, 1.5e-4, 6e-4)

	load_magnitude: float = 100.0
	quadrature_degree: int = 4

	sol_tol: Any = field(default_factory=lambda: [1e-10, 1e-10])
	function_degree: int = 2
	foi_degree: int = 0

	steps: Sequence[Any] = field(
		default_factory=lambda: [
			{"duration": 15, "dt_ini": 15 / 150, "dt_min": 15 / 150},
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
			"model": "Kirchhoff",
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
		exit()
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

	# Post-process results
	# if success:
	# post_processing(problem, simulation_paths.results_base_name, simulation_paths.images_folder, geometry_config)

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

	    1. **Initial Impulse:** A near-instantaneous step to establish the
	       initial undrained pressurized state.
	    2. **Consolidation:** A long-term phase to observe the dissipation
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

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	for element in user_inputs.steps:
		problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	r"""Applies Dirichlet boundary conditions for displacement and pressure.

	This function implements the essential constraints for 1D consolidation.
	It handles the critical transition at the inlet (:math:`x=0`) from an
	initially pressurized undrained state to a drained condition. Consistency
	between IC and BC is ensured by applying BCs to the solution.

	**Pressure Boundary Conditions:**

	    * **Inlet (LEFT):** In steps (consolidation), it is fixed at :math:`0.0` (drained).
	    * **Others:** Implicitly zero-flux (Neumann) unless specified.

	**Displacement Boundary Conditions:**

	    * **Confined Walls (BACK/FRONT):** :math:`u_y = 0` (roller BCs) to ensure
	      strictly 1D strain in the x-direction.
	    * **Rigid Base (RIGHT):** :math:`u_x = 0` to simulate an impermeable
	      fixed support.



	Args:
	    problem (dolfin_mech.problems.Problem): The poromechanical problem container.
	    boundaries_mf (dolfin.MeshFunction): Facet markers identifying the
	        LEFT, RIGHT, FRONT, and BACK boundaries of the rectangle.

	Returns:
	    dolfin_mech.problems.Problem: The problem object with step-specific Dirichlet
	        constraints registered.
	"""
	# Displacement BCs
	for index_step in range(len(problem.steps)):
		problem.add_constraint(
			V=problem.pl_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.LEFT,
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
			V=problem.displacement_subsol.fs.sub(1),
			sub_domains=boundaries_mf,
			sub_domain_id=CubeMinusCylinderMarker.FRONT,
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

	# ensure consistency between BCs and initial conditions (global + initial step)
	for constraint in problem.constraints:
		constraint.bc.apply(problem.sol_func.vector())
	if len(problem.steps) > 0:
		for constraint in problem.steps[0].constraints:
			constraint.bc.apply(problem.sol_func.vector())

	return problem


def set_boundary_neumann(problem: dolfin_mech.problems.Problem) -> dolfin_mech.problems.Problem:
	r"""Apply external mechanical traction (Neumann condition) to the inlet boundary.

	This function implements the external pressure loading :math:`\mathcal{P}_{ext}`
	on the left boundary (:math:`x=0`). This load represents the total stress
	applied to the poromechanical system, which is initially balanced by
	pore pressure and gradually transferred to the solid skeleton.

	.. image:: /_static/resources/geometry_bcs.png
	   :align: center
	   :width: 400px

	**Operator Details:**

	    * **Type:** ``SurfacePressureLoadingOperator`` acting on the solid phase.
	    * **Target:** The LEFT facet marker (defined in ``RectangleMarker``).
	    * **Magnitude:** Set to ``problem.left_pressure``, maintaining a
	      constant total stress across both the impulse and consolidation steps.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem container holding the
	        kinematics and displacement test functions.

	Returns:
	    dolfin_mech.problems.Problem: The problem with the Neumann surface loading
	        operators registered for all simulation steps.

	"""
	operator_neumann = dolfin_mech.operators.loading.SurfacePressure(
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(CubeMinusCylinderMarker.LEFT)),
		P_val=problem.left_pressure,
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
	r"""Defines Fields of Interest (FOIs) and Quantities of Interest (QOIs).

	This function establishes the diagnostic variables required to evaluate the
	simulation's physical validity. It defines spatial tensor fields (FOIs)
	and scalar "probes" (QOIs) at critical geometric locations.

	**Hydraulic Conductivity Mapping:**

	    The permeability tensor is mapped from the reference configuration to
	    the current configuration using the Piola transformation:

		.. math::
		   \mathbf{k}_{curr} = \frac{1}{J} \mathbf{F} \cdot \mathbf{K}_{ref} \cdot \mathbf{F}^T

	    This accounts for geometric changes in pore structure during deformation.



	**Quantities of Interest (Monitoring Probes):**

	    * **Pressure Right:** Pore pressure monitored at the impermeable wall (:math:`x=L`).
	    * **Displacement:** Horizontal settlement monitored at the loading inlet (:math:`x=0`).
	    * **Permeability Flux:** Average :math:`x`-component of the current conductivity
	      integrated across the right boundary.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem container to update.
	    geometry_config (CubeMinusCylinderGeometry): Geometric parameters used to
	        locate probe points (e.g., :math:`L`, :math:`W`).
	    user_inputs (UserInputs): Configuration dataclass containing the
	        reference hydraulic conductivity and foi_degree.

	Returns:
	    dolfin_mech.problems.Problem: The problem object with registered FOIs for
	        XDMF export and QOIs for time-series logging.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	k_l_cur_expr = (1.0 / problem.kinematics.J) * dolfin.dot(
		problem.kinematics.F,
		dolfin.dot(user_inputs.hydraulic_conductivity_matrix, problem.kinematics.F.T),
	)
	e1 = dolfin.Constant((1.0, 0.0, 0.0))

	problem.add_foi(expr=k_l_cur_expr, fs=problem.mfoi_fs, name="K_l_curr", update_type="project")

	k_l_curr_xx_foi = problem.add_foi(
		expr=dolfin.inner(e1, dolfin.dot(k_l_cur_expr, e1)),
		fs=problem.sfoi_fs,
		name="K_l_curr_xx",
		update_type="project",
	)
	problem.add_foi(
		expr=user_inputs.hydraulic_conductivity_matrix,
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

	surf_local = dolfin.assemble(dolfin.Constant(1.0) * problem.dS(int(CubeMinusCylinderMarker.RIGHT)))
	computed = 1.0
	surf_global = dolfin.MPI.sum(dolfin.MPI.comm_world, surf_local) / dolfin.MPI.sum(dolfin.MPI.comm_world, computed)

	problem.add_qoi(
		name="klxxds",
		expr=1
		/ surf_global
		* dolfin.inner(e1, dolfin.dot(k_l_cur_expr, e1))
		* problem.dS(int(CubeMinusCylinderMarker.RIGHT)),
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


# def post_processing(
# 	problem: dolfin_mech.problems.Problem,
# 	results_base_name: Path,
# 	images_folder: Path,
# 	geometry_config: CubeMinusCylinderGeometry,
# ) -> None:
# 	r"""Perform automated data analysis, V&V comparison, and visualization.

# 	This function processes the raw simulation output by:

# 	1. Calculating the **Longitudinal Modulus** (:math:`M`) and **Consolidation
# 	   Coefficient** (:math:`c_v`) from material parameters.
# 	2. Extracting Quantities of Interest (QOIs) from generated data files.
# 	3. Generating comparison plots between numerical results and the
# 	   **Terzaghi analytical solution**.
# 	4. Computing temporal :math:`Error{L_2}` error norms to quantify solver accuracy.

# 	**Consolidation Theory:**

# 	    The rate of pressure dissipation is governed by:

# 		.. math::
# 		   c_v = k \cdot M = k \cdot \frac{E(1-\nu)}{(1+\nu)(1-2\nu)}

# 	    where :math:`k` is the hydraulic conductivity.

# 	.. note::
# 	    **MPI Handling:** Plotting and file reading are restricted to Rank 0 to
# 	    prevent filesystem conflicts. The time-step list is broadcast to all
# 	    ranks to facilitate parallel error computation where applicable.

# 	Args:
# 	    problem (dolfin_mech.problems.Problem): The solved problem containing
# 	        material parameters.
# 	    results_base_name (Path): Prefix for the ``.dat`` and ``.xdmf`` files.
# 	    images_folder (Path): Destination directory for PNG plots.
# 	    geometry_config (CubeMinusCylinderGeometry): Geometric metadata for
# 	        analytical scaling.
# 	    mesh (dolfin.Mesh): The computational mesh used for error projections.

# 	"""
# 	longitudinal_modulus = materials.get_longitudinal_modulus_young_poisson(
# 		problem.mat_params["parameters"]["E"], problem.mat_params["parameters"]["nu"]
# 	)
# 	if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
# 		dolfin.info(f"Longitudinal modulus value M = {longitudinal_modulus:.4f}")

# 	cv = problem.hydraulic_conductivity_scalar * longitudinal_modulus
# 	begin_t_post_proc = time.time()
# 	t_list = None
# 	dat_file = str(results_base_name) + "-qois.dat"

# 	comm.Barrier()
# 	if rank == 0:
# 		if Path(dat_file).exists():
# 			df_dat = pandas.read_csv(
# 				dat_file,
# 				sep=r"\s+",
# 				skiprows=1,
# 				names=["t", "pressure_right", "Displacement", "klxxds", "k_l_curr_bottom_xx"],
# 			)
# 			t_list = df_dat["t"].values
# 			pl_list = df_dat["pressure_right"].values
# 			u_list = df_dat["Displacement"].values
# 			k_l_curr_bottom_xx = df_dat["k_l_curr_bottom_xx"].values
# 			klxxds = df_dat["klxxds"].values

# 			post_process.plot_p_vs_p_analytics(
# 				pl_list,
# 				t_list,
# 				str(images_folder) + "/" + "pressure_vs_time.png",
# 				geometry_config.length,
# 				[geometry_config.length, geometry_config.width / 2],
# 				problem.left_pressure,
# 				cv,
# 				0.0,
# 				200,
# 			)

# 			post_process.plot_data(
# 				u_list,
# 				t_list,
# 				("Axial displacement (m)", "time (s)"),
# 				str(images_folder) + "/" + "displacement_vs_time.png",
# 			)

# 			post_process.plot_data(
# 				k_l_curr_bottom_xx[1:],
# 				t_list[1:],
# 				("k_l_curr_bottom_xx", "time (s)"),
# 				str(images_folder) + "/" + "k_l_curr_bottom_xx.png",
# 			)

# 			post_process.plot_data(
# 				klxxds[1:],
# 				t_list[1:],
# 				("klxxds", "time (s)"),
# 				str(images_folder) + "/" + "klxxds.png",
# 			)
# 		else:
# 			logging.getLogger(__name__).error(f"QoI file not found: {dat_file}")

# 	comm.Barrier()
# 	t_list = comm.bcast(t_list, root=0)

# 	# Error computation (only single rank for now)
# 	nb_ranks = dolfin.MPI.sum(dolfin.MPI.comm_world, 1.0)

# 	if nb_ranks <= 1 and t_list is not None:
# 		function_space = problem.pl_subsol.fs.collapse()

# 		# Capture the result in a single variable to avoid unpacking errors
# 		error_result = post_process.compute_l2_error(
# 			function_space,
# 			t_list,
# 			geometry_config.length,
# 			problem.left_pressure,
# 			cv,
# 			0.000001,
# 			200,
# 			str(results_base_name),
# 			"liquid_pressure",
# 		)
# 		l2_errors, times_plotted = error_result
# 		if l2_errors:
# 			post_process.plot_data(
# 				l2_errors,
# 				times_plotted,
# 				("L2 Error Norm (Pa) ; P_0 = 100 Pa", "Time (t)"),
# 				str(images_folder / "L2_error_vs_time.png"),
# 			)
# 			print(f"Success. Plot saved to {images_folder / str('L2_error_vs_time.png')}")

# 			msg = (
# 				f"L2 error in pressure: min: {numpy.min(l2_errors):.4e}, mean: {numpy.mean(l2_errors):.4e},"
# 				f"max: {numpy.max(l2_errors):.4e}, std: {numpy.std(l2_errors):.4e}"
# 			)
# 			print(msg)
# 		else:
# 			print("Warning: L2 error computation returned None. Check if result files exist.")

# 	end_t = time.time()
# 	elapsed = end_t - begin_t_post_proc
# 	t_hours, rem = divmod(elapsed, 3600)
# 	tmin, tsec = divmod(rem, 60)
# 	if rank == 0:
# 		logging.getLogger(__name__).info(f"Post processing operated in {int(t_hours)}h {int(tmin)}m {tsec:.2f}s.")


# ----------------------------------- #
#            Main Script              #
# ----------------------------------- #
if __name__ == "__main__":
	io.configure_logging(rank)

	# FE Solving & Post-Proc
	sim_success = main()
