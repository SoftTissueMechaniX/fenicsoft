# ----------------------------------- #
# Author:		  Thomas Lavigne	   #
# Affiliation:	 LMS, Polytechnique   #
# Fund:			ANR ROSALY		   #
# Date:			18-12-2025		   #
# ----------------------------------- #

r"""Inflation of a Poromechanical domain with Endothelial Barrier Effects.

This module provides a reference implementation of a monolithic, finite-strain
coupled poromechanical system. It simulates the inflation of a collagen hydrogel
block containing a cylindrical microchannel, replicating the experimental setup
by Dessalles et al. (2022).

The physics couples large-deformation solid mechanics with Darcy fluid flow,
incorporating a semi-permeable interface (Robin boundary condition) to model
the hydraulic resistance of an endothelial cell (EC) monolayer.

[Dessalles et al 2022](https://doi.org/10.1088/1758-5090/ac2baa)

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

"Rigorous characterization of the system reveals the crucial role played by the
poroelastic behavior of the hydrogel in determining the magnitudes of the wall shear
stress and strain."
"The presence of the EC monolayer decreases fluid seepage into the gel which leads
to a lower gel pressure... allowing increased gel deformation and higher strains."

Strong Form
-----------
Equations are derived assuming incompressibility of both solid grains and fluid phases.

**1. Momentum Balance (Total Mixture):**

.. math::
	\nabla \cdot \boldsymbol{\sigma}_{\text{tot}} + \mathbf{f} = \mathbf{0}
	\quad \text{with} \quad \boldsymbol{\sigma}_{\text{tot}} = \boldsymbol{\sigma}_{s}^{\text{eff}} - p \mathbf{I}

**2. Mass Conservation (Global Continuity):**

.. math::
	\nabla \cdot \mathbf{v}^s - \nabla \cdot (\mathbf{k} \nabla p^f )= 0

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
   + \nabla_X p \cdot \mathbf{K} \cdot \nabla_X (\delta p) \right) d\Omega_0
   + \int_{\partial \Omega_{int}} \frac{p - P_{ext}}{R_{cell}} \delta p \, dS= 0

Stepping & Numerical Strategy
-----------------------------

* **Time Integration:** Adaptive backward Euler scheme.
* **Adaptivity:** Time steps :math:`\Delta t` are doubled if Newton convergence occurs
  within :math:`N_{accel}` iterations and halved if it exceeds :math:`N_{decel}`.
* **Phases:**

    1. **Loading:** Ramp-up of internal pressure :math:`P_0` and gradient :math:`\Delta P`.
    2. **Sustain:** Constant pressure to observe poroelastic relaxation (consolidation).
    3. **Relaxation:** Ramp-down to zero to observe elastic recovery and suction.

Boundary & Initial Conditions
-----------------------------
* **Dirichlet (Solid):**
    * Bottom: :math:`\mathbf{u} = \mathbf{0}` (clamped to coverslip).
    * Sides: :math:`u_n = 0` (symmetry/roller for housing confinement).
* **Dirichlet (Fluid):**
    * Top: :math:`p = 0` (drained atmospheric boundary).
* **Neumann/Robin (Interface):**
    * Cylinder Wall: Pressure gradient traction :math:`\mathbf{t}_0` and
      hydraulic resistance :math:`R_{cell}` flow barrier.
* **Initial Conditions:**
    * :math:`\mathbf{u}(t=0) = \mathbf{0}`, :math:`p(t=0) = 0`.

Boundary Resistance Modeling
----------------------------
The endothelial monolayer is modeled as a semi-permeable barrier.
As specified in Dessalles et al. (2022):
"The cell monolayer acts as a flow barrier... reducing fluid leakage into the porous gel".
"The presence of the EC monolayer decreases fluid seepage into the gel which leads to
a lower gel pressure... allowing increased gel deformation and higher strains".

The hydraulic resistance :math:`R_{cell}` is added in series with the gel resistance
:math:`R_{gel}` to correctly capture the pressure drop and the coupled shear-strain response.
"""

import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import dolfin
import dolfin_mech
import matplotlib

from fenicsoft import io, materials, operators
from fenicsoft.debug.mesh import check_mesh_quality, get_mesh_object_size_stats
from fenicsoft.mesh_geometries import (
	CubeMinusCylinderGeometry,
	CubeMinusCylinderMarker,
	CubeMinusCylinderMeshGenerator,
	GmshKeys,
	MeshOptions,
	RefinementZone,
)

project_root = str(Path(__file__).resolve().parents[3])
if project_root not in sys.path:
	sys.path.insert(0, project_root)


from demos.applications.hydrogel_inflation.post_process import (  # noqa: E402
	plot_3aiii_dynamics,
	plot_3d_xz_angled_evolution,
)

matplotlib.use("Agg")
# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# --------------------------------------------------------- #
# Core Orchestration					#
# --------------------------------------------------------- #


@dataclass(frozen=True)
class UserInputs:
	r"""Configuration parameters for the 3D hydrogel inflation simulation.

	This class centralizes geometric, material, and numerical settings for
	simulating a microchannel (cylinder) embedded within a hydrogel block (box).
	It is based on the experimental setup described in Dessalles et al. (2022).

	The parameters define a poromechanical system where:

	- The solid phase is a hyperelastic matrix.
	- The fluid phase follows Darcy's law.
	- A semi-permeable boundary represents the endothelial cell (EC) monolayer.

	Reference:
	    Dessalles et al. (2022). "In vitro microvessel-on-chip..."
	    DOI: 10.1088/1758-5090/ac2baa

	Attributes:
	    project_prefix (Path): Root directory for simulation outputs.
	    stem_name (str): Base filename for results and logs.
	    stem_mesh_name (str): Filename for the generated Gmsh mesh.
	    regenerate_mesh (bool): If True, forces mesh regeneration even if files exist.
	    length_box (float): Longitudinal dimension (:math:`L`) of the hydrogel block in meters.
	    width_box (float): Transverse dimension (:math:`W`) of the hydrogel block in meters.
	    height_box (float): Vertical dimension (:math:`H`) of the hydrogel block in meters.
	    vessel_center (Tuple[float, float, float]): :math:`(X, Y, Z)` origin of the microchannel.
	    vessel_radius (float): Radius (:math:`R_0`) of the microchannel in meters.
	    min_char_length (float): Minimum element size for the mesh.
	    max_char_length (float): Maximum element size for the mesh.
	    refinement_cylinder (Tuple[float, float, float]): Mesh refinement parameters
	        for the cylinder interface: (thickness, inner_size, outer_size).
	    gmsh_extra_opts (dict): Advanced Gmsh configuration (algorithms, tolerances).
	    initial_pressure (float): Initial fluid pore pressure :math:`p(t=0)` in Pascals.
	    inlet_pressure (float): Peak inlet pressure (:math:`P_0`) applied at the
	        channel boundary.
	    delta_cyl_pressure (float): Total pressure drop (:math:`\Delta P`) along
	        the channel length.
	    quadrature_degree (int): Integration order for weak form assembly.
	    sol_tol (List[float]): Convergence tolerances for [displacement, pressure].
	    function_degree (int): FE degree for displacement (Pressure is degree - 1).
	    foi_degree (int): Finite element degree for Fields of Interest (FOI).
	    displacement_family (str): Finite element family (e.g. "CG", "DG") for the displacement subsol.
	    displacement_name (str): Name given to the displacement subsol.
	    pressure_family (str): Finite element family (e.g. "CG", "DG") for the liquid pressure subsol.
	    pressure_name (str): Name given to the liquid pressure subsol.
	    steps (Sequence[Step]]): Temporal phases defining duration and
	        time-step constraints.
	    hydraulic_resistance_cell (float): Hydraulic resistance :math:`R_{cell}` of the
	        endothelial monolayer (:math:`Pa \cdot s / m`).
	    hydraulic_conductivity_scalar (float): Isotropic hydraulic conductivity :math:`k/\mu`.
	    hydraulic_conductivity_matrix (Any): Dolfin tensor representation of
	        the conductivity :math:`\mathbf{K}`.
	    iso_params (IsochoricParameters): Material parameters for isochoric law.
	    vol_params (VolumetricPenaltyParameters): Material parameters for volumetric law.
	    time_integrator_param (dict): Adaptive stepping thresholds
	        (:math:`N_{accel}, N_{decel}`) and scaling coefficients.
	    n_iter_max (int): Maximum Newton-Raphson iterations before step bisection.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "hydrogel_inflation"
	stem_mesh_name: str = "cubeminuscylinder_mesh"
	regenerate_mesh: bool = True
	length_box: float = 15e-3 / 60
	width_box: float = 2e-3 / 2
	height_box: float = 3e-3 / 2
	vessel_center: Tuple[float, float, float] = (0, width_box / 2, 4e-4)
	vessel_vector: Tuple[float, float, float] = (length_box, 0, 0)
	vessel_radius: float = 120e-6 / 2
	sleeve_radius: float = 2.3 * vessel_radius
	min_char_length: float = 2e-5
	max_char_length: float = 6e-4
	refinement_cylinder: Tuple[float, float, float] = (
		2e-5,
		1e-4,
		1e-3,
	)  # min size, dist min dist max

	gmsh_extra_opts: Any = field(
		default_factory=lambda: {
			GmshKeys.TERMINAL: 1,  # Keep this 1 to monitor the cylinder surface progress
			GmshKeys.ALGORITHM_2D: 6,  # Frontal-Delaunay: Excellent for high-quality triangles
			GmshKeys.ALGORITHM_3D: 4,  # 10 (HXT) to 1 (Delaunay) slower but more regular for boundary layers, 4 Frontal
			GmshKeys.OPTIMIZE: 1,  # High-quality tet optimization
			GmshKeys.OPTIMIZE_NETGEN: 1,  # High-quality tet optimization
			GmshKeys.GEOMETRY_TOLERANCE: 1e-6,
			GmshKeys.SIZE_CURVATURE: 24,  # 24,  # Refines based on the cylinder's curve
			GmshKeys.SIZE_BOUNDARY: 1,  # Frontal; 1 Delaunay
			"Mesh.OptimizeThreshold": 0.2,  # Force l'optimiseur à viser une qualité minimale de 0.1
		}  # type: ignore
	)
	meshgen_rel_tol: float = 1e-2

	initial_pressure: float = 0.0
	inlet_pressure: float = 250
	delta_cyl_pressure: float = -250 / 60
	quadrature_degree: int = 4

	sol_tol: Any = field(default_factory=lambda: [1e-10, 1e-10])
	function_degree: int = 2
	foi_degree: int = 0

	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	pressure_family: str = "CG"
	pressure_name: str = "liquid_pressure"

	steps: Sequence[Any] = field(
		default_factory=lambda: [
			{"duration": 0.5, "dt_ini": 0.05, "dt_min": 0.01},  # Loading Step (t=0 à 0.5s)
			{"duration": 0.5, "dt_ini": 0.1, "dt_min": 0.01},  # Sustaining phase (t=0.5 à 2.5s)
			{"duration": 0.5, "dt_ini": 0.1, "dt_min": 0.01},  # Relaxation (t=2.5 à 3.5s)
		]
	)
	hydraulic_resistance_cell: float = 1e12
	hydraulic_conductivity_scalar: float = 4e-14 / 1e-3
	hydraulic_conductivity_matrix: Any = dolfin.as_tensor(
		[
			[hydraulic_conductivity_scalar, 0, 0],
			[0, hydraulic_conductivity_scalar, 0],
			[0, 0, hydraulic_conductivity_scalar],
		]
	)

	iso_params: materials.iso.neo_hooke.Parameters = materials.iso.neo_hooke.Parameters.from_young_poisson(
		young=5e3, poisson=0.4
	)

	vol_params: materials.volumetric.VolumetricPenaltyParameters = (
		materials.volumetric.VolumetricPenaltyParameters.from_young_poisson(young=5e3, poisson=0.4)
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
		sleeve_radius=user_inputs.sleeve_radius,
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
				extra_opts=user_inputs.gmsh_extra_opts,
				refinements=refinements,
			)

			with CubeMinusCylinderMeshGenerator(
				geometry_config, mesh_options, simulation_paths.mesh_folder, rel_tol=user_inputs.meshgen_rel_tol
			) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=False)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)

	get_mesh_object_size_stats(mesh)
	check_mesh_quality(mesh, 1e-4, simulation_paths.mesh_folder)

	begin_t_fem = time.time()

	# Initialization and Assembly
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)

	mat_iso = materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=user_inputs.iso_params, name="hydrogel_isochoric"
	)

	mat_vol = materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=user_inputs.vol_params, name="hydrogel_volumetric"
	)

	neo_hooke_mat = mat_iso + mat_vol

	problem = set_boundary_dirichlet(problem, boundaries_mf)
	problem = set_boundary_neumann(problem, user_inputs)
	problem = set_weak_form(problem, user_inputs, material=neo_hooke_mat)
	problem = set_qois_fois(problem, geometry_config, user_inputs, material=neo_hooke_mat)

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
		qoi_path = Path(f"{simulation_paths.results_base_name}-qois.dat")

		plot_3aiii_dynamics(dat_file=qoi_path, output_folder=simulation_paths.images_folder)

		if comm.Get_size() > 1:
			logging.getLogger(__name__).warning(
				"MPI detected (>1 rank). Skipping 3D GIF generation to prevent resource locking."
			)

			cmd = (
				f"python3 -c 'from post_process import plot_3d_xz_angled_evolution; "
				f"from pathlib import Path; "
				f"plot_3d_xz_angled_evolution("
				f'dat_file="{qoi_path}", '
				f"length={geometry_config.length}, "
				f"radius={geometry_config.cyl_radius}, "
				f"y_c={geometry_config.cyl_center[1]}, "
				f"z_c={geometry_config.cyl_center[2]}, "
				f'output_folder=Path("{simulation_paths.images_folder}")'
				f")'"
			)

			print("\n" + "!" * 60)
			print("TO GENERATE GIFS IN SERIAL, RUN:")
			print(cmd)
			print("!" * 60 + "\n")

		else:
			logging.getLogger(__name__).info("Serial mode detected. Generating 3D GIFs...")
			plot_3d_xz_angled_evolution(
				dat_file=qoi_path,
				length=geometry_config.length,
				radius=geometry_config.cyl_radius,
				y_c=geometry_config.cyl_center[1],
				z_c=geometry_config.cyl_center[2],
				n_pts=20,
				frame_step=1,
				magnify_factor="auto",
				output_folder=simulation_paths.images_folder,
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
	problem.delta_cyl_pressure = user_inputs.delta_cyl_pressure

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


def set_boundary_neumann(
	problem: dolfin_mech.problems.Problem, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Applies a time-varying longitudinal pressure gradient to the microchannel.

	This function implements a Neumann boundary condition on the inner wall of the
	cylindrical vessel. It simulates the hydraulic perfusion profile by defining
	a spatially varying pressure that evolves through three simulation phases:
	loading, sustaining, and relaxation.

	**Mathematical Formulation:**

	The pressure :math:`P(\mathbf{X}, t)` at a point :math:`\mathbf{X}` on the
	boundary is defined as:

	.. math::
	   P(\mathbf{X}, t) = P_0(t) + \nabla P(t) \cdot (\mathbf{X} - \mathbf{X}_0)

	where:

	* :math:`P_0(t)` is the base pressure at reference point :math:`\mathbf{X}_0`.
	* :math:`\nabla P(t)` is the pressure gradient vector (aligned with the vessel axis).
	* :math:`\mathbf{X}_0` is the inlet coordinate `vessel_center`.



	**Temporal Strategy:**

	* **Step 0 (Loading):** Linear ramp of :math:`P_0` and :math:`\nabla P` from
	  zero to peak values.
	* **Step 1 (Sustain):** Constant application of peak perfusion loads to
	  reach poromechanical quasi-equilibrium.
	* **Step 2 (Relaxation):** Linear ramp-down back to the reference
	  unpressurized state.



	Args:
	    problem (dolfin_mech.problems.Problem): The poromechanical problem
	        container with registered kinematics and sub-solutions.
	    user_inputs (UserInputs): Configuration object containing
	        `inlet_pressure`, `delta_cyl_pressure`, and vessel geometry.

	Returns:
	    dolfin_mech.problems.Problem: The problem object with step-specific
	    Neumann operators registered.
	"""
	operator_neumann_load = dolfin_mech.operators.loading.SurfacePressureGradient(
		X=dolfin.SpatialCoordinate(problem.mesh),
		U=problem.displacement_subsol.subfunc,
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)),
		X0_val=[user_inputs.vessel_center[0], user_inputs.vessel_center[1], user_inputs.vessel_center[2]],
		N0_val=[1.0, 0.0, 0.0],
		P0_ini=0.0,
		P0_fin=problem.inlet_pressure,
		DP_ini=0.0,
		DP_fin=problem.delta_cyl_pressure / user_inputs.length_box,
	)
	operator_neumann_sustain = dolfin_mech.operators.loading.SurfacePressureGradient(
		X=dolfin.SpatialCoordinate(problem.mesh),
		U=problem.displacement_subsol.subfunc,
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)),
		X0_val=[user_inputs.vessel_center[0], user_inputs.vessel_center[1], user_inputs.vessel_center[2]],
		N0_val=[1.0, 0.0, 0.0],
		P0_val=problem.inlet_pressure,
		DP_val=problem.delta_cyl_pressure / user_inputs.length_box,
	)
	operator_neumann_relax = dolfin_mech.operators.loading.SurfacePressureGradient(
		X=dolfin.SpatialCoordinate(problem.mesh),
		U=problem.displacement_subsol.subfunc,
		U_test=problem.displacement_subsol.dsubtest,
		kinematics=problem.kinematics,
		N=problem.mesh_normals,
		measure=problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)),
		X0_val=[user_inputs.vessel_center[0], user_inputs.vessel_center[1], user_inputs.vessel_center[2]],
		N0_val=[1.0, 0.0, 0.0],
		P0_ini=problem.inlet_pressure,
		P0_fin=0.0,
		DP_ini=problem.delta_cyl_pressure / user_inputs.length_box,
		DP_fin=0.0,
	)
	problem.add_operator(operator=operator_neumann_load, k_step=0)
	problem.add_operator(operator=operator_neumann_sustain, k_step=1)
	problem.add_operator(operator=operator_neumann_relax, k_step=2)
	return problem


def set_weak_form(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	material: materials.ConstitutiveLaw[materials.MaterialParameters],
) -> dolfin_mech.problems.Problem:
	r"""Defines the governing variational statements for coupled poromechanics.

	This function assembles the monolithic weak form by registering operators
	for solid phase equilibrium and fluid mass conservation. It implements a
	finite strain formulation where the Jacobian :math:`J` links volumetric
	deformation to fluid content changes.

	**1. Momentum Balance (Solid Phase):**
	The internal virtual work for the solid matrix, considering the effective
	stress :math:`\mathbf{P}_{\text{eff}}` and the pore pressure coupling:

	.. math::
	   \mathcal{R}_u = \int_{\Omega_0} \left( \mathbf{P}_{\text{eff}}
	   - J p \mathbf{F}^{-T} \right) : \nabla_X (\delta \mathbf{u}) \, d\Omega_0

	**2. Mass Conservation (Fluid Phase):**
	The continuity equation accounts for the rate of change of the volume
	ratio :math:`\dot{J}`, Darcy flux, and the endothelial barrier:

	.. math::
	   \mathcal{R}_p = \int_{\Omega_0} \left( \dot{J} \delta p
	   + \nabla_X p \cdot \mathbf{K} \cdot \nabla_X (\delta p) \right) d\Omega_0
	   + \int_{\partial \Omega_{int}} \frac{p - P_{lum}}{R_{cell}} \delta p \, d\partial \Omega_0 = 0



	**Stepping & Coupling Strategy:**

	* **Monolithic Coupling:** Both :math:`\mathbf{u}` and :math:`p` are solved
	  simultaneously in a single residual vector to ensure stability,
	  especially in low-permeability regimes.

	* **Finite Strain:** The formulation is fully non-linear, formulated in the
	  reference configuration :math:`\Omega_0` using a Second Piola-Kirchhoff
	  (PK2) approach.

	* **Barrier Resistance:** The `InterfaceResistance` operator (Robin-type BC)
	  is applied at the cylinder wall to simulate the hydraulic resistance
	  offered by the endothelial cell (EC) monolayer.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem container to
	        populate with weak form operators.
	    user_inputs (UserInputs): Configuration dataclass containing material
	        properties, hydraulic conductivity, and cell resistance.
	    material (materials.ConstitutiveLaw[materials.MaterialParameters]): constructor of the solid constitutive law.

	Returns:
	    dolfin_mech.problems.Problem: The problem object with governing
	    equations assigned to all simulation steps.
	"""
	problem.hydraulic_conductivity_scalar = user_inputs.hydraulic_conductivity_scalar
	problem.mat_params = material.parameters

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

	operator_solid_stress = operators.hyper_elasticity.pk2.HyperElasticity(
		disp=problem.displacement_subsol.subfunc,
		disp_test=problem.displacement_subsol.dsubtest,
		material=material,
		measure=problem.dV,
	)

	operator_liquid_stress = operators.fluid_stress.biphasic.pk2.FluidStress(
		kinematics=problem.kinematics,
		function=problem.pl_subsol.subfunc,
		displacement=problem.displacement_subsol.subfunc,
		test=problem.displacement_subsol.dsubtest,
		measure=problem.dV,
	)

	operator_cell_barrier = operators.InterfaceResistance(
		p_pore=problem.pl_subsol.subfunc,
		p_test=problem.pl_subsol.dsubtest,
		p_lumen=problem.inlet_pressure,
		resistance=user_inputs.hydraulic_resistance_cell,
		measure=problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)),
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=operator_darcy_gradient, k_step=index_step)
		problem.add_operator(operator=operator_change_rate, k_step=index_step)
		problem.add_operator(operator=operator_solid_stress, k_step=index_step)
		problem.add_operator(operator=operator_liquid_stress, k_step=index_step)
		problem.add_operator(operator=operator_cell_barrier, k_step=index_step)

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem,
	geometry_config: CubeMinusCylinderGeometry,
	user_inputs: UserInputs,
	material: materials.ConstitutiveLaw[materials.MaterialParameters],
) -> dolfin_mech.problems.Problem:
	r"""Defines Fields of Interest (FOIs) and Quantities of Interest (QOIs).

	This function configures the diagnostic outputs for the simulation, handling
	the projection of mechanical tensors (stress/strain) onto DG spaces and
	the definition of localized probes along the microchannel wall.

	**Fields of Interest (Spatial):**

	* **Kinematics:** Projects the Green-Lagrange strain tensor :math:`\mathbf{E}_{gl}`
	  and computes its Von Mises equivalent for scalar visualization.

	* **Solid Stress:** Computes the Cauchy stress of the solid phase :math:`\boldsymbol{\sigma}_s`
	  using a Neo-Hookean material law:

	.. math::
		\boldsymbol{\sigma}_s = \frac{1}{J} \mathbf{F} \cdot \mathbf{S}_{eff} \cdot \mathbf{F}^T

	* **Total Stress:** Accounts for the Terzaghi effective stress principle by
	  coupling solid stress with fluid pore pressure :math:`p`:

	.. math::
		\boldsymbol{\sigma}_{tot} = \boldsymbol{\sigma}_s - p \mathbf{I}

	* **Darcy Velocity:** Computes the Eulerian fluid flux relative to the solid
	  scaffold, accounting for finite strain deformation of the permeability tensor:

	.. math::
		\mathbf{w} = -\frac{1}{J} \mathbf{F} \mathbf{K}_0 \mathbf{F}^T \nabla_{\mathbf{X}} p

	**Quantities of Interest (Scalar/Probes):**

	* **Mean Radial Strain:** Computes the average radial expansion :math:`\epsilon_\theta` of the microchannel wall:

	.. math::
		\epsilon_\theta = \frac{1}{A R_0} \int_{\partial \Omega_{int}} (\mathbf{u} \cdot \mathbf{n}_{in}) \, dS

	* **Boundary Probes:** Strategically places :math:`N` points at cardinal
	  positions (top, bottom, front, back) along the vessel length to track
	  3D displacement profiles.

	Args:
		problem (dolfin_mech.problems.Problem): The problem container to
			populate with FOIs and QOIs.
		geometry_config (CubeMinusCylinderGeometry): Geometric metadata
			for vessel positioning and radius.
		user_inputs (UserInputs): Configuration for FE degrees and
			longitudinal probe density.
		material (materials.ConstitutiveLaw[materials.MaterialParameters]): constructor of the solid constitutive law.

	Returns:
		dolfin_mech.problems.Problem: The problem object with all diagnostic
		metrics registered for export.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	# --- Green-Lagrange Strain ---
	# problem.kinematics.E is the Green-Lagrange strain tensor
	e_gl = problem.kinematics.E
	problem.add_foi(expr=e_gl, fs=problem.mfoi_fs, name="e_gl", update_type="project")

	# Von Mises Strain (Scalar invariant of the strain tensor)
	identity = dolfin.Identity(problem.mesh.geometry().dim())
	e_dev = e_gl - (1 / 3) * dolfin.tr(e_gl) * identity
	von_mises_strain = dolfin.sqrt(3 / 2 * dolfin.inner(e_dev, e_dev))
	problem.add_foi(expr=von_mises_strain, fs=problem.sfoi_fs, name="von_mises_strain", update_type="project")

	# --- Material & Cauchy Stress (Solid and Total) ---
	# Solid Cauchy Stress: sigma_s = (1/J) * F * S_eff * F.T
	sigma_s = material.cauchy
	problem.add_foi(expr=sigma_s, fs=problem.mfoi_fs, name="sigma_solid", update_type="project")

	# Total Cauchy Stress: sigma_tot = sigma_s - p*I
	sigma_tot = sigma_s - problem.pl_subsol.subfunc * identity
	problem.add_foi(expr=sigma_tot, fs=problem.mfoi_fs, name="sigma_total", update_type="project")

	# Von Mises Stress (Solid phase)
	s_dev_s = sigma_s - (1 / 3) * dolfin.tr(sigma_s) * identity
	von_mises_sigma_s = dolfin.sqrt(3 / 2 * dolfin.inner(s_dev_s, s_dev_s))
	problem.add_foi(expr=von_mises_sigma_s, fs=problem.sfoi_fs, name="von_mises_sigma_s", update_type="project")

	# Darcy velocity: w= phi_l(vl-vs) = - 1/J F K_l F.T grad(p)
	k_l_cur_expr = (1.0 / problem.kinematics.J) * dolfin.dot(
		problem.kinematics.F,
		dolfin.dot(user_inputs.hydraulic_conductivity_matrix, problem.kinematics.F.T),
	)
	darcy_vel_expr = -k_l_cur_expr * dolfin.grad(problem.pl_subsol.subfunc)
	problem.add_foi(expr=darcy_vel_expr, fs=problem.vfoi_fs, name="darcy_velocity", update_type="project")

	# --- Surface and Radius Setup ---
	# Calculate the wall surface area once (MPI-safe)
	surf_local = dolfin.assemble(dolfin.Constant(1.0) * problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)))
	surf_global = dolfin.MPI.sum(dolfin.MPI.comm_world, surf_local)

	# Reference Radius R0 from geometry
	r0 = user_inputs.vessel_radius

	# --- Mean Radial Strain (epsilon) ---
	# Definition: epsilon = Delta_D / D_0 = (integral of u_radial over dS) / (Area * R0)
	# u is accessed via problem.displacement_subsol.subfunc
	u = problem.displacement_subsol.subfunc
	n = problem.mesh_normals
	# inward normals
	u_radial = -dolfin.dot(u, n)

	problem.add_qoi(
		name="mean_radial_strain",
		expr=(1.0 / surf_global) * (u_radial / r0) * problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)),
	)

	# --- Cylinder Wall Probes (QOIs for line plotting) ---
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
			for j in range(3):
				problem.add_qoi(
					name=f"disp_cyl_{label}_{i}_{j}",
					expr=problem.displacement_subsol.subfunc[j],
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


# ----------------------------------- #
# Main Script			  #
# ----------------------------------- #
if __name__ == "__main__":
	io.configure_logging(rank)

	# FE Solving & Post-Proc
	sim_success = main()
