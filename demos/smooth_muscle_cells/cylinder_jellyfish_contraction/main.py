# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""-------------------------------------------------

Implementation of a triphasic mechanobiological framework to simulate the
dynamic contraction and haptotaxis of human fibroblast-seeded collagen hydrogels.


:Reference:
    Manzano et al. (2015). "21-day dynamic contraction of human
    fibroblast-seeded collagen hydrogels."


:Core Objective:
    Extend a passive biphasic (solid-fluid) model into an active triphasic
    framework incorporating Smooth Muscle Cells (SMCs).


1. Mathematical Framework & Kinematics
--------------------------------------
The domain :math:`\Omega` is a fully saturated mixture of three incompressible phases:

* **Solid scaffold (s):** Passive collagen matrix.
* **Interstitial fluid (f):** Nutrient-carrying water phase.
* **Cells (c):** Active biological species (Smooth Muscle Cells/SMCs).

**Global Saturation Constraint:**
    :math:`\phi_s + \phi_f + \phi_c = 1`, where :math:`\phi_c = c V_{ci}`

**Species Conservation (Lagrangian):**
    * Solid: :math:`\Phi_s = \Phi_{s,0}`
    * Cells: :math:`\dot{\Phi}_c + \nabla_X \cdot (\mathbf{Q}_{diff} + \mathbf{Q}_{hapt}) = r \Phi_c`
    * Fluid: :math:`\phi_f = 1 - \frac{\Phi_{s,0} + \Phi_c}{J}`

**Active Stress Model:**
    Isotropic internal cellular prestress:

    .. math::
       \boldsymbol{\sigma}_{c} = \frac{P_{cell} \phi_c}{1 + \lambda \phi_c} \mathbb{1}

    Where :math:`P_{cell}` is contractile power and :math:`\lambda` is the Contact Inhibition of Locomotion
    saturation parameter.

**Primary Unknowns (Trial Functions):**
    * :math:`\mathbf{u}_s`: Solid displacement (typically P2 Lagrange)
    * :math:`p_l`: Interstitial liquid pressure (typically P1 Lagrange)
    * :math:`\Phi_c`: Cell reference volume fraction (typically P1 Lagrange)

2. Variational Formulation (Weak Form)
--------------------------------------
The system is solved monolithically. Find :math:`(\mathbf{u}_s, p_l, \Phi_c)` such that:

**:math:`R_u` (Momentum Balance):**
    .. math::
       \int_{\Omega_0} ( \mathbf{P}_{eff} + \mathbf{P}_c - J p_l \mathbf{F}^{-T} ) : \nabla_X(\delta \mathbf{u}) dV
       - \int_{\partial \Omega_0} \mathbf{t}_0 \cdot \delta \mathbf{u} dA = 0

    where :math:`\mathbf{P}_c = J \boldsymbol{\sigma}_c \mathbf{F}^{-T}`.

**:math:`R_p` (Mixture Mass Balance):**
    .. math::
       \int_{\Omega_0} [ \frac{J - J^n}{\Delta t} \delta p + \nabla_X p_l \cdot \mathbf{K}_L \cdot \nabla_X \delta p
       - (\mathbf{Q}_{diff} + \mathbf{Q}_{hapt}) \cdot \nabla_X \delta p ] dV = 0

    where :math:`\mathbf{K}_L` is the hydraulic conductivity tensor in the reference configuration.

**:math:`R_c` (Cell Species Conservation):**
    .. math::
       \int_{\Omega_0} [ \frac{\Phi_c - \Phi_c^n}{\Delta t} \delta c
       - (\mathbf{Q}_{diff} + \mathbf{Q}_{hapt}) \cdot \nabla_X \delta c - r \Phi_c \delta c ] dV = 0

3. Flux Operators (Lagrangian)
------------------------------
* **Diffusion:** :math:`\mathbf{Q}_{diff} = - D_\phi J \mathbf{F}^{-1} \mathbf{F}^{-T} \nabla_X (\Phi_c / J)`
* **Haptotaxis:** :math:`\mathbf{Q}_{hapt} = h_\phi \Phi_c \mathbf{F}^{-1} \mathbf{F}^{-T} \nabla_X ( \Phi_{s,0} / J )`

4. Simulation Setup & Boundary Conditions
-----------------------------------------
**Mechanical (u_s):**
    * **Dirichlet:** Fixed center point :math:`(u_x, u_y, u_z) = 0` to eliminate rigid body modes.
    * **Dirichlet:** Bottom ring constrained in vertical direction :math:`(u_z = 0)`.
    * **Neumann:** All other surfaces are traction-free :math:`(\mathbf{t}_0 = \mathbf{0})`.

**Hydraulic (p_l):**
    * **Dirichlet:** :math:`p_l = 0` on all boundaries (fully drained/ambient pressure).

**Biological (\Phi_c):**
    * **Neumann:** Zero flux on all boundaries :math:`(\mathbf{Q}_{diff} + \mathbf{Q}_{hapt}) \cdot \mathbf{n} = 0`.
    * **Initial Condition:** Stratified concentration :math:`c(z)` at :math:`t=0`:
        * :math:`z \in [1.0, 1.5]` mm: 1000 cells/mm³ (Top)
        * :math:`z \in [0.5, 1.0]` mm: 2000 cells/mm³ (Middle)
        * :math:`z \in [0.0, 0.5]` mm: 4000 cells/mm³ (Bottom)

**Time Stepping:**
    * Implicit Backward Euler :math:`(\theta = 1.0)` for stability.
    * :math:`\Delta t = 0.1` days (standard) or adaptive [0.01, 0.5] days.

.. list-table:: Key Parameters
   :widths: 30 15 20 20
   :header-rows: 1

   * - Parameter
     - Symbol
     - Value
     - Units
   * - Young's Modulus
     - E
     - 24.5e-6
     - MPa
   * - Poisson's Ratio
     - :math:`\nu`
     - 0.2
     - -
   * - Haptotactic Coeff.
     - :math:`h_\phi`
     - 0.25
     - cells/cell
   * - Proliferation Rate
     - :math:`r`
     - 0.25
     - days^-1

.. note::
   Numerical stability of the haptotaxis term :math:`(\nabla \phi_s)` typically
   requires higher-order elements for :math:`\mathbf{u}_s` (P2/P3) or an
   L2-projection of :math:`J` onto a continuous space to avoid gradient
   oscillations.
"""

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech

from rosaly_hydrogels import io, materials, operators
from rosaly_hydrogels.debug.mesh import get_mesh_object_size_stats
from rosaly_hydrogels.mesh_geometries import (
	CylinderGeometry,
	CylinderMarker,
	CylinderMeshGenerator,
	GmshKeys,
	MeshOptions,
)

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(frozen=True)
class UserInputs:
	"""Configuration parameters for the triphasic mechanobiological simulation.

	This class centralizes geometric, material, and numerical settings. It uses
	a frozen dataclass with a ``__post_init__`` hook to maintain immutability
	while allowing internal parameter dependencies.

	Attributes:
	    project_prefix (Path): Root directory for simulation outputs.
	    stem_name (str): Base filename for results and logs.
	    stem_mesh_name (str): Filename for the generated Gmsh mesh.
	    regenerate_mesh (bool): If True, forces mesh regeneration.
	    radius (float): Radius of the cylindrical domain (m).
	    height (float): Height of the cylindrical domain (m).
	    min_char_length (float): Minimum element size for the mesh.
	    max_char_length (float): Maximum element size for the mesh.
	    loc_bc (tuple[float, float, float]): Reference coordinates for BCs.
	    tol_geom (float): Geometric tolerance for boundary marking.
	    tag_bottom_edge (int): MeshFunction tag for the bottom perimeter.
	    tag_bottom_center (int): MeshFunction tag for the center point.
	    sec_per_day (float): Seconds in one day (86400).
	    duration_total (float): Total simulation time (days).
	    dt_initial (float): Starting time step size (days).
	    dt_min (float): Minimum allowed time step (days).
	    hapt_coeff (float): Haptotactic sensitivity coefficient.
	    prol_coeff (float): Cell proliferation rate (days^-1).
	    cil_coeff (float): Contact Inhibition of Locomotion parameter.
	    contractile_power (float): Cellular active stress magnitude (Pa).
	    v_ci (float): Individual cell volume (mm^3/cell).
	    phi_c_top (float): Initial cell volume fraction at the top.
	    phi_c_bot (float): Initial cell volume fraction at the bottom.
	    cellular_diffusion (float): Diffusion coefficient for cell motility.
	    rho_s (float): Density of the solid collagen phase (kg/m^3).
	    concentration_collagen_mg_ml (float): Collagen concentration in mg/mL.
	    phi_s_0 (float): Initial solid volume fraction.
	    quadrature_degree (int): Integration degree for weak form assembly.
	    sol_tol (list[float]): Solver tolerances [u, p, phic].
	    function_degree (int): FE degree for displacement.
	    foi_degree (int): Field of Interest FE degree.
	    steps (Sequence[dict[str, float]]): Temporal phase definitions.
	    permeability (float): Intrinsic scaffold permeability (m^2).
	    viscosity_pa_s (float): Fluid dynamic viscosity (Pa.s).
	    young_modulus (float): Young modulus of the scaffold (Pa).
	    poisson (float): Poisson ratio (-).
	    iso_params (MaterialParameters): isochoric elastic parameters.
	    vol_params (MaterialParameters): volumetric elastic parameters.
	    time_integrator_param (dict[str, int]): Adaptive stepping parameters.
	    n_iter_max (int): Max Newton-Raphson iterations.
	"""

	# --- File System & IO ---
	project_prefix: Path = Path("./outputs")
	stem_name: str = "jellyfish_contraction"
	stem_mesh_name: str = "cylinder_mesh"
	regenerate_mesh: bool = True

	# --- Geometry & Mesh ---
	radius: float = 3e-3
	height: float = 1.5e-3
	min_char_length: float = radius / 15
	max_char_length: float = radius / 15
	loc_bc: tuple[float, float, float] = (0.0, 0.0, 0.0)
	tol_geom_bc: float = 1e-4
	tag_bottom_edge: int = 20
	tag_bottom_center: int = 10

	# --- Temporal Constants ---
	sec_per_day: float = 24.0 * 3600.0
	# duration_total: float = 21.0
	duration_total: float = 3.0
	duration_init: float = 0.3
	dt_initial: float = 0.1
	dt_min: float = 0.01

	# --- Biological & Active Parameters ---
	hapt_coeff: float = 0.25
	prol_coeff: float = 0.25
	cil_coeff: float = 50.0
	contractile_power: float = 50e3
	v_ci: float = 2e-6
	# cell/mm3 * mm3/cell
	phi_c_top: float = 1000 * v_ci
	phi_c_bot: float = 4000 * v_ci
	cellular_diffusion: float = 4e-3 * 1e-6

	# --- Material Properties ---
	rho_s: float = 1060.0
	concentration_collagen_mg_ml: float = 4.0
	phi_s_0: float = concentration_collagen_mg_ml / rho_s
	permeability: float = 1.8e-15
	viscosity_pa_s: float = 1e-3
	young_modulus: float = 2.45e3
	poisson_ratio: float = 0.2

	iso_params: materials.neo_hooke.isochoric.IsochoricParameters = (
		materials.neo_hooke.isochoric.IsochoricParameters.from_young_poisson(young=young_modulus, poisson=poisson_ratio)
	)

	vol_params: materials.volumetric.VolumetricPenaltyParameters = (
		materials.volumetric.VolumetricPenaltyParameters.from_young_poisson(young=young_modulus, poisson=poisson_ratio)
	)

	# --- Numerical & Solver ---
	quadrature_degree: int = 4
	function_degree: int = 2
	foi_degree: int = 0
	n_iter_max: int = 10

	sol_tol: list[float] = field(default_factory=lambda: [1e-6, 1e-6, 1e-6])

	time_integrator_param: dict[str, int] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)

	steps: Sequence[dict[str, float]] = field(default_factory=list)

	def __post_init__(self) -> None:
		"""Logic to synchronize dependent parameters in a frozen dataclass."""
		if not self.steps:
			calculated_steps = [
				{"duration": self.duration_init, "dt_ini": self.dt_initial, "dt_min": self.dt_min},
				{"duration": self.duration_total, "dt_ini": self.dt_initial, "dt_min": self.dt_min},
			]
			object.__setattr__(self, "steps", calculated_steps)

	@property
	def hydraulic_conductivity_scalar(self) -> float:
		"""Effective hydraulic conductivity scaled by seconds per day."""
		return (self.permeability / self.viscosity_pa_s) * self.sec_per_day

	@property
	def hydraulic_conductivity_matrix(self) -> Any:
		"""Dolfin tensor representation of the hydraulic conductivity."""
		k = self.hydraulic_conductivity_scalar
		return dolfin.as_tensor([[k, 0, 0], [0, k, 0], [0, 0, k]])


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

	geometry_config = CylinderGeometry(radius=user_inputs.radius, height=user_inputs.height)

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

			with CylinderMeshGenerator(geometry_config, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=False)
			logging.getLogger(__name__).info(f"Mesh creation completed in {time.time() - begin_t:.2f}s.")

		comm.Barrier()

		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)

	# --------------------------------------- #
	#   For this example we need to tag
	#     some egdes and points too
	# provides check for set_boundray_dirichlet
	# --------------------------------------- #

	edges_mf = dolfin.MeshFunction("size_t", mesh, 1)
	edges_mf.set_all(0)

	x0, y0, z0 = user_inputs.loc_bc
	tol = user_inputs.tol_geom_bc
	r0 = user_inputs.radius

	bottom_center = dolfin.CompiledSubDomain(
		"near(x[0], x0, tol) && near(x[1], y0, tol) && near(x[2], z0, tol)", x0=x0, y0=y0, z0=z0, tol=tol
	)

	bottom_circle = dolfin.CompiledSubDomain(
		"near(x[2], z0, tol) && near(sqrt(pow(x[0]-x0, 2) + pow(x[1]-y0, 2)), r0, tol)",
		x0=x0,
		y0=y0,
		z0=z0,
		r0=r0,
		tol=tol,
	)

	bottom_center.mark(points_mf, user_inputs.tag_bottom_center)
	bottom_circle.mark(edges_mf, user_inputs.tag_bottom_edge)

	with dolfin.XDMFFile(comm, str(xdmf_base_path) + "-check-marked-points.xdmf") as f:
		f.write(points_mf)
	with dolfin.XDMFFile(comm, str(xdmf_base_path) + "-check-marked-edges.xdmf") as f:
		f.write(edges_mf)

	# ----------------------------------- #
	#   Back to our logic
	# ----------------------------------- #

	get_mesh_object_size_stats(mesh)

	begin_t_fem = time.time()

	# Initialization and Assembly
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)

	mat_iso = materials.neo_hooke.isochoric.Isochoric(
		kinematics=problem.kinematics, parameters=user_inputs.iso_params, name="hydrogel_isochoric"
	)

	mat_vol = materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=user_inputs.vol_params, name="hydrogel_volumetric"
	)

	neo_hooke_mat = mat_iso + mat_vol

	with dolfin.XDMFFile(comm, str(simulation_paths.outputs_base_name) + "_initial_phic.xdmf") as f:
		f.parameters["flush_output"] = True
		f.parameters["functions_share_mesh"] = True
		f.write(problem.phic_subsol.func, 0.0)

	if rank == 0:
		logging.getLogger(__name__).info("Initial Phi_c field exported for verification.")

	problem = set_boundary_dirichlet(problem, boundaries_mf, bottom_center, bottom_circle)
	problem = set_weak_form(problem, user_inputs, material=neo_hooke_mat)
	problem = set_qois_fois(problem, user_inputs)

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

	return success


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Initializes the poromechanical problem, function spaces, and time steps.

	This function sets up the mixed finite element formulation (u-p-phi_c coupling)
	and the temporal discretization. It implements a Taylor-Hood-like P3-P2-P2 element
	pair to ensure numerical stability.

	Note:
	    **Element Stability:** The displacement field uses :math:`P_k` Lagrange
	    elements, while the liquid pressure and cell concentration uses :math:`P_{k-1}` elements. This
	    pairing satisfies the Ladyshenskaya-Babuška-Brezzi (LBB) condition,
	    preventing spurious pressure oscillations.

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
		init_val=0.0,
	)

	problem.cell_fraction_degree = problem.displacement_degree - 1

	delta_phi = user_inputs.phi_c_top - user_inputs.phi_c_bot
	h = user_inputs.height
	gradient_cpp = f"{user_inputs.phi_c_bot}+ ({delta_phi} * (x[2]) / {h})"
	phi_c_init_expr = dolfin.Expression(gradient_cpp, degree=user_inputs.function_degree)

	problem.phic_subsol = problem.add_scalar_subsol(
		name="cell_fraction",
		family="CG",
		degree=problem.cell_fraction_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	phi_c_init_func = dolfin.interpolate(phi_c_init_expr, problem.phic_subsol.fs.collapse())
	problem.phic_subsol.func.vector()[:] = phi_c_init_func.vector()
	problem.phic_subsol.func_old.vector()[:] = phi_c_init_func.vector()
	dolfin.assign(problem.sol_func, problem.get_subsols_func_lst())

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old
	)

	for element in user_inputs.steps:
		problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	bottom_center: dolfin.CompiledSubDomain,
	bottom_circle: dolfin.CompiledSubDomain,
) -> dolfin_mech.problems.Problem:
	r"""Apply Dirichlet boundary conditions for displacement and pressure.

	This function implements the essential kinematic and hydraulic constraints
	for a 3D cylindrical poromechanical simulation. It ensures that the mesh
	does not undergo rigid body motions while allowing free radial contraction,
	and it sets a fully drained condition on all external boundaries.

	Pressure Boundary Conditions:
		- Outer surfaces (Wall, Top, Bottom): Fixed at 0.0 to simulate a
			fully drained, ambient-pressure environment.

	Displacement Boundary Conditions:
		- Bottom Center Point: :math:`u_x = 0` and :math:`u_y = 0` to prevent
			horizontal rigid body translation.
		- Bottom Outer Circle: :math:`u_z = 0` to prevent vertical rigid body
			translation while allowing radial sliding along the base.

	Args:
		problem (dolfin_mech.problems.Problem): The poromechanical problem container.
		boundaries_mf (dolfin.MeshFunction): Facet markers identifying the
			external boundaries of the cylinder (Wall, Top, Bottom).
		bottom_center (dolfin.CompiledSubDomain): Subdomain localizing the exact
			center point of the bottom face.
		bottom_circle (dolfin.CompiledSubDomain): Subdomain localizing the outer
			perimeter edge of the bottom face.

	Returns:
		dolfin_mech.problems.Problem: The problem object with step-specific
		Dirichlet constraints registered.
	"""
	for index_step in range(len(problem.steps)):
		for tag in [CylinderMarker.WALL, CylinderMarker.TOP, CylinderMarker.BOTTOM]:
			problem.add_constraint(
				V=problem.pl_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=tag,
				val=0.0,
				k_step=index_step,
			)

		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(0),
			sub_domain=bottom_center,
			val=0.0,
			method="pointwise",
			k_step=index_step,
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(1),
			sub_domain=bottom_center,
			val=0.0,
			method="pointwise",
			k_step=index_step,
		)

		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(2),
			sub_domain=bottom_circle,
			val=0.0,
			method="pointwise",
			k_step=index_step,
		)

	for constraint in problem.constraints:
		if hasattr(constraint, "bc"):
			constraint.bc.apply(problem.sol_func.vector())
	if len(problem.steps) > 0:
		for constraint in problem.steps[0].constraints:
			if hasattr(constraint, "bc"):
				constraint.bc.apply(problem.sol_func.vector())

	return problem


def set_weak_form(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	material: materials.ConstitutiveLaw[materials.MaterialParameters],
) -> dolfin_mech.problems.Problem:
	r"""Define the governing variational statements for coupled poromechanics.

	This function assembles the weak form by registering operators.

	Args:
	    problem (dolfin_mech.problems.Problem): The problem container to populate
	        with weak form operators.
	    user_inputs (UserInputs): Configuration dataclass containing material
	        properties and conductivity tensors.
	    material (materials.ConstitutiveLaw[materials.MaterialParameters]): constructor of the solid constitutive law.

	Returns:
	    dolfin_mech.problems.Problem: The problem object with governing equations
	    assigned to all simulation steps.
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

	operator_haptotaxis_rp = operators.cell.HaptotaxisFlux(
		problem.phic_subsol.subfunc,
		problem,
		user_inputs.hapt_coeff,
		user_inputs.phi_s_0,
		user_inputs.rho_s,
		problem.pl_subsol.dsubtest,
		problem.dV,
	)

	operator_cell_diff_rp = operators.cell.IsotropicDiffusion(
		problem.phic_subsol.subfunc, problem, user_inputs.cellular_diffusion, problem.pl_subsol.dsubtest, problem.dV
	)

	operator_solid_stress = operators.hyper_elasticity.pk1.HyperElasticity(
		disp=problem.displacement_subsol.subfunc,
		disp_test=problem.displacement_subsol.dsubtest,
		material=material,
		measure=problem.dV,
	)

	operator_cell_stress_init = operators.cell.active_stress.pk1.IsotropicActiveStress(
		problem.phic_subsol.subfunc,
		problem,
		problem.dV,
		p_ini=0.0,
		p_fin=user_inputs.contractile_power,
		lmbda=user_inputs.cil_coeff,
	)

	operator_cell_stress_cte = operators.cell.active_stress.pk1.IsotropicActiveStress(
		problem.phic_subsol.subfunc,
		problem,
		problem.dV,
		p_val=user_inputs.contractile_power,
		lmbda=user_inputs.cil_coeff,
	)

	operator_liquid_stress = operators.fluid_stress.triphasic.pk1.FluidStress(
		kinematics=problem.kinematics,
		function=problem.pl_subsol.subfunc,
		phi_c=problem.phic_subsol.subfunc,
		test=problem.displacement_subsol.dsubtest,
		measure=problem.dV,
	)

	operator_phic_rate = operators.ChangeRate(
		function=problem.phic_subsol.subfunc,
		function_old=problem.phic_subsol.func_old,
		test=problem.phic_subsol.dsubtest,
		dx=problem.dV,
	)

	operator_proliferation = operators.cell.Proliferation(
		problem.phic_subsol.subfunc, user_inputs.prol_coeff, problem.phic_subsol.dsubtest, problem.dV
	)

	operator_haptotaxis_rc = operators.cell.HaptotaxisFlux(
		problem.phic_subsol.subfunc,
		problem,
		user_inputs.hapt_coeff,
		user_inputs.phi_s_0,
		user_inputs.rho_s,
		problem.phic_subsol.dsubtest,
		problem.dV,
	)

	operator_cell_diff_rc = operators.cell.IsotropicDiffusion(
		problem.phic_subsol.subfunc, problem, user_inputs.cellular_diffusion, problem.phic_subsol.dsubtest, problem.dV
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=operator_darcy_gradient, k_step=index_step)
		problem.add_operator(operator=operator_change_rate, k_step=index_step)
		problem.add_operator(operator=operator_haptotaxis_rp, k_step=index_step)
		problem.add_operator(operator=operator_cell_diff_rp, k_step=index_step)
		problem.add_operator(operator=operator_solid_stress, k_step=index_step)
		problem.add_operator(operator=operator_liquid_stress, k_step=index_step)
		problem.add_operator(operator=operator_phic_rate, k_step=index_step)
		problem.add_operator(operator=operator_proliferation, k_step=index_step)
		problem.add_operator(operator=operator_haptotaxis_rc, k_step=index_step)
		problem.add_operator(operator=operator_cell_diff_rc, k_step=index_step)

	problem.add_operator(operator=operator_cell_stress_init, k_step=0)
	problem.add_operator(operator=operator_cell_stress_cte, k_step=1)

	return problem


def set_qois_fois(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> dolfin_mech.problems.Problem:
	r"""Define Fields of Interest (FOIs) and Quantities of Interest (QOIs).

	This function establishes the diagnostic variables required to evaluate the
	simulation's physical validity. It defines spatial fields (FOIs) for full-domain
	visualization and scalar probes (QOIs) at critical geometric locations.

	Specifically, this function registers:

	1. The current Eulerian fluid volume fraction as an FOI, computed as
		:math:`\phi_f = 1.0 - (\Phi_c + \Phi_{s_0}) / J`.
	2. A QOI tracking the vertical displacement (settlement) at the top center of
		the geometry.
	3. A QOI monitoring the interstitial pore pressure at the exact core of the
		domain.
	4. A QOI tracking the base contraction.

	Args:
		problem (dolfin_mech.problems.Problem): The problem container to update
			with the requested evaluation fields and probes.
		user_inputs (UserInputs): Configuration dataclass containing geometric
			parameters, initial conditions, and finite element degrees.

	Returns:
		dolfin_mech.problems.Problem: The problem object with registered FOIs for
		XDMF export and QOIs for time-series logging.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	phi_c = problem.phic_subsol.subfunc
	phi_s_0 = user_inputs.phi_s_0
	jac = problem.kinematics.J

	phi_f_euler = 1.0 - (phi_c + phi_s_0) / jac

	problem.add_foi(name="current_fluid_fraction", expr=phi_f_euler, fs=problem.sfoi_fs, update_type="project")

	x0, y0, z0 = user_inputs.loc_bc
	top_center_pt = [x0, y0, z0 + user_inputs.height]

	problem.add_qoi(
		name="top_settlement_z", expr=problem.displacement_subsol.subfunc[2], point=top_center_pt, update_type="direct"
	)

	center_pt = [x0, y0, z0 + (user_inputs.height / 2.0)]
	problem.add_qoi(name="core_pore_pressure", expr=problem.pl_subsol.subfunc, point=center_pt, update_type="direct")

	bottom_rad_pt = [user_inputs.radius, y0, z0]
	problem.add_qoi(
		name="bottom_rad_disp", expr=problem.displacement_subsol.subfunc[0], point=bottom_rad_pt, update_type="direct"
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


if __name__ == "__main__":
	io.configure_logging(rank)

	sim_success = main()
