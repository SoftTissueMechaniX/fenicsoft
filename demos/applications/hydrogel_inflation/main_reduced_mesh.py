# ----------------------------------- #
# Author:		  Thomas Lavigne	   #
# Affiliation:	 LMS, Polytechnique   #
# Fund:			ANR ROSALY		   #
# Date:			18-12-2025		   #
# ----------------------------------- #

r"""Perfused microchannel in a collagen hydrogel with an endothelial barrier (reduced mesh).

Reproduces the inflation experiment of `Dessalles et al. (2022) <https://doi.org/10.1088/1758-5090/ac2baa>`_:
box :math:`[0, L] \times [0, W] \times [0, H]` crossed along :math:`x` by a channel of radius :math:`R_0`, whose wall
:math:`\Gamma_c` carries the lumen pressure and a cell-monolayer resistance :math:`R_{cell}`.

.. image:: /_static/resources/bcs_hydrogel.png
	:align: center
	:alt: Geometry and Boundary Conditions
	:width: 600px

Reduced chip for quick runs: :math:`L/60`, :math:`W/2`, :math:`H/2` of the full one
(:math:`0.25 \times 1 \times 1.5` mm) and :math:`\Delta P = -250/60` Pa, so :math:`\Delta P / L` is unchanged.

BCs (all steps, also applied to the initial vector :math:`\mathbf u = \mathbf 0`, :math:`p = 0`):
:math:`u_x = 0` on LEFT/RIGHT, :math:`u_y = 0` on FRONT/BACK, :math:`\mathbf u = \mathbf 0` on BOTTOM (coverslip),
:math:`p = 0` on TOP (drained), no flux elsewhere. Lumen pressure on :math:`\Gamma_c`:

.. math::
	P(\mathbf X, t) = P_0(t) + \frac{\Delta P(t)}{L} (\mathbf X - \mathbf X_0) \cdot \mathbf e_x

ramped from 0 (step 1, 0.5 s), held (step 2, 0.5 s), ramped back to 0 (step 3, 0.5 s).

Equations (reference configuration, incompressible constituents)
----------------------------------------------------------------
Skeleton: Neo-Hookean + quadratic volumetric penalty (:math:`E` = 5 kPa, :math:`\nu` = 0.4).

.. math::
	R_u &= \int_{\Omega_0} \big(\mathbf P_{eff} - J p\, \mathbf F^{-T}\big) : \nabla\delta\mathbf u \,\mathrm dV
	       + \int_{\Gamma_c} P\, J\mathbf F^{-T}\mathbf N\cdot\delta\mathbf u \,\mathrm dS = 0 \\
	R_p &= \int_{\Omega_0} \dot J\,\delta p + \mathbf K_L \nabla p \cdot \nabla \delta p \,\mathrm dV
	       + \int_{\Gamma_c} \frac{p - P_0}{R_{cell}}\,\delta p \,\mathrm dS = 0

:math:`\mathbf K_L = k\, J\mathbf C^{-1}` (``materials.permeability.constant``): pull-back of the isotropic
current conductivity :math:`k\,\mathbf I`, :math:`k = k_{int}/\eta`.

The Robin term uses the peak inlet pressure :math:`P_0` (constant) at every step.

Validation
----------
Qualitative: mean radial strain of the channel versus time (Fig. 3a-iii of the paper), wall displacement GIFs
(``post_process.py``).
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

from fenicsoft import integration, io, materials, operators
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
	r"""Inputs of the demo (SI units).

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of results and logs.
	    stem_mesh_name: Base name of the mesh files.
	    regenerate_mesh: Regenerate the mesh even if it exists.
	    length_box: :math:`L`.
	    width_box: :math:`W`.
	    height_box: :math:`H`.
	    vessel_z: Height :math:`z_0` of the channel axis.
	    vessel_radius: :math:`R_0`.
	    sleeve_ratio: :math:`a_s`, radius of the meshing sleeve around the channel :math:`a_s R_0`.
	    min_char_length: Minimal mesh size.
	    max_char_length: Maximal mesh size.
	    refinement_cylinder: Wall refinement ``(min_size, dist_min, dist_max)``.
	    gmsh_extra_opts: Extra Gmsh options.
	    meshgen_rel_tol: Relative tolerance of the mesh generator.
	    initial_pressure: Initial :math:`p`.
	    inlet_pressure: Peak :math:`P_0`.
	    delta_cyl_pressure: Peak :math:`\Delta P` along the channel.
	    quadrature_degree: Quadrature degree.
	    sol_tol: Newton tolerances ``[u, p]``.
	    function_degree: Degree :math:`k` of :math:`\mathbf u` (:math:`p`: :math:`k - 1`).
	    foi_degree: Degree of the output fields.
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    pressure_family: Element family of :math:`p`.
	    pressure_name: Name of :math:`p`.
	    steps: Time steps (s).
	    hydraulic_resistance_cell: :math:`R_{cell}` (Pa s/m).
	    hydraulic_conductivity_scalar: :math:`k = k_{int}/\mu`.
	    iso_params: Neo-Hookean parameters.
	    vol_params: Volumetric penalty parameters.
	    time_integrator_param: Adaptive time-stepping parameters.
	    n_iter_max: Maximal Newton iterations.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "hydrogel_inflation"
	stem_mesh_name: str = "cubeminuscylinder_mesh"
	regenerate_mesh: bool = True
	length_box: float = 15e-3 / 60
	width_box: float = 2e-3 / 2
	height_box: float = 3e-3 / 2
	vessel_z: float = 4e-4
	vessel_radius: float = 120e-6 / 2
	sleeve_ratio: float = 2.3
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

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: [
			integration.Step(duration=0.5, init_dt=0.05, min_dt=0.01),  # loading, t: 0 -> 0.5 s
			integration.Step(duration=0.5, init_dt=0.1, min_dt=0.01),  # sustaining, t: 0.5 -> 1 s
			integration.Step(duration=0.5, init_dt=0.1, min_dt=0.01),  # relaxation, t: 1 -> 1.5 s
		]
	)
	hydraulic_resistance_cell: float = 1e12
	hydraulic_conductivity_scalar: float = 4e-14 / 1e-3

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

	@property
	def vessel_center(self) -> Tuple[float, float, float]:
		r"""Channel inlet centre :math:`\mathbf X_0 = (0, W/2, z_0)`."""
		return (0.0, self.width_box / 2, self.vessel_z)

	@property
	def vessel_vector(self) -> Tuple[float, float, float]:
		r"""Channel axis :math:`(L, 0, 0)`."""
		return (self.length_box, 0.0, 0.0)

	@property
	def sleeve_radius(self) -> float:
		r"""Radius of the meshing sleeve around the channel :math:`a_s R_0`."""
		return self.sleeve_ratio * self.vessel_radius


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	r"""Run the demo: mesh, problem, solve, post-processing (MPI-aware).

	Plots and 3D GIFs are made in serial only; under MPI the command to run them afterwards is logged.

	Args:
	    user_inputs: Inputs.

	Returns:
	    True if the time integration completed.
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

		if comm.Get_size() > 1:
			# matplotlib on rank 0 while the other ranks wait in MPI can take hours (mathtext): plot in serial.
			cmd = (
				f"python3 -c 'from post_process import plot_3aiii_dynamics, plot_3d_xz_angled_evolution; "
				f"from pathlib import Path; "
				f'plot_3aiii_dynamics(dat_file="{qoi_path}", output_folder=Path("{simulation_paths.images_folder}")); '
				f"plot_3d_xz_angled_evolution("
				f'dat_file="{qoi_path}", '
				f"length={geometry_config.length}, "
				f"radius={geometry_config.cyl_radius}, "
				f"y_c={geometry_config.cyl_center[1]}, "
				f"z_c={geometry_config.cyl_center[2]}, "
				f'output_folder=Path("{simulation_paths.images_folder}")'
				f")'"
			)

			logging.getLogger(__name__).warning(f"MPI run (>1 rank): plots skipped. Run them in serial:\n{cmd}")
		else:
			logging.getLogger(__name__).info("Serial run: plots and 3D GIFs...")
			plot_3aiii_dynamics(dat_file=qoi_path, output_folder=simulation_paths.images_folder)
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
	r"""Build the :math:`(\mathbf u, p)` problem with :math:`P_k / P_{k-1}` elements (LBB-stable) and its steps.

	Args:
	    mesh: Mesh.
	    domains_mf: Cell markers.
	    boundaries_mf: Facet markers.
	    points_mf: Point markers.
	    user_inputs: Inputs.

	Returns:
	    The problem.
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

	integration.add_steps(problem, user_inputs.steps)

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	r"""Apply the Dirichlet BCs at every step and to the initial vector (module docstring).

	Args:
	    problem: Problem.
	    boundaries_mf: Facet markers.

	Returns:
	    The problem.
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
	r"""Apply the lumen pressure :math:`P(\mathbf X, t)` on :math:`\Gamma_c`: ramp up, hold, ramp down (one per step).

	Args:
	    problem: Problem.
	    user_inputs: Inputs.

	Returns:
	    The problem.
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
	r"""Add the operators of :math:`R_u` and :math:`R_p` (module docstring) to every step.

	Darcy, :math:`\dot J`, skeleton stress, fluid stress and the :math:`R_{cell}` barrier on :math:`\Gamma_c`.

	Args:
	    problem: Problem.
	    user_inputs: Inputs.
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
	r"""Add the output fields (DG) and the channel QOIs.

	* FOIs: :math:`\mathbf E_{gl}` and its von Mises value, :math:`\boldsymbol\sigma_s`,
	  :math:`\boldsymbol\sigma_{tot} = \boldsymbol\sigma_s - p\mathbf I`, von Mises of :math:`\boldsymbol\sigma_s`,
	  :math:`\mathbf w = -\frac{1}{J}\mathbf F\mathbf K_L\nabla_{\mathbf X} p = -k\nabla_{\mathbf x} p`.
	* ``mean_radial_strain``: :math:`\varepsilon = \frac{1}{A R_0}\int_{\Gamma_c} -\mathbf u\cdot\mathbf N \,\mathrm dS`
	  (:math:`A` = wall area, :math:`-\mathbf N` points away from the axis).
	* ``disp_cyl_<line>_<i>_<j>``: :math:`u_j` at 20 points along the top, bottom, front and back wall lines.

	Args:
	    problem: Problem.
	    geometry_config: Box and channel geometry.
	    user_inputs: Inputs.
	    material: Skeleton constitutive law.

	Returns:
	    The problem.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	# --- Green-Lagrange Strain ---
	# problem.kinematics.E is the Green-Lagrange strain tensor
	e_gl = problem.kinematics.E
	problem.add_foi(expr=e_gl, fs=problem.mfoi_fs, name="e_gl", update_type="project")

	# Von Mises Strain (Scalar invariant of the strain tensor)
	identity = dolfin.Identity(problem.mesh.geometry().dim())
	e_dev = problem.kinematics.E_dev  # E - tr(E)/3 I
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

	# Darcy velocity (current configuration): w = -(1/J) F K_L grad_X(p) = -k grad_x(p)
	darcy_vel_expr = (
		-(1.0 / problem.kinematics.J)
		* problem.kinematics.F
		* dolfin.dot(problem.permeability.tensor, dolfin.grad(problem.pl_subsol.subfunc))
	)
	problem.add_foi(expr=darcy_vel_expr, fs=problem.vfoi_fs, name="darcy_velocity", update_type="project")

	# --- Surface and Radius Setup ---
	# Wall surface area. ``dolfin.assemble`` of a scalar form already returns the
	# global (MPI-reduced) value, so no extra ``MPI.sum`` is needed.
	surf_global = dolfin.assemble(dolfin.Constant(1.0) * problem.dS(int(CubeMinusCylinderMarker.CYL_WALL)))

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
	r"""Integrate in time (Newton, adaptive steps) and write solution, QOIs and logs.

	Args:
	    problem: Problem.
	    results_base_name: Prefix of solution and ``-qois`` files.
	    outputs_base_name: Prefix of ``.out`` and ``.sta`` logs.
	    user_inputs: Inputs.

	Returns:
	    True if the time integration completed.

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


# ----------------------------------- #
# Main Script			  #
# ----------------------------------- #
if __name__ == "__main__":
	io.configure_logging(rank)

	# FE Solving & Post-Proc
	sim_success = main()
	io.exit_now(0 if sim_success else 1)
