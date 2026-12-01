# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Free contraction of a fibroblast-seeded collagen gel disc ("jellyfish") over 21 days.

Reproduces Manzano et al. (2015), "21-day dynamic contraction of human fibroblast-seeded collagen hydrogels".
Cylinder of radius :math:`R` and height :math:`H`, drained (:math:`p = 0`) and traction-free on all its faces,
zero cell flux. Initial cells stratified: :math:`\Phi_{c,0}(z) = \Phi_{c,bot} + (\Phi_{c,top} - \Phi_{c,bot})\, z/H`.
Step 1 (0.5 day) ramps :math:`P_{cell}` to 50 kPa, step 2 (20.5 days) holds it.

Rigid modes: :math:`u_x = u_y = 0` at the bottom centre, :math:`u_y = 0` at the bottom anchor :math:`(R, 0, 0)`
(rotation about :math:`z`), :math:`u_z = 0` on the bottom circle :math:`r = R`. Both points are snapped onto
the closest mesh vertex (:func:`fenicsoft.mesh.closest_vertex`): a pointwise BC off a vertex is empty.
Same as ``main.py`` with the smoothed substrate :math:`\tilde\phi_s` (internal variable) in the haptotaxis.

Model
-----
Saturated mixture of collagen (s), liquid (l) and cells (c), all incompressible:
:math:`\phi_s + \phi_l + \phi_c = 1`, :math:`\Phi_s = \Phi_{s,0}` (Lagrangian fractions :math:`\Phi = J\phi`).
Isotropic cell prestress, saturated by contact inhibition of locomotion (CIL):

.. math::
	\boldsymbol\sigma_c = \frac{P_{cell}\,\phi_c}{1 + \lambda\phi_c}\,\mathbf I, \qquad
	\mathbf P_c = J \boldsymbol\sigma_c \mathbf F^{-T}, \qquad
	s = 1 - \frac{\Phi_c}{\Phi_{c,max}}

Cell fluxes (reference configuration), with the smoothed substrate fraction :math:`\tilde\phi_s`:

.. math::
	\mathbf Q_{diff} = -D\, J \mathbf C^{-1} \nabla \Big(\frac{\Phi_c}{J}\Big), \qquad
	\mathbf Q_{hapt} = h\, \Phi_c\, \mathbf C^{-1} \nabla (\tilde\phi_s \rho_s)

Residuals, unknowns :math:`(\mathbf u, p, \Phi_c, \tilde\phi_s)`
------------------------------------------------------------------
.. math::
	R_u &= \int_{\Omega_0} \big(\mathbf P_{eff} + \mathbf P_c - (J - \Phi_c)\, p\, \mathbf F^{-T}\big)
	       : \nabla\delta\mathbf u \,\mathrm dV = 0 \\
	R_p &= \int_{\Omega_0} \frac{J - J^n}{\Delta t}\,\delta p + \mathbf K_L \nabla p \cdot \nabla\delta p
	       - (\mathbf Q_{diff} + s\,\mathbf Q_{hapt}) \cdot \nabla\delta p \,\mathrm dV = 0 \\
	R_c &= \int_{\Omega_0} \frac{\Phi_c - \Phi_c^n}{\Delta t}\,\delta\Phi_c
	       - (\mathbf Q_{diff} + s\,\mathbf Q_{hapt}) \cdot \nabla\delta\Phi_c
	       - r\, s\, \Phi_c\, \delta\Phi_c \,\mathrm dV = 0 \\
	R_s &= \int_{\Omega_0} \Big(\tilde\phi_s - \frac{\Phi_{s,0}}{J}\Big)\, \delta\tilde\phi_s \,\mathrm dV = 0

:math:`\mathbf K_L = k\, J\mathbf C^{-1}` (``materials.permeability.constant``): pull-back of the isotropic
current conductivity :math:`k\,\mathbf I`, :math:`k = k_{int}/\eta`.

:math:`R_s` is a monolithic :math:`L^2` projection: :math:`\nabla(\Phi_{s,0}/J)` computed directly from
:math:`\mathbf u` oscillates and makes Newton diverge.
"""

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech
from dolfin_mech.core import PinpointSubDomain

from fenicsoft import integration, io, materials, operators
from fenicsoft.debug.mesh import get_mesh_object_size_stats
from fenicsoft.materials.cell.active.activation import ActivatedStep, ActivePowerConfig, configs_from_steps
from fenicsoft.mesh import closest_vertex
from fenicsoft.mesh_geometries import (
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
	r"""Inputs of the demo (SI units, time in days).

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of results and logs.
	    stem_mesh_name: Base name of the mesh files.
	    regenerate_mesh: Regenerate the mesh even if it exists.
	    radius: :math:`R`.
	    height: :math:`H`.
	    mesh_min_divisor: :math:`n_{min}`, minimal mesh size :math:`R / n_{min}`.
	    mesh_max_divisor: :math:`n_{max}`, maximal mesh size :math:`R / n_{max}`.
	    loc_bc: Centre of the bottom face.
	    tol_geom_bc: Geometric tolerance of the BC markers.
	    tag_bottom_edge: Marker of the bottom circle.
	    tag_bottom_center: Marker of the bottom centre point.
	    tag_bottom_anchor: Marker of the bottom anchor point :math:`(R, 0, 0)`.
	    sec_per_day: Seconds per day.
	    steps: Time steps (days), each with its :math:`P_{cell}(t)` (``activation``; ``ActivePowerConfig.function``
	        for a function of :math:`t`).
	    rho_s: Collagen density :math:`\rho_s`.
	    concentration_collagen_mg_ml: Collagen concentration (mg/mL).
	    permeability: Intrinsic permeability (m^2).
	    viscosity_pa_s: Liquid viscosity (Pa s).
	    young_modulus: :math:`E`.
	    poisson_ratio: :math:`\nu`.
	    v_ci: Volume of one cell (mm^3).
	    cell_density_top: Initial cell density :math:`n_{top}` at the top (cells/mm^3).
	    cell_density_bot: Initial cell density :math:`n_{bot}` at the bottom (cells/mm^3).
	    phi_c_max_factor: :math:`f_{max} = \Phi_{c,max} / \Phi_{c,bot}`.
	    cellular_diffusion: :math:`D` (m^2/day).
	    hapt_ratio: :math:`a_h = h \rho_s / D`.
	    prol_coeff: :math:`r` (1/day).
	    cil_coeff: :math:`\lambda`.
	    quadrature_degree: Quadrature degree.
	    function_degree: Degree :math:`k` of :math:`\mathbf u` (others: :math:`k - 1`).
	    foi_degree: Degree of the output fields.
	    n_iter_max: Maximal Newton iterations.
	    sol_tol: Newton tolerances per unknown.
	    time_integrator_param: Adaptive time-stepping parameters.
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    pressure_family: Element family of :math:`p`.
	    pressure_name: Name of :math:`p`.
	    cell_fraction_family: Element family of :math:`\Phi_c`.
	    cell_fraction_name: Name of :math:`\Phi_c`.
	    substrate_smoothed_family: Element family of :math:`\tilde\phi_s`.
	    substrate_smoothed_name: Name of :math:`\tilde\phi_s`.
	"""

	# --- File System & IO ---
	project_prefix: Path = Path("./outputs_int_var")
	stem_name: str = "jellyfish_contraction"
	stem_mesh_name: str = "cylinder_mesh"
	regenerate_mesh: bool = True

	# --- Geometry & Mesh ---
	radius: float = 3e-3
	height: float = 1.5e-3
	mesh_min_divisor: float = 15.0
	mesh_max_divisor: float = 15.0
	loc_bc: tuple[float, float, float] = (0.0, 0.0, 0.0)
	tol_geom_bc: float = 1e-4
	tag_bottom_edge: int = 20
	tag_bottom_center: int = 10
	tag_bottom_anchor: int = 11

	# --- Temporal Constants ---
	sec_per_day: float = 24.0 * 3600.0
	# duration_total: float = 21.0
	steps: Sequence[ActivatedStep] = field(
		default_factory=lambda: [
			ActivatedStep(
				duration=0.5, init_dt=0.1, min_dt=0.01, activation=ActivePowerConfig.ramp(ini=0.0, fin=50e3)
			),  # P_cell: 0 -> 50 kPa
			ActivatedStep(
				duration=20.5, init_dt=0.1, min_dt=0.01, activation=ActivePowerConfig.constant(value=50e3)
			),  # hold
		]
	)

	# --- Material Properties ---
	rho_s: float = 1060.0
	concentration_collagen_mg_ml: float = 4.0
	permeability: float = 1.8e-15
	viscosity_pa_s: float = 1e-3
	young_modulus: float = 2.0e3
	poisson_ratio: float = 0.2

	# --- Biological & Active Parameters ---
	v_ci: float = 2e-6
	# cell/mm3 * mm3/cell
	cell_density_top: float = 1000.0
	cell_density_bot: float = 4000.0
	phi_c_max_factor: float = 1.5
	cellular_diffusion: float = 4e-3 * 1e-6
	hapt_ratio: float = 10.0
	prol_coeff: float = 0.25
	cil_coeff: float = 50.0
	# --- Numerical & Solver ---
	quadrature_degree: int = 4
	function_degree: int = 2
	foi_degree: int = 0
	n_iter_max: int = 10

	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	pressure_family: str = "CG"
	pressure_name: str = "liquid_pressure"
	cell_fraction_family: str = "CG"
	cell_fraction_name: str = "cell_fraction"
	substrate_smoothed_family: str = "CG"
	substrate_smoothed_name: str = "substrate_smoothed"

	sol_tol: list[float] = field(default_factory=lambda: [1e-6, 1e-6, 1e-6, 1e-6])

	time_integrator_param: dict[str, int] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)

	@property
	def min_char_length(self) -> float:
		r"""Minimal mesh size :math:`R / n_{min}`."""
		return self.radius / self.mesh_min_divisor

	@property
	def max_char_length(self) -> float:
		r"""Maximal mesh size :math:`R / n_{max}`."""
		return self.radius / self.mesh_max_divisor

	@property
	def phi_s_0(self) -> float:
		r""":math:`\Phi_{s,0} = c_{col} / \rho_s` (collagen concentration in kg/m^3 = mg/mL)."""
		return self.concentration_collagen_mg_ml / self.rho_s

	@property
	def iso_params(self) -> materials.iso.neo_hooke.Parameters:
		r"""Neo-Hookean parameters from :math:`(E, \nu)`."""
		return materials.iso.neo_hooke.Parameters.from_young_poisson(
			young=self.young_modulus, poisson=self.poisson_ratio
		)

	@property
	def vol_params(self) -> materials.volumetric.VolumetricPenaltyParameters:
		r"""Volumetric penalty parameters from :math:`(E, \nu)`."""
		return materials.volumetric.VolumetricPenaltyParameters.from_young_poisson(
			young=self.young_modulus, poisson=self.poisson_ratio
		)

	@property
	def phi_c_top(self) -> float:
		r""":math:`\Phi_{c,top} = n_{top}\, v_{ci}`."""
		return self.cell_density_top * self.v_ci

	@property
	def phi_c_bot(self) -> float:
		r""":math:`\Phi_{c,bot} = n_{bot}\, v_{ci}`."""
		return self.cell_density_bot * self.v_ci

	@property
	def phi_c_max(self) -> float:
		r""":math:`\Phi_{c,max} = f_{max}\, \Phi_{c,bot}`."""
		return self.phi_c_max_factor * self.phi_c_bot

	@property
	def hapt_coeff(self) -> float:
		r""":math:`h = a_h D / \rho_s`."""
		return self.hapt_ratio * self.cellular_diffusion / self.rho_s

	@property
	def hydraulic_conductivity_scalar(self) -> float:
		r"""Hydraulic conductivity :math:`k_{int} / \eta`, per day."""
		return (self.permeability / self.viscosity_pa_s) * self.sec_per_day


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	r"""Run the demo: mesh, BC markers, problem, solve, plots (MPI-aware).

	Writes check files of the marked points/edges and of :math:`\Phi_{c,0}`. Under MPI the plots are skipped and the
	serial command that makes them is printed.

	Args:
	    user_inputs: Inputs.

	Returns:
	    True if the time integration completed.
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

	# Pointwise BCs need mesh vertices: snap the target points (the disc centre is not always a Gmsh node)
	tol_pt = 1e-6 * user_inputs.min_char_length
	c = closest_vertex(mesh, [x0, y0, z0])
	a = closest_vertex(mesh, [x0 + r0, y0, z0])
	bottom_center = PinpointSubDomain(coords=c, tol=tol_pt)
	bottom_anchor = PinpointSubDomain(coords=a, tol=tol_pt)
	if rank == 0:
		logging.getLogger(__name__).info(f"Bottom centre snapped to {c}, bottom anchor to {a}.")

	bottom_circle = dolfin.CompiledSubDomain(
		"near(x[2], z0, tol) && near(sqrt(pow(x[0]-x0, 2) + pow(x[1]-y0, 2)), r0, tol)",
		x0=x0,
		y0=y0,
		z0=z0,
		r0=r0,
		tol=tol,
	)

	bottom_center.mark(points_mf, user_inputs.tag_bottom_center)
	bottom_anchor.mark(points_mf, user_inputs.tag_bottom_anchor)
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

	mat_iso = materials.iso.neo_hooke.Constitutive(
		kinematics=problem.kinematics, parameters=user_inputs.iso_params, name="hydrogel_isochoric"
	)

	mat_vol = materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=user_inputs.vol_params, name="hydrogel_volumetric"
	)

	active_params = materials.cell.active.iso.Parameters(
		phi_c=problem.phic_subsol.subfunc,
		power_configs=configs_from_steps(user_inputs.steps),
		simulation_steps=problem.steps,
		lmbda=user_inputs.cil_coeff,
	)

	mat_cell = materials.cell.active.iso.Constitutive(problem.kinematics, active_params, name="cells")

	neo_hooke_mat = mat_iso + mat_vol + mat_cell

	with dolfin.XDMFFile(comm, str(xdmf_base_path) + "_initial_phic.xdmf") as f:
		f.parameters["flush_output"] = True
		f.parameters["functions_share_mesh"] = True
		f.write(problem.phic_subsol.func, 0.0)

	if rank == 0:
		logging.getLogger(__name__).info("Initial Phi_c field exported for verification.")

	problem = set_boundary_dirichlet(problem, boundaries_mf, bottom_center, bottom_anchor, bottom_circle)
	problem = set_weak_form(problem, user_inputs, material=neo_hooke_mat)
	problem = set_qois_fois(problem, user_inputs, material=neo_hooke_mat)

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
			logging.getLogger(__name__).warning(
				"MPI detected (>1 rank). Skipping plot generation to prevent resource locking."
			)

			# Build the CLI command invoking the specific function
			cmd = (
				f"python3 -c 'from main_internal_variable import plot_jellyfish_qois; "
				f"plot_jellyfish_qois("
				f'qoi_file_path="{qoi_path}", '
				f"radius={user_inputs.radius}, "
				f'images_dir="{simulation_paths.images_folder}", '
				f'stem_name="{user_inputs.stem_name}"'
				f")'"
			)

			print("\n" + "!" * 60)
			print("TO GENERATE PLOTS IN SERIAL, RUN:")
			print(cmd)
			print("!" * 60 + "\n")

		else:
			logging.getLogger(__name__).info("Serial mode detected. Generating plots...")
			plot_jellyfish_qois(
				qoi_file_path=str(qoi_path),
				radius=user_inputs.radius,
				images_dir=str(simulation_paths.images_folder),
				stem_name=user_inputs.stem_name,
			)

	comm.Barrier()

	return success


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Build the :math:`(\mathbf u, p, \Phi_c, \tilde\phi_s)` problem, :math:`\Phi_{c,0}(z)` and the steps.

	Elements :math:`P_k / P_{k-1}` (LBB-stable).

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
		init_val=0.0,
	)

	problem.cell_fraction_degree = problem.displacement_degree - 1

	delta_phi = user_inputs.phi_c_top - user_inputs.phi_c_bot
	h = user_inputs.height
	gradient_cpp = f"{user_inputs.phi_c_bot}+ ({delta_phi} * (x[2]) / {h})"
	phi_c_init_expr = dolfin.Expression(gradient_cpp, degree=user_inputs.function_degree)

	problem.phic_subsol = problem.add_scalar_subsol(
		name=user_inputs.cell_fraction_name,
		family=user_inputs.cell_fraction_family,
		degree=problem.cell_fraction_degree,
	)

	# internal variable for smooth hapoptaxis flux
	problem.phis_subsol = problem.add_scalar_subsol(
		name=user_inputs.substrate_smoothed_name,
		family=user_inputs.substrate_smoothed_family,
		degree=problem.displacement_degree - 1,
		init_val=user_inputs.phi_s_0,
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

	integration.add_steps(problem, user_inputs.steps)

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem,
	boundaries_mf: dolfin.MeshFunction,
	bottom_center: PinpointSubDomain,
	bottom_anchor: PinpointSubDomain,
	bottom_circle: dolfin.CompiledSubDomain,
) -> dolfin_mech.problems.Problem:
	r"""Apply :math:`p = 0` on all faces and the rigid-mode BCs, also to the initial vector.

	:math:`u_x = u_y = 0` at the bottom centre (translations), :math:`u_y = 0` at the bottom anchor
	:math:`(R, 0, 0)` (rotation about :math:`z`), :math:`u_z = 0` on the bottom circle (translation and rotations
	about :math:`x, y`).

	Args:
	    problem: Problem.
	    boundaries_mf: Facet markers.
	    bottom_center: Bottom centre point (a mesh vertex).
	    bottom_anchor: Bottom anchor point :math:`(R, 0, 0)` (a mesh vertex).
	    bottom_circle: Bottom circle :math:`r = R`.

	Returns:
	    The problem.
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
			V=problem.displacement_subsol.fs.sub(1),
			sub_domain=bottom_anchor,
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
	r"""Register :math:`R_u, R_p, R_c, R_s` (module docstring) at every step.

	Args:
	    problem: Problem.
	    user_inputs: Inputs.
	    material: Solid law (passive gel + cell prestress).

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

	operator_haptotaxis_rp = operators.cell.SaturatedHaptotaxisFluxSmooth(
		problem.phic_subsol.subfunc,
		problem.phis_subsol.subfunc,
		user_inputs.rho_s,
		problem,
		user_inputs.hapt_coeff,
		user_inputs.phi_c_max,
		problem.pl_subsol.dsubtest,
		problem.dV,
	)

	operator_cell_diff_rp = operators.cell.IsotropicDiffusion(
		problem.phic_subsol.subfunc, problem, user_inputs.cellular_diffusion, problem.pl_subsol.dsubtest, problem.dV
	)

	operator_liquid_stress = operators.fluid_stress.pk1.FluidStress(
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

	operator_proliferation = operators.cell.SaturatedProliferation(
		problem.phic_subsol.subfunc,
		user_inputs.prol_coeff,
		user_inputs.phi_c_max,
		problem.phic_subsol.dsubtest,
		problem.dV,
	)

	operator_haptotaxis_rc = operators.cell.SaturatedHaptotaxisFluxSmooth(
		problem.phic_subsol.subfunc,
		problem.phis_subsol.subfunc,
		user_inputs.rho_s,
		problem,
		user_inputs.hapt_coeff,
		user_inputs.phi_c_max,
		problem.phic_subsol.dsubtest,
		problem.dV,
	)

	operator_cell_diff_rc = operators.cell.IsotropicDiffusion(
		problem.phic_subsol.subfunc, problem, user_inputs.cellular_diffusion, problem.phic_subsol.dsubtest, problem.dV
	)

	operator_phis = operators.cell.SubstrateProjection(
		phi_s_func=problem.phis_subsol.subfunc,
		test_phi_s=problem.phis_subsol.dsubtest,
		kin_j=problem.kinematics.J,
		phi_s0=user_inputs.phi_s_0,
		measure=problem.dV,
	)

	for index_step in range(len(problem.steps)):
		operator_solid_stress = operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=index_step,
		)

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
		problem.add_operator(operator=operator_phis, k_step=index_step)

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	material: materials.ConstitutiveLaw[materials.MaterialParameters],
) -> dolfin_mech.problems.Problem:
	r"""Register the outputs.

	FOI: :math:`\phi_l = 1 - (\Phi_c + \Phi_{s,0})/J`. QOIs: :math:`u_z` at the top centre, :math:`p` at the core,
	:math:`u_x` at :math:`(R, 0, 0)` (base contraction), :math:`P_{cell}`.

	Args:
	    problem: Problem.
	    user_inputs: Inputs.
	    material: Solid law (its ``cells`` component gives :math:`P_{cell}`).

	Returns:
	    The problem.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	phi_c = problem.phic_subsol.subfunc
	phi_s_0 = user_inputs.phi_s_0
	jac = problem.kinematics.J

	phi_f_euler = materials.saturated_mixture.eulerian_porosity(jac, phi_s_0, phi_c)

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

	cell_mat = next(m for m in material.components if m.name == "cells")

	def get_p_active(_: Any) -> float:
		return cell_mat.current_power

	problem.add_qoi(
		name="contractile_power_Pa",
		expr=get_p_active,
		point=[0, 0, 0],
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


def plot_jellyfish_qois(qoi_file_path: str, radius: float, images_dir: str, stem_name: str) -> None:
	r"""Plot the QOIs and the base diameter :math:`2(R + u_x)` (mm) against time (serial)."""
	import matplotlib

	matplotlib.use("Agg")
	import logging
	from pathlib import Path

	import matplotlib.pyplot as plt
	import pandas as pd

	_qoi_file_path = Path(qoi_file_path)
	_images_dir = Path(images_dir)

	if not _qoi_file_path.exists():
		logging.getLogger(__name__).warning(f"QOI file {_qoi_file_path} not found.")
		return

	try:
		cols = ["t", "top_settlement_z", "core_pore_pressure", "bottom_rad_disp", "contractile_power_Pa"]

		df = pd.read_csv(str(_qoi_file_path), sep=r"\s+", names=cols, comment="#", index_col=False)

		df = df.dropna().reset_index(drop=True)

		for col in cols:
			df[col] = pd.to_numeric(df[col], errors="coerce")
		df = df.dropna()

	except Exception as e:
		logging.getLogger(__name__).error(f"Failed to read QOI data: {e}")
		return

	df["diameter_mm"] = 2 * (radius + df["bottom_rad_disp"]) * 1e3

	time_vals = df["t"]
	qoi_columns = [col for col in df.columns if col != "t"]

	for qoi_name in qoi_columns:
		fig, ax = plt.subplots(figsize=(8, 5))

		ax.plot(time_vals, df[qoi_name], marker="o", markersize=4, linewidth=1.5, color="#1f77b4")

		if qoi_name == "diameter_mm":
			ax.axhline(y=2 * radius * 1e3, color="r", linestyle="--", label="Initial Diameter")
			ax.legend()

		formatted_name = qoi_name.replace("_", " ").capitalize()
		ax.set_ylabel(formatted_name, fontsize=12)
		ax.set_xlabel("Time (days)", fontsize=12)
		ax.set_title(f"Evolution of {formatted_name}", fontsize=14, fontweight="bold")
		ax.grid(True, linestyle="--", alpha=0.6)

		fig.tight_layout()

		output_img = _images_dir / f"{stem_name}_qoi_{qoi_name}.png"
		fig.savefig(str(output_img), dpi=300, bbox_inches="tight")
		plt.close(fig)

		logging.getLogger(__name__).info(f"Plot saved to: {output_img}")


if __name__ == "__main__":
	io.configure_logging(rank)
	user_inputs = UserInputs()
	sim_success = main(user_inputs)
	io.exit_now(0 if sim_success else 1)
