# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #


r"""Cell continuity alone: diffusion, haptotaxis up a collagen gradient and saturated proliferation.

Cylinder of radius :math:`R` and height :math:`h`, no mechanics (:math:`\mathbf u = \mathbf 0`), no cell flux on the
boundary. Fixed collagen fraction :math:`\Phi_s(z) = 0.01 + 0.04\,(h - z)/h`; initial Gaussian cell blob at mid-height:

.. image:: /_static/resources/cell_continuity_bcs.svg
	:alt: Cylinder section with a collagen gradient denser at the bottom and a Gaussian cell blob at the centre
	:width: 70%
	:align: center

.. math::
	R_c = \int_{\Omega_0} \frac{\Phi_c - \Phi_c^n}{\Delta t}\,\delta\Phi_c
	- (\mathbf Q_{diff} + s\,\mathbf Q_{hapt}) \cdot \nabla\delta\Phi_c
	- r\, s\, \Phi_c\, \delta\Phi_c \,\mathrm dV = 0,
	\qquad s = 1 - \frac{\Phi_c}{\Phi_{c,max}}

with :math:`\mathbf Q_{diff} = -D \nabla\Phi_c` and :math:`\mathbf Q_{hapt} = h_c\, \Phi_c \nabla(\Phi_s \rho_s)`
(:math:`\mathbf F = \mathbf I`).
"""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import dolfin
import dolfin_mech

from fenicsoft import integration, io, operators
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
	r"""Inputs of the demo (time in days).

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the outputs.
	    stem_mesh_name: Base name of the mesh files.
	    regenerate_mesh: Regenerate the mesh even if it exists.
	    radius: :math:`R`.
	    height: :math:`h`.
	    mesh_min_divisor: :math:`n_{min}`, minimal mesh size :math:`R / n_{min}`.
	    mesh_max_divisor: :math:`n_{max}`, maximal mesh size :math:`R / n_{max}`.
	    loc_bc: Centre :math:`(x_0, y_0)` of the blob (its :math:`z` is :math:`h/2`).
	    steps: Time steps.
	    v_ci: Volume of one cell (unused).
	    hapt_coeff: :math:`h_c`.
	    diff_coeff: :math:`D`.
	    prol_coeff: :math:`r`.
	    rho_s: :math:`\rho_s`.
	    phi_c_init: Blob amplitude :math:`A`.
	    phi_c_max: :math:`\Phi_{c,max}`.
	    quadrature_degree: Quadrature degree.
	    n_iter_max: Maximal Newton iterations.
	    cell_fraction_family: Element family of :math:`\Phi_c`.
	    cell_fraction_name: Name of :math:`\Phi_c`.
	    cell_fraction_degree: Degree of :math:`\Phi_c`.
	    dummy_displacement_family: Element family of the zero displacement (kinematics).
	    dummy_displacement_name: Name of the zero displacement.
	    dummy_displacement_degree: Degree of the zero displacement.
	    sol_tol: Newton tolerance on :math:`\Phi_c`.
	    time_integrator_param: Adaptive time-stepping parameters.
	"""

	project_prefix: Path = Path("./outputs_cells_playground")
	stem_name: str = "haptotaxis_test"
	stem_mesh_name: str = "cylinder_mesh"
	regenerate_mesh: bool = True

	radius: float = 3e-3
	height: float = 1.5e-3
	mesh_min_divisor: float = 15.0
	mesh_max_divisor: float = 15.0
	loc_bc: tuple[float, float, float] = (0.0, 0.0, 0.0)

	# Simulation parameters (1 single 30-day step for clear observation)
	steps: Sequence[integration.Step] = field(
		default_factory=lambda: [
			integration.Step(duration=30.0, init_dt=0.1, min_dt=0.01),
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

	@property
	def min_char_length(self) -> float:
		r"""Minimal mesh size :math:`R / n_{min}`."""
		return self.radius / self.mesh_min_divisor

	@property
	def max_char_length(self) -> float:
		r"""Maximal mesh size :math:`R / n_{max}`."""
		return self.radius / self.mesh_max_divisor


# =====================================================================
# 3. MAIN ROUTINE
# =====================================================================
def main(user_inputs: UserInputs = UserInputs()) -> bool:
	r"""Run the demo: mesh, fields, :math:`R_c`, solve.

	Args:
	    user_inputs: Inputs.

	Returns:
	    True if the time integration completed.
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

	integration.add_steps(problem, user_inputs.steps)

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
	io.exit_now(0 if main(UserInputs()) else 1)
