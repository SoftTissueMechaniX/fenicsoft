r"""Cube with an isotropic HGO matrix, clamped at its bottom and pressed on its top.

Cube :math:`[0, L] \times [0, W] \times [0, H]`; follower pressure :math:`P` on TOP, ramped from
:math:`P_{ini}` to :math:`P_{fin}` in one step:

.. image:: /_static/resources/cube_hgo_bcs.svg
	:alt: Cube clamped on its bottom face, pressure on its top face, u_z probed at (0, 0, H)
	:width: 70%
	:align: center

.. math::
	\Psi = \frac{k_1}{2 k_2}\Big(e^{k_2 (\bar I_1 - 3)} - 1\Big) + \frac{\kappa}{2} (J - 1)^2, \qquad
	R_u = \int_{\Omega_0} \mathbf P : \nabla\delta\mathbf u \,\mathrm dV - W_{ext}(P, \delta\mathbf u) = 0

QOIs: ``top_corner_uz`` :math:`u_z(0, 0, H)` and ``top_pressure`` :math:`P`.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft.mesh_geometries import BoxGeometry, BoxMarker, BoxMeshGenerator, GmshKeys, MeshOptions


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Inputs of the demo.

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the outputs.
	    stem_mesh_name: Base name of the mesh files.
	    length: :math:`L`.
	    width: :math:`W`.
	    height: :math:`H`.
	    mesh_min_size: Minimal mesh size.
	    mesh_max_size: Maximal mesh size.
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    displacement_degree: Degree of :math:`\mathbf u`.
	    foi_degree: Degree of the output fields.
	    quadrature_degree: Quadrature degree.
	    k1: :math:`k_1`.
	    k2: :math:`k_2`.
	    kappa: :math:`\kappa`.
	    step: Loading step (duration, time increments).
	    bc_bottom_val: :math:`\mathbf u` on BOTTOM.
	    pressure_ini: :math:`P_{ini}`.
	    pressure_fin: :math:`P_{fin}`.
	    solver_parameters: ``dolfin_mech`` solver parameters.
	    integrator_parameters: ``dolfin_mech`` integrator parameters.
	"""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "cube_hgo"
	stem_mesh_name: str = "cube_mesh"

	length: float = 1.0
	width: float = 1.0
	height: float = 1.0
	mesh_min_size: float = 0.05
	mesh_max_size: float = 0.10

	displacement_family: str = "CG"
	displacement_name: str = "U"
	displacement_degree: int = 2
	foi_degree: int = 0
	quadrature_degree: int = 4

	k1: float = 2.0
	k2: float = 0.5
	kappa: float = 1.0e3

	step: fenicsoft.integration.Step = fenicsoft.integration.Step(duration=10.0, init_dt=1.0, min_dt=1.0)
	bc_bottom_val: Tuple[float, float, float] = (0.0, 0.0, 0.0)
	pressure_ini: float = 0.0
	pressure_fin: float = 1.0

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6],
			"n_iter_max": 32,
		}
	)

	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 1.5,
			"decel_coeff": 1.5,
		}
	)

	@property
	def qoi_point(self) -> Tuple[float, float, float]:
		r"""Probe of :math:`u_z`: top corner :math:`(0, 0, H)`, follows ``height``."""
		return (0.0, 0.0, self.height)


def main():
	r"""Run the demo: mesh, problem, solve."""
	user_inputs = UserInputs()

	geometry = BoxGeometry(
		length=user_inputs.length,
		width=user_inputs.width,
		height=user_inputs.height,
	)

	mesh_options = MeshOptions(
		min_size=user_inputs.mesh_min_size,
		max_size=user_inputs.mesh_max_size,
		extra_opts={
			GmshKeys.OPTIMIZE_NETGEN: 1,
		},
	)

	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)

	with BoxMeshGenerator(geometry, mesh_options, simulation_paths.mesh_folder) as generator:
		msh_file = generator.generate(user_inputs.stem_mesh_name)

	fenicsoft.io.convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)
	problem.add_foi(expr=problem.kinematics.F, fs=problem.mfoi_fs, name="F")
	problem.add_foi(expr=problem.kinematics.J, fs=problem.sfoi_fs, name="J")
	problem.add_foi(expr=problem.kinematics.C, fs=problem.mfoi_fs, name="C")
	problem.add_foi(expr=problem.kinematics.E, fs=problem.mfoi_fs, name="E")

	k_1 = dolfin.Constant(user_inputs.k1)
	k_2 = dolfin.Constant(user_inputs.k2)
	kappa = dolfin.Constant(user_inputs.kappa)

	iso_params = fenicsoft.materials.iso.exponential.Parameters(k1=k_1, k2=k_2)
	mat_iso = fenicsoft.materials.iso.exponential.Constitutive(
		kinematics=problem.kinematics, parameters=iso_params, name="matrix"
	)

	vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=kappa)
	mat_vol = fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="volumetric_penalty"
	)

	hgo_material = mat_iso + mat_vol

	problem.add_operator(
		fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=hgo_material,
			measure=problem.dV,
		)
	)

	step = fenicsoft.integration.add_step(problem, user_inputs.step)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=BoxMarker.BOTTOM,
		val=list(user_inputs.bc_bottom_val),
	)

	pressure_operator = problem.add_surface_pressure_loading_operator(
		measure=problem.dS(int(BoxMarker.TOP)),
		P_ini=user_inputs.pressure_ini,
		P_fin=user_inputs.pressure_fin,
		k_step=step,
	)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)

	problem.add_qoi(
		name="top_corner_uz",
		expr=problem.displacement_subsol.subfunc[2],
		point=list(user_inputs.qoi_point),
		update_type="direct",
	)

	problem.add_qoi(
		name="top_pressure",
		expr=pressure_operator.tv_P.val,
		update_type="direct",
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters=user_inputs.solver_parameters,
		),
		parameters=user_inputs.integrator_parameters,
		print_sta=str(simulation_paths.outputs_base_name),  # type:ignore
		write_qois=str(simulation_paths.results_base_name),  # type:ignore
		write_sol=str(simulation_paths.results_base_name),  # type:ignore
	)

	try:
		success = integrator.integrate()
	finally:
		integrator.close()  # flush and release the results XDMF/HDF5 and the .dat files
	assert success, "Error: Integrator failed! Aborting!"


if __name__ == "__main__":
	main()
	fenicsoft.io.exit_now(0)
