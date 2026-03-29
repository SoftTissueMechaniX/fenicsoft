"""Demo about a cube following the HGO material law being pressed."""

from pathlib import Path

import dolfin
import dolfin_mech

import rosaly_hydrogels
from rosaly_hydrogels.mesh_geometries import BoxGeometry, BoxMarker, BoxMeshGenerator, GmshKeys, MeshOptions


def main():
	"""Main function."""
	geometry = BoxGeometry(
		length=1.0,
		width=1.0,
		height=1.0,
	)

	mesh_options = MeshOptions(
		min_size=0.05,
		max_size=0.10,
		extra_opts={
			GmshKeys.OPTIMIZE_NETGEN: 1,
		},
	)

	simulation_paths = rosaly_hydrogels.io.configure_environment(Path("./outputs"), "box")

	mesh_stem_name = "cornea_mesh"

	with BoxMeshGenerator(geometry, mesh_options, simulation_paths.mesh_folder) as generator:
		msh_file = generator.generate(mesh_stem_name)

	rosaly_hydrogels.io.convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, points = rosaly_hydrogels.io.load_mesh_data(
		simulation_paths.mesh_folder / mesh_stem_name
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.displacement_subsol = problem.add_vector_subsol(name="U", family="CG", degree=2)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(4)
	problem.set_foi_finite_elements_DG(0)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)
	problem.add_foi(expr=problem.kinematics.F, fs=problem.mfoi_fs, name="F")
	problem.add_foi(expr=problem.kinematics.J, fs=problem.sfoi_fs, name="J")
	problem.add_foi(expr=problem.kinematics.C, fs=problem.mfoi_fs, name="C")
	problem.add_foi(expr=problem.kinematics.E, fs=problem.mfoi_fs, name="E")

	k_1 = dolfin.Constant(2.0)
	k_2 = dolfin.Constant(0.5)
	kappa = dolfin.Constant(1.0e3)

	iso_params = rosaly_hydrogels.materials.exponential.IsotropicExponentialParameters(k1=k_1, k2=k_2)
	mat_iso = rosaly_hydrogels.materials.exponential.IsotropicExponential(
		kinematics=problem.kinematics, parameters=iso_params, name="matrix"
	)

	vol_params = rosaly_hydrogels.materials.volumetric.VolumetricPenaltyParameters(kappa=kappa)
	mat_vol = rosaly_hydrogels.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="volumetric_penalty"
	)

	hgo_material = mat_iso + mat_vol

	problem.add_operator(
		rosaly_hydrogels.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=hgo_material,
			measure=problem.dV,
		)
	)

	step = problem.add_step(
		Deltat=10.0,
		dt_ini=1.0,
	)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=BoxMarker.BOTTOM,
		val=[0.0, 0.0, 0.0],
	)

	pressure_operator = problem.add_surface_pressure_loading_operator(
		measure=problem.dS(int(BoxMarker.TOP)),
		P_ini=0.0,
		P_fin=1.0,
		k_step=step,
	)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)

	problem.add_qoi(
		name="apex_displacement",
		expr=problem.displacement_subsol.subfunc[2],
		point=[0, 0, 1.0],
		update_type="direct",
	)

	problem.add_qoi(
		name="internal_pressure",
		expr=pressure_operator.tv_P.val,
		update_type="direct",
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters={
				"sol_tol": [1e-6],
				"n_iter_max": 32,
			},
		),
		parameters={
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 1.5,
			"decel_coeff": 1.5,
		},
		print_sta=str(simulation_paths.outputs_base_name),  # type:ignore
		write_qois=str(simulation_paths.results_base_name),  # type:ignore
		write_sol=str(simulation_paths.results_base_name),  # type:ignore
	)

	assert integrator.integrate(), "Error: Integrator failed! Aborting!"


if __name__ == "__main__":
	main()
