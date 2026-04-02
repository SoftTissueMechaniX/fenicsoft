"""Playground to test the Hill-type Anisotropic Active Stress model.

This script simulates a 1x1x1 cube clamped on one side.
Muscle fibers are oriented at a specific angle. As the active tension
increases from 0 to 1, the cube will deform anisotropically (shearing/twisting).
"""

import math
from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.materials import FiberOrientationVector
from rosaly_hydrogels.materials.cell.active.aniso.law import ActivePowerConfig
from rosaly_hydrogels.materials.cell.active.aniso.law import Constitutive as ActiveMaterial
from rosaly_hydrogels.materials.cell.active.aniso.law import Parameters as ActiveParams
from rosaly_hydrogels.materials.iso.neo_hooke import Constitutive as NeoHookeMaterial
from rosaly_hydrogels.materials.iso.neo_hooke import Parameters as NeoHookeParams
from rosaly_hydrogels.materials.volumetric import QuadraticVolumetricPenalty, VolumetricPenaltyParameters
from rosaly_hydrogels.operators.hyper_elasticity.pk1 import HyperElasticity

# speed up
dolfin.parameters["form_compiler"]["optimize"] = True
dolfin.parameters["form_compiler"]["cpp_optimize"] = True
dolfin.parameters["form_compiler"]["cpp_optimize_flags"] = "-O3 -ffast-math"


def main():
	"""Main script of a playground to test Hill type active branch."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)

	left_boundary = dolfin.CompiledSubDomain("near(x[0], 0.0)")
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
	left_boundary.mark(boundaries_mf, 1)

	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(boundaries=boundaries_mf)

	problem.displacement_subsol = problem.add_vector_subsol(name="displacement", family="CG", degree=2)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)

	problem.add_step(Deltat=1.0, dt_ini=0.1, dt_min=0.01)
	problem.add_step(Deltat=5.0, dt_ini=0.1, dt_min=0.01)
	sim_step = problem.steps

	young = 10.0
	nu = 0.3
	mu = young / (2.0 * (1.0 + nu))

	passive_params = NeoHookeParams.from_shear_modulus(mu=mu)
	vol_params = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=nu)

	passive_mat = NeoHookeMaterial(problem.kinematics, passive_params, name="matrix") + QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="hydrogel_volumetric"
	)

	# ----------------------------------------------------------------- #
	# Active Material (Cells / Fibers)
	# ----------------------------------------------------------------- #
	# orient fibers at 45 degrees in the XY plane.
	# This will create a pronounced shear effect when they contract
	f0 = FiberOrientationVector.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)

	phi_c = dolfin.Constant(0.2)  # 20% cell volume fraction

	# Activation goes from 0 to 0.75 (0% to 750%) during step 0
	# Activation then makes a sinus arount this value with amplitude 25%
	def variation(t: float) -> float:
		freq = 1.0
		return 0.75 + 0.25 * math.sin(2.0 * math.pi * freq * (t - problem.steps[1].t_ini))

	alpha_t = [
		ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=0.75),
		ActivePowerConfig.function(k_step=1, func=variation),
	]

	active_params = ActiveParams(
		phi_c=phi_c,
		f0=f0,
		f_max=50.0,
		activation_configs=alpha_t,
		simulation_steps=sim_step,
		use_force_length=True,
		lmbda_opt=1.05,
		W=0.3,
	)
	active_mat = ActiveMaterial(problem.kinematics, active_params, name="fibers")

	for step in [0, 1]:
		op_passive = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=passive_mat,
			measure=problem.dV,
			k_step=step,
		)

		op_active = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=active_mat,
			measure=problem.dV,
			k_step=step,
		)

		problem.add_operator(op_passive, k_step=step)
		problem.add_operator(op_active, k_step=step)

		# Clamp the left face
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=1,
			val=[0.0, 0.0, 0.0],
			k_step=step,
		)

	def get_p_active(_: Any) -> float:
		return active_mat.current_activation

	problem.add_qoi(
		name="active_power",
		expr=get_p_active,
		point=[0.5, 0.5, 0.5],
		update_type="direct",
	)

	problem.add_qoi(
		name="disp_y_top_corner",
		expr=problem.displacement_subsol.subfunc[1],
		point=[1.0, 1.0, 1.0],
		update_type="direct",
	)

	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem, parameters={"sol_tol": [1e-6, 1e-6], "n_iter_max": 15}, write_iter=False
	)

	output_dir = Path("active_cube_results")
	output_dir.mkdir(exist_ok=True)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters={
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		},
		print_out=str(output_dir / "cube"),  # type: ignore
		print_sta=str(output_dir / "cube"),  # type: ignore
		write_qois=str(output_dir / "cube") + "-qois",  # type: ignore
		write_sol=str(output_dir / "cube"),  # type: ignore
	)

	print("Starting active contraction simulation...")
	integrator.integrate()
	integrator.close()
	print(f"Simulation finished! Open {output_dir}/cube.xdmf in ParaView.")


if __name__ == "__main__":
	main()
