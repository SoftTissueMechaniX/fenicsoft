r"""Playground to test the Hill-type Anisotropic Active Stress model.

This module simulates the active contraction of a 1x1x1 unit cube to validate
various fiber orientation generation methods and the macroscopic Hill-type
active stress response.

Problem Description
-------------------
The simulation domain is a 3D cube constrained by zero-displacement boundary
conditions on two opposing faces (Left: :math:`x=0` and Right: :math:`x=1`).
As the active tension increases, the cube deforms anisotropically (e.g.,
shearing or twisting), dictated solely by the prescribed fiber orientation.

Constitutive Model
------------------
The material is defined as a passive hyperelastic matrix (Neo-Hookean + Volumetric
penalty) embedded with active muscle cells. The active contribution to the Second
Piola-Kirchhoff stress tensor is based on a Hill-type formulation:

.. math::
    \mathbf{S}_{act} = \frac{\phi_{c,ref}}{J} \, p_{act}(t) \, f_{FL}(\lambda_c) \, (\mathbf{f}_0 \otimes \mathbf{f}_0)

where :math:`\mathbf{f}_0` is the normalized fiber direction field,
:math:`p_{act}(t)` is the activation function, and :math:`f_{FL}` is the
Force-Length relationship evaluated dynamically from the fiber stretch.
Please refer to the documentation of `fenicsoft.materials.cell.active.aniso.law`.

Loading Protocol
----------------
The temporal activation factor :math:`p_{act}(t)` is driven in two sequential steps:

1. **Ramp Phase (t = 0.0 to 0.3):** Active tension increases linearly from 0.0 to 0.75.
2. **Sinusoidal Phase (t = 0.3 to 12.3):** Activation oscillates around 0.75 with an
   amplitude of 0.25 (fluctuating between 0.50 and 1.0) to simulate cyclic
   muscle twitching behavior.

Fiber Orientations (CLI Arguments)
----------------------------------
The script accepts a command-line argument ``--orientation`` to test different
factory methods for generating the structural fiber direction :math:`\mathbf{f}_0`:

* ``spherical``: Evaluated from constant polar and azimuthal angles (90°, 45°).
* ``direction``: Evaluated from Cartesian direction angles (45°, 45°, 90°).
* ``random``: A spatially varying uniform random field per element.
* ``dispersed``: A base spherical vector with a 30-degree uniform conical dispersion.
* ``vector``: A direct raw spatial vector input (automatically normalized via UFL).

Examples:
	Execute the simulation via MPI, passing the desired orientation method:

	.. code-block:: bash

		mpirun -n 6 python3 playground_hill_type.py --orientation spherical
		mpirun -n 6 python3 playground_hill_type.py --orientation direction
		mpirun -n 6 python3 playground_hill_type.py --orientation random
		mpirun -n 6 python3 playground_hill_type.py --orientation dispersed
		mpirun -n 6 python3 playground_hill_type.py --orientation vector

"""

import argparse
import math
import time
from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

# Import the new functional module
from fenicsoft.materials import fiber_orientation
from fenicsoft.materials.cell.active.aniso.law import ActivePowerConfig
from fenicsoft.materials.cell.active.aniso.law import Constitutive as ActiveMaterial
from fenicsoft.materials.cell.active.aniso.law import Parameters as ActiveParams
from fenicsoft.materials.iso.neo_hooke import Constitutive as NeoHookeMaterial
from fenicsoft.materials.iso.neo_hooke import Parameters as NeoHookeParams
from fenicsoft.materials.volumetric import QuadraticVolumetricPenalty, VolumetricPenaltyParameters
from fenicsoft.operators.hyper_elasticity.pk1 import HyperElasticity

# speed up attempt
# dolfin.parameters["form_compiler"]["optimize"] = True
# dolfin.parameters["form_compiler"]["cpp_optimize"] = True
# dolfin.parameters["form_compiler"]["cpp_optimize_flags"] = "-O3 -ffast-math"


def main():
	"""Main script of a playground to test Hill type active branch."""
	# --- 1. Command Line Arguments for Testing ---
	parser = argparse.ArgumentParser(description="Test Anisotropic Active Stress with various fiber orientations.")
	parser.add_argument(
		"--orientation",
		type=str,
		choices=["spherical", "direction", "random", "dispersed", "vector"],
		default="spherical",
		help="Choose the fiber orientation generation method to test.",
	)
	args = parser.parse_args()

	print(f"Initializing simulation with '{args.orientation}' fiber orientation...")

	mesh = dolfin.UnitCubeMesh(20, 20, 20)

	left_boundary = dolfin.CompiledSubDomain("near(x[0], 0.0)")
	right_boundary = dolfin.CompiledSubDomain("near(x[0], 1.0)")
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
	left_boundary.mark(boundaries_mf, 1)
	right_boundary.mark(boundaries_mf, 2)

	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(boundaries=boundaries_mf)

	problem.displacement_subsol = problem.add_vector_subsol(name="displacement", family="CG", degree=1)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old)
	problem.set_quadrature_degree(quadrature_degree=2)

	problem.add_step(Deltat=0.3, dt_ini=0.1, dt_min=0.01)
	problem.add_step(Deltat=12.0, dt_ini=0.05, dt_min=0.01)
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
	# Active Material (Cells / Fibers) - ORIENTATION TESTING
	# ----------------------------------------------------------------- #
	if args.orientation == "spherical":
		# Orient fibers at 45 degrees in the XY plane.
		f0 = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)

	elif args.orientation == "direction":
		# Equivalent orientation using Cartesian axis angles
		f0 = fiber_orientation.from_direction_angles(alpha=45.0, beta=45.0, gamma=90.0)

	elif args.orientation == "random":
		# Purely random spatial field
		f0 = fiber_orientation.from_random_field(mesh, seed=42)

	elif args.orientation == "dispersed":
		# Base direction of 45 deg, but with a 30 degree uniform conical dispersion
		base_f0 = fiber_orientation.from_spherical_angles(polar_angle=90.0, azimuth_angle=45.0)
		f0 = fiber_orientation.from_dispersed_direction(mean_direction=base_f0, mesh=mesh, max_angle=30.0, seed=42)

	elif args.orientation == "vector":
		# Direct raw vector input (e.g., a diagonal fiber in the XY plane)
		# The factory method will automatically normalize this to a unit vector
		f0 = fiber_orientation.from_vector((1.0, 1.0, 0.0))

	else:
		# This satisfies the linter by proving all branches return or assign f0
		raise ValueError(f"Unknown orientation method: {args.orientation}")

	phi_c = dolfin.Constant(0.2)  # 20% cell volume fraction

	# Activation goes from 0 to 0.75 (0% to 750%) during step 0
	# Activation then makes a sinus around this value with amplitude 25%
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

	material = active_mat + passive_mat

	for step in [0, 1]:
		op_hyper_el = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=step,
		)

		problem.add_operator(op_hyper_el, k_step=step)

		# Clamp the left face
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=1,
			val=[0.0, 0.0, 0.0],
			k_step=step,
		)

		# Clamp the right face
		problem.add_constraint(
			V=problem.displacement_subsol.fs,
			sub_domains=boundaries_mf,
			sub_domain_id=2,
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
		name="disp_y_top_face",
		expr=problem.displacement_subsol.subfunc[1],
		point=[0.5, 1.0, 0.5],
		update_type="direct",
	)

	set_fois_active_fibers(
		problem,
		0,
		material,
	)

	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem, parameters={"sol_tol": [1e-6, 1e-6], "n_iter_max": 15}, write_iter=False
	)

	# Dynamic output directory based on chosen test
	output_dir = Path(f"active_cube_results_{args.orientation}")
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

	print(f"Starting active contraction simulation ({args.orientation})...")
	start_time = time.perf_counter()
	integrator.integrate()
	integrator.close()
	end_time = time.perf_counter()
	elapsed_time = end_time - start_time
	print("Simulation finished!")
	print(f"--> Total integration time: {elapsed_time:.3f} seconds")
	print(f"Simulation finished! Open {output_dir}/cube.xdmf in ParaView.")


def set_fois_active_fibers(
	problem: dolfin_mech.problems.Problem,
	foi_degree: int,
	material: Any,
) -> dolfin_mech.problems.Problem:
	"""FOIs for Anisotropic Active Stress analysis."""
	# Initialize the DG function spaces for the FOIs
	problem.set_foi_finite_elements_DG(degree=foi_degree)
	problem.set_foi_function_spaces()

	# Total Cauchy Stress (Passive + Active)
	sigma_total = material.cauchy
	problem.add_foi(name="cauchy_stress_total", expr=sigma_total, fs=problem.mfoi_fs, update_type="project")

	# Green-Lagrange Strain
	strain_gl = problem.kinematics.E
	problem.add_foi(name="green_lagrange_strain", expr=strain_gl, fs=problem.mfoi_fs, update_type="project")

	# Current Fiber Direction (Push-forward of f0)
	active_mat = next((m for m in material.components if "fibers" in m.name), None)

	if active_mat:
		f_tensor = problem.kinematics.F

		# NOTE: Removed .expr here because f0 is now directly a UflExpr
		f_current = f_tensor * active_mat._parameters.f0

		# Normalize to keep it a pure directional unit vector
		f_current_norm = f_current / dolfin.sqrt(dolfin.inner(f_current, f_current))

		problem.add_foi(
			name="current_fibers",
			expr=f_current_norm,
			fs=problem.vfoi_fs,
			update_type="project",
		)

	return problem


if __name__ == "__main__":
	main()
