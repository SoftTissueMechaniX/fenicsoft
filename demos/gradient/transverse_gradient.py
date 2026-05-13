r"""Demo about defining a gradient of values between two faces of a complex geometry (here cornea).

This demo sets a gradient (ie: values continuously distibutes between 0 and 1) between the faces (resp. bottom and top)
of the cornea.

The three types of gradients outputed are:

Linear

.. image:: /_static/resources/cornea_gradient_linear.png
	:align: center
	:alt: Cut of the cornea geometry with a linear gradient
	:width: 600px

We use dolfin_mech to solve the following equation

.. math::
	\Delta g_{\text{linear}} = 0

Square

.. image:: /_static/resources/cornea_gradient_square.png
	:align: center
	:alt: Cut of the cornea geometry with a square gradient
	:width: 600px

We compute this field from the formula

.. math::
	g_{\text{square}} = g_{\text{linear}}^2

Exponential.

.. image:: /_static/resources/conrea_gradient_exponential.png
	:align: center
	:alt: Cut of the cornea geometry with a exponential gradient
	:width: 600px

We compute this field from the formula

.. math::
	g_{\text{exp}} = \frac{\exp\left(g_{\text{linear}}\right) - 1}{\exp(0) - 1}
"""

from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech

import rosaly_hydrogels
from rosaly_hydrogels.mesh_geometries import (
	Bicone,
	CorneaGeometry,
	CorneaMarker,
	CorneaMeshGenerator,
	GmshKeys,
	MeshOptions,
)


def normalised_function(x: Any, f: Any):
	r"""Returns the value of a function between 0 and 1 interpolated between 0 and 1.

	.. math::
		f_{norm}(x) = \frac{f(x) - f(0)}{f(1) - f(0)}
	"""
	return (f(x) - f(0)) / (f(1) - f(0))


def main():
	"""Main function."""
	geometry = CorneaGeometry(
		bicone_bot=Bicone(6.5, 5.8, -0.85, -0.65),
		bicone_top=Bicone(7.5, 6.8, -0.7, -0.9),
		a0=11 / 2,
		b0=5,
		a1=11.85 / 2,
		b1=5.25,
		spacing=0.581,
	)

	mesh_options = MeshOptions(
		min_size=0.20,
		max_size=0.25,
		extra_opts={
			GmshKeys.OPTIMIZE_NETGEN: 1,  # Legacy format
		},
	)

	simulation_paths = rosaly_hydrogels.io.configure_environment(Path("outputs"), "cornea")

	mesh_stem_name = "cornea_mesh"

	with CorneaMeshGenerator(geometry, mesh_options, simulation_paths.mesh_folder) as generator:
		msh_file = generator.generate(mesh_stem_name)

	rosaly_hydrogels.io.convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, points = rosaly_hydrogels.io.load_mesh_data(
		simulation_paths.mesh_folder / mesh_stem_name
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.gradient_subsol = problem.add_scalar_subsol(name="LinearGradient", family="CG", degree=2)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(None)
	problem.set_foi_finite_elements_DG(0)
	problem.set_foi_function_spaces()

	problem.add_step(
		Deltat=1.0,
		dt_ini=1.0,
	)

	problem.add_operator(
		rosaly_hydrogels.operators.DarcyGradient(
			function=problem.gradient_subsol.subfunc,
			test=problem.gradient_subsol.dsubtest,
			conductivity=dolfin.Identity(3),
			dx=problem.dV,
		)
	)

	problem.add_constraint(
		V=problem.gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.TOP,
		val=1.0,
	)

	problem.add_constraint(
		V=problem.gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.BOTTOM,
		val=0.0,
	)

	# Square gradient
	problem.add_foi(
		expr=problem.gradient_subsol.subfunc**2,
		fs=problem.sol_fs,
		name="SquareGradient",
	)

	# Exponential Gradient.
	problem.add_foi(
		expr=normalised_function(problem.gradient_subsol.subfunc, dolfin.exp),
		fs=problem.sol_fs,
		name="ExponentialGradient",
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
			"accel_coeff": 2.0,
			"decel_coeff": 2.0,
		},
		print_sta=str(simulation_paths.outputs_base_name),  # type:ignore
		write_qois=str(simulation_paths.results_base_name),  # type:ignore
		write_sol=str(simulation_paths.results_base_name),  # type:ignore
	)

	integrator.integrate()


if __name__ == "__main__":
	main()
