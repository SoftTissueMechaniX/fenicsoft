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

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft.mesh_geometries import (
	Bicone,
	CorneaGeometry,
	CorneaMarker,
	CorneaMeshGenerator,
	GmshKeys,
	MeshOptions,
)


@dataclass(slots=True, frozen=True)
class UserInputs:
	"""Configuration parameters for the transverse gradient demo.

	Attributes:
		project_prefix (Path): Root directory for simulation outputs.
		stem_name (str): Base filename for output files.
		stem_mesh_name (str): Base name for the generated mesh files.

		geometry (CorneaGeometry): Geometry values for the cornea.
		mesh_min_size (float): Minimum element size for the mesh.
		mesh_max_size (float): Maximum element size for the mesh.

		gradient_family (str): Finite element family (e.g. "CG", "DG") for the gradient subsol.
		gradient_name (str): Name given to the gradient subsol.
		gradient_degree (int): Polynomial degree for the gradient subsol.
		foi_degree (int): Polynomial degree for the fields of interests (foi).
		square_gradient_name (str): Name given to the squared-gradient FOI.
		exponential_gradient_name (str): Name given to the exponential-gradient FOI.

		nb_steps (float): Number of substeps (Deltat) for the single loading step.
		dt_ini (float): Initial pseudo-time increment for the loading step.
		top_val (float): Prescribed gradient value on the top boundary.
		bottom_val (float): Prescribed gradient value on the bottom boundary.

		solver_parameters (Dict[str, Any]): dolfin_mech solver parameters.
		integrator_parameters (Dict[str, Any]): dolfin_mech integrator parameters.
	"""

	project_prefix: Path = Path("outputs")
	stem_name: str = "cornea"
	stem_mesh_name: str = "cornea_mesh"

	geometry: CorneaGeometry = field(
		default_factory=lambda: CorneaGeometry(
			bicone_bot=Bicone(6.5, 5.8, -0.85, -0.65),
			bicone_top=Bicone(7.5, 6.8, -0.7, -0.9),
			a0=11 / 2,
			b0=5,
			a1=11.85 / 2,
			b1=5.25,
			spacing=0.581,
		)
	)
	mesh_min_size: float = 0.20
	mesh_max_size: float = 0.25

	gradient_family: str = "CG"
	gradient_name: str = "LinearGradient"
	gradient_degree: int = 2
	foi_degree: int = 0
	square_gradient_name: str = "SquareGradient"
	exponential_gradient_name: str = "ExponentialGradient"

	nb_steps: float = 1.0
	dt_ini: float = 1.0
	top_val: float = 1.0
	bottom_val: float = 0.0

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
			"accel_coeff": 2.0,
			"decel_coeff": 2.0,
		}
	)


def normalised_function(x: Any, f: Any):
	r"""Returns the value of a function between 0 and 1 interpolated between 0 and 1.

	.. math::
		f_{norm}(x) = \frac{f(x) - f(0)}{f(1) - f(0)}
	"""
	return (f(x) - f(0)) / (f(1) - f(0))


def main():
	"""Main function."""
	user_inputs = UserInputs()

	mesh_options = MeshOptions(
		min_size=user_inputs.mesh_min_size,
		max_size=user_inputs.mesh_max_size,
		extra_opts={
			GmshKeys.OPTIMIZE_NETGEN: 1,  # Legacy format
		},
	)

	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)

	with CorneaMeshGenerator(user_inputs.geometry, mesh_options, simulation_paths.mesh_folder) as generator:
		msh_file = generator.generate(user_inputs.stem_mesh_name)

	fenicsoft.io.convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.gradient_subsol = problem.add_scalar_subsol(
		name=user_inputs.gradient_name, family=user_inputs.gradient_family, degree=user_inputs.gradient_degree
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(None)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.add_step(
		Deltat=user_inputs.nb_steps,
		dt_ini=user_inputs.dt_ini,
	)

	problem.add_operator(
		fenicsoft.operators.DarcyGradient(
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
		val=user_inputs.top_val,
	)

	problem.add_constraint(
		V=problem.gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.BOTTOM,
		val=user_inputs.bottom_val,
	)

	# Square gradient
	problem.add_foi(
		expr=problem.gradient_subsol.subfunc**2,
		fs=problem.sol_fs,
		name=user_inputs.square_gradient_name,
	)

	# Exponential Gradient.
	problem.add_foi(
		expr=normalised_function(problem.gradient_subsol.subfunc, dolfin.exp),
		fs=problem.sol_fs,
		name=user_inputs.exponential_gradient_name,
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

	integrator.integrate()


if __name__ == "__main__":
	main()
