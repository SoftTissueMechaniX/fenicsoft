# %% ----------------------------------------------------------- #
# rosaly_hydrogels Demo: Push Conea                              #
#                                                                #
# This file is supposed to be ran directly using python.         #
#                                                                #
# Alternatively, notice that is file is a jupyter notebook:      #
# https://jupytext.readthedocs.io/en/latest/formats-scripts.html #
# -------------------------------------------------------------- #


# %% -------------------------------- #
#         Importing libraries         #
# ----------------------------------- #

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import dolfin_mech
import matplotlib
import numpy
import pandas
import scipy
from matplotlib import pyplot as plt

from rosaly_hydrogels.io import convert_msh_to_xdmf, load_mesh_data
from rosaly_hydrogels.mesh_geometries import (
	Bicone,
	CorneaGeometry,
	CorneaMarker,
	CorneaMeshGenerator,
	GmshKeys,
	MeshOptions,
)

# %% -------------------------------- #
#    Configuring external elements    #
# ----------------------------------- #

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

matplotlib.use("QtAgg")

# %% -------------------------------- #
#      Generating the mesh            #
# ----------------------------------- #


def generate_mesh(geometry: CorneaGeometry, options: MeshOptions, mesh_folder: Path, mesh_filename: Path) -> None:
	"""
	Helper function to generate the cornea mesh.

	Args:
		geometry (CorneaGeometry): The cornea geometry.
		options (MeshOptions): Generation options for gmsh.
		mesh_folder (Path): Path of the folder in which the generated mesh will be contained.
		mesh_filename (Path): filename of the exported mesh file (will be contained in `mesh_folder`).
	"""

	with CorneaMeshGenerator(geometry, options, mesh_folder) as generator:
		msh_file = generator.generate(filename=mesh_filename)

	convert_msh_to_xdmf(msh_file)


# %% -------------------------------- #
#       Setting up the problem        #
# ----------------------------------- #


def initialize_problem(E: float, nu: float, filepath: str, spacing: float) -> dolfin_mech.Problem:
	"""
	Helper function to initialize the problem.

	Args:
		E (float): Young's modulus of the material.
		nu (float): Poisson's ratio of the material.
		filepath (str): path to the mesh files.
		spacing (float): z-coordinate of the initial position of the apex point of the cornea (in order to track its displacement)
	"""

	mesh, domains, boundaries, points = load_mesh_data(filepath)

	# Variables (magic numbers for now, might change later)
	displacement_degree = 2
	quadrature_degree = 4
	material_law = "SaintVenantKirchhoff"  # Name of the material law passed into `material_factory`
	step_duration = 15.0  # total step duration
	step_dt = 1.0  # substep duration
	p_fin = (1.5e-2,)  # MPa (10E3 Kg m^(-1) s^(-2)) - Target pressure (that will be reached on the last substep)

	problem = dolfin_mech.HyperelasticityProblem(
		w_incompressibility=False,
		mesh=mesh,
		domains_mf=domains,
		boundaries_mf=boundaries,
		points_mf=points,
		displacement_degree=displacement_degree,
		quadrature_degree=quadrature_degree,
		elastic_behavior={
			"model": material_law,
			"parameters": {
				"E": E,
				"nu": nu,
			},
		},
		define_facet_normals=True,
	)

	step = problem.add_step(
		Deltat=step_duration,
		dt_ini=step_dt,
	)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.WALL,
		val=[0.0, 0.0, 0.0],
	)

	pressure_operator = problem.add_surface_pressure_loading_operator(
		measure=problem.dS(int(CorneaMarker.BOTTOM)),
		P_ini=0.0,
		P_fin=p_fin,
		k_step=step,
	)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)

	problem.add_qoi(
		name="apex_displacement",
		expr=problem.displacement_subsol.subfunc[2],
		point=[0, 0, spacing],
		update_type="direct",
	)

	problem.add_qoi(
		name="internal_pressure",
		expr=pressure_operator.tv_P.val,
		update_type="direct",
	)

	return problem


# %% -------------------------------- #
#       Solving up the problem        #
# ----------------------------------- #


def run_problem(problem: dolfin_mech.Problem, out_str: str) -> None:
	"""
	Helper function to run the given problem.

	Args:
		problem (dolfin_mech.Problem): Problem to be solved.
		out_str (str): general path to the output files.
	"""

	integrator = dolfin_mech.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.NonlinearSolver(
			problem=problem,
			parameters={
				"sol_tol": [1e-6] * len(problem.subsols),
				"n_iter_max": 32,
			},
		),
		parameters={
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2.0,
			"decel_coeff": 2.0,
		},
		print_sta=out_str,
		write_qois=out_str,
		write_sol=out_str,
	)

	success = integrator.integrate()
	assert success, "Integration failed. Aborting."

	integrator.close()

	return


# %% -------------------------------- #
#         Experimental Data            #
# ----------------------------------- #


def load_experimental_data(filepath: Path):
	"""
	Helper function to load (and prepare) the experimental data

	Args:
		filepath (Path): Path to the csv file that contains the data.
	"""

	experimental_data = pandas.read_csv(filepath)

	# Scale from mmHg to MPa
	experimental_data["internal_pressure"] *= 1.33322e-4
	# Remove the Delta pressure
	experimental_data["internal_pressure"] -= experimental_data["internal_pressure"][0]

	return experimental_data


def load_simulation_data(filepath: Path):
	"""
	Helper function to load (and prepare) the simulation data

	Args:
		filepath (Path): Path to the csv file that contains the data.
	"""

	return pandas.read_csv(
		filepath,
		sep="\s+",
		skiprows=1,
		names=["t", "apex_displacement", "internal_pressure"],
	)


# %% -------------------------------- #
#         Compute the error           #
# ----------------------------------- #


def compute_error(test: Dict[str, List[float]], ref: Dict[str, List[float]]) -> float:
	"""
	Helper function to compute the error between two data sets.
	Linearly interpolates when the two points are not on the same pressure.

	Args:
		test (Dict[str, List[float]]): data to compare
		ref (Dict[str, List[float]]): data to be compared to
	"""

	res = 0

	ref_pressure = ref["internal_pressure"]
	ref_displacement = ref["apex_displacement"]

	assert len(ref_pressure) == len(ref_displacement)

	size = len(ref_pressure)

	for pressure, displacement in zip(test["internal_pressure"], test["apex_displacement"]):
		i = 0
		while i < size:
			if pressure < ref_pressure[i]:
				break
			i += 1

		if i == 0 or i == size:
			continue

		ref_p_lo = ref_pressure[i - 1]
		ref_p_hi = ref_pressure[i]

		ref_d_lo = ref_displacement[i - 1]
		ref_d_hi = ref_displacement[i]

		h = (pressure - ref_p_lo) / (ref_p_hi - ref_p_lo)

		interp_displacement = (1 - h) * ref_d_lo + h * ref_d_hi

		res += (displacement - interp_displacement) ** 2

	return numpy.sqrt(res)


def plot_results(
	simulation_data: Dict[str, List[float]],
	experimental_data: Dict[str, List[float]],
	filepath: str,
) -> None:
	"""
	Helper function to plot both experimental data and simulation results using matplotlib.

	Args:
		simulation_data (Dict[str, List[float]]): Simulation data
		experimental_data (Dict[str, List[float]]): Experimental data

	"""

	plt.plot(
		simulation_data["internal_pressure"],
		simulation_data["apex_displacement"],
		"-o",
	)

	plt.plot(
		experimental_data["internal_pressure"],
		experimental_data["apex_displacement"],
		"-o",
	)

	plt.xlabel("Surface Pressure $P$ ($MPa$)")
	plt.ylabel("Apex displacement $D$ ($mm$)")

	plt.legend(["Simulation Result", "Experimental Data"])

	plt.savefig(filepath)
	plt.clf()

	return


def run_test_push_cornea(
	# Problem Variables
	data_args: Tuple[float, float],
	# Problem constants
	filepath: str,
	spacing: float,
	out_str: str,
	experimental_data: Dict[str, List[float]],
	plot: bool,
) -> float:
	"""
	Function ran using `scipy.optimize.minimize` to find the apropriate `data_args`.


	Args:
		data_args (Tuple[float, float]): The material paramters (E, nu).
		filepath (str): Path to the mesh files.
		spacing (float): z-coordinate of the initial position of the apex point of the cornea (in order to track its displacement).
		out_str: (str): General path for the output files.
		experimental_data (Dict[str, List[float]]): Experimental data to comare the simulation results to.
		plot (bool): whether to plot the curves using matplotlib.

	Returns: the distance between the experimental data and the simulation result.
	"""

	E = data_args[0]
	nu = data_args[1]

	out_str = f"{out_str}_E_{E}_nu_{nu}"

	logger.log(logging.INFO, str(data_args))

	run_problem(initialize_problem(E, nu, filepath, spacing), out_str)

	simulation_data = load_simulation_data(Path(out_str + ".dat"))

	error = compute_error(simulation_data, experimental_data)
	logger.log(logging.INFO, "The error is: " + str(error))

	if plot:
		plot_results(simulation_data, experimental_data, out_str + ".png")

	return error


if __name__ == "__main__":
	spacing = 0.581

	generate_mesh(
		CorneaGeometry(
			bicone_bot=Bicone(6.5, 5.8, -0.85, -0.65),
			bicone_top=Bicone(7.5, 6.8, -0.7, -0.9),
			a0=11 / 2,
			b0=5,
			a1=11.85 / 2,
			b1=5.25,
			spacing=spacing,
		),
		MeshOptions(
			min_size=0.20,
			max_size=0.25,
			extra_opts={
				GmshKeys.OPTIMIZE_NETGEN: 1,  # Legacy format
			},
		),
		mesh_folder=Path("mesh"),
		mesh_filename=Path("cornea"),
	)

	res = scipy.optimize.minimize(
		run_test_push_cornea,
		# [2.2, 0.49],
		[4.52312889, 0.49],
		args=(
			"mesh/cornea",
			spacing,
			"data/push_cornea",
			load_experimental_data(Path("images/apex_vs_pressure_2.csv")),
			True,
		),
		bounds=[(0, None), (0, 0.49)],
		options={
			"maxiter": 3,
		},
	)

	print(res)
