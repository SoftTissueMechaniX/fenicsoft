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

# mesh_folder = Path("mesh")
# data_folder = Path("data")
# mesh_filename = Path("cornea")
# res_path = data_folder / "push_cornea"
# out_str = str(res_path)
# dat_filename = Path(out_str + ".dat")


# data_folder.mkdir(parents=True, exist_ok=True)


# %% -------------------------------- #
#      Generating the mesh            #
# ----------------------------------- #


def generate_mesh(geometry: CorneaGeometry, options: MeshOptions, mesh_folder: Path, mesh_filename: Path) -> None:

	with CorneaMeshGenerator(geometry, options, mesh_folder) as generator:
		msh_file = generator.generate(filename=mesh_filename)

	convert_msh_to_xdmf(msh_file)


# %% -------------------------------- #
#       Setting up the problem        #
# ----------------------------------- #


def initialize_problem(E: float, nu: float, filepath: str, spacing: float) -> dolfin_mech.Problem:

	mesh, domains, boundaries, points = load_mesh_data(filepath)

	problem = dolfin_mech.HyperelasticityProblem(
		w_incompressibility=False,
		mesh=mesh,
		domains_mf=domains,
		boundaries_mf=boundaries,
		points_mf=points,
		displacement_degree=2,
		quadrature_degree=4,
		elastic_behavior={
			"model": "SaintVenantKirchhoff",
			"parameters": {
				"E": E,
				"nu": nu,
			},
		},
		# elastic_behavior={
		# 	"model": "NeoHookean",
		# 	"parameters": {
		# 		"E": 4.5,
		# 		"nu": 0.49,
		# 	},
		# },
		define_facet_normals=True,
	)

	step = problem.add_step(
		Deltat=15.0,
		dt_ini=1.0,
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
		P_fin=1.5e-2,  # MPa (10E3 Kg m^(-1) s^(-2))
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
#         Theoretical Data            #
# ----------------------------------- #


def load_theoretical_data(filepath: Path):
	theoretical_data = pandas.read_csv(filepath)

	# Scale from mmHg to MPa
	theoretical_data["internal_pressure"] *= 1.33322e-4
	# Remove the Delta pressure
	theoretical_data["internal_pressure"] -= theoretical_data["internal_pressure"][0]

	return theoretical_data


def load_simulation_data(filepath: Path):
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
	theoretical_data: Dict[str, List[float]],
	filepath: str,
) -> None:
	plt.plot(
		simulation_data["internal_pressure"],
		simulation_data["apex_displacement"],
		"-o",
	)

	plt.plot(
		theoretical_data["internal_pressure"],
		theoretical_data["apex_displacement"],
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
	theoretical_data: Dict[str, List[float]],
	plot: bool = False,
) -> float:

	E = data_args[0]
	nu = data_args[1]

	out_str = f"{out_str}_E_{E}_nu_{nu}"

	logger.log(logging.INFO, str(data_args))

	run_problem(initialize_problem(E, nu, filepath, spacing), out_str)

	simulation_data = load_simulation_data(Path(out_str + ".dat"))

	error = compute_error(simulation_data, theoretical_data)
	logger.log(logging.INFO, "The error is: " + str(error))

	if plot:
		plot_results(simulation_data, theoretical_data, out_str + ".png")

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

	# run_test_push_cornea(
	# 	E=2.2,
	# 	nu=0.49,
	# 	filepath="mesh/cornea",
	# 	spacing=spacing,
	# 	out_str="data/push_cornea",
	# 	theoretical_data=load_theoretical_data(Path("images/apex_vs_pressure_2.csv")),
	# 	plot=True,
	# )
	#

	res = scipy.optimize.minimize(
		run_test_push_cornea,
		# [2.2, 0.49],
		[4.52312889, 0.49],
		args=(
			"mesh/cornea",
			spacing,
			"data/push_cornea",
			load_theoretical_data(Path("images/apex_vs_pressure_2.csv")),
			True,
		),
		bounds=[(0, None), (0, 0.49)],
		options={
			"maxiter": 3,
		},
	)

	print(res)
