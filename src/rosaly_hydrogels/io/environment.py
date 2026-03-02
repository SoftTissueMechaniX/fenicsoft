"""Module for managing simulation environment and path structures."""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import dolfin

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(frozen=True)
class SimulationPaths:
	"""Standardized paths for simulation input and output.

	Attributes:
		mesh_folder (Path): Path to store generated .msh and .xml meshes.
		results_folder (Path): Path for simulation data (XDMF/HDF5).
		images_folder (Path): Path for exported PNGs and Matplotlib plots.
		outputs_base_name (Path): Root-level file prefix for general logs.
		results_base_name (Path): Result-specific prefix within results folder.
	"""

	mesh_folder: Path
	results_folder: Path
	images_folder: Path
	outputs_base_name: Path
	results_base_name: Path


def configure_environment(project_prefix: Path, base_name: str) -> SimulationPaths:
	"""Initialize the simulation workspace and establish path conventions.

	This function sets up a standardized directory structure for poromechanical
	simulations. It ensures that output directories exist and provides
	fully qualified paths for mesh files, XDMF results, and plot exports.

	.. note::
		This function is MPI-aware. Directory creation is performed exclusively
		by the root process (rank 0), followed by a global barrier to ensure
		all processes proceed only once the filesystem is ready.

	Args:
		project_prefix (Path): The root directory where the simulation
			workspace will be established.
		base_name (str): The common naming prefix used for generated
			files (e.g., 'poromechanics_case_01').

	Returns:
		Tuple[Path, Path, Path, Path, Path]: A collection of paths structured as:
			* ``mesh_folder``: Path to store generated .msh and .xml meshes.
			* ``results_folder``: Path for simulation data (XDMF/HDF5).
			* ``images_folder``: Path for exported PNGs and Matplotlib plots.
			* ``outputs_base_name``: Root-level file prefix for general logs.
			* ``results_base_name``: Result-specific prefix (includes the results folder).

	Example:
		>>> mesh, res, img, out_prefix, res_prefix = configure_environment(Path("./sim"), "test")
		>>> print(res_prefix)
		PosixPath('sim/results/test')

	"""
	results_folder = project_prefix / "results"
	mesh_folder = project_prefix / "mesh"
	images_folder = project_prefix / "images"

	if rank == 0:
		# 1. Clean up folders
		if project_prefix.exists():
			logging.getLogger(__name__).info(f"Cleaning project directory: {project_prefix}")
			# Use ignore_errors=True or check existence to be extra safe
			if results_folder.exists():
				shutil.rmtree(results_folder)
			if images_folder.exists():
				shutil.rmtree(images_folder)

		# 2. PROTECTED: Clean up specific log files
		# This must stay inside the rank == 0 block!
		extensions = ["*.sta", "*.out"]
		for ext in extensions:
			for file_path in project_prefix.glob(ext):
				try:
					file_path.unlink()
				except FileNotFoundError:
					pass  # Secondary safety

		# 3. Recreate folders
		for folder in [mesh_folder, results_folder, images_folder]:
			folder.mkdir(parents=True, exist_ok=True)

	# 4. Critical Sync: All ranks wait here until Rank 0 is finished with the Disk I/O
	comm.Barrier()

	return SimulationPaths(
		mesh_folder=mesh_folder,
		results_folder=results_folder,
		images_folder=images_folder,
		outputs_base_name=project_prefix / base_name,
		results_base_name=results_folder / base_name,
	)
