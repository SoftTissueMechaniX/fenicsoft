r"""Simulation workspace: folders and file prefixes (MPI-aware)."""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import dolfin

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(frozen=True)
class SimulationPaths:
	r"""Standard input/output paths of a simulation.

	Attributes:
	    mesh_folder: ``<prefix>/mesh`` (meshes).
	    results_folder: ``<prefix>/results`` (XDMF/HDF5).
	    images_folder: ``<prefix>/images`` (plots).
	    outputs_base_name: ``<prefix>/<base_name>`` (logs prefix).
	    results_base_name: ``<prefix>/results/<base_name>`` (results prefix).
	"""

	mesh_folder: Path
	results_folder: Path
	images_folder: Path
	outputs_base_name: Path
	results_base_name: Path


def configure_environment(project_prefix: Path, base_name: str) -> SimulationPaths:
	r"""Create a clean simulation workspace and return its paths.

	On rank 0 only: delete existing ``results``/``images`` folders and ``*.sta``/``*.out`` files of the prefix, then
	create ``mesh``, ``results``, ``images``; all ranks then wait on a barrier.

	Args:
	    project_prefix: Root folder of the workspace.
	    base_name: Common file prefix (e.g. ``"case_01"``).

	Returns:
	    :class:`SimulationPaths` of the workspace.
	"""
	results_folder = project_prefix / "results"
	mesh_folder = project_prefix / "mesh"
	images_folder = project_prefix / "images"

	if rank == 0:  # pragma: no cover
		if project_prefix.exists():
			logging.getLogger(__name__).info(f"Cleaning project directory: {project_prefix}")
			if results_folder.exists():
				shutil.rmtree(results_folder)
			if images_folder.exists():
				shutil.rmtree(images_folder)

		extensions = ["*.sta", "*.out"]
		for ext in extensions:
			for file_path in project_prefix.glob(ext):
				try:
					file_path.unlink()
				except FileNotFoundError:
					pass

		for folder in [mesh_folder, results_folder, images_folder]:
			folder.mkdir(parents=True, exist_ok=True)

	comm.Barrier()

	return SimulationPaths(
		mesh_folder=mesh_folder,
		results_folder=results_folder,
		images_folder=images_folder,
		outputs_base_name=project_prefix / base_name,
		results_base_name=results_folder / base_name,
	)
