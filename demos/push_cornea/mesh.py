"""Module file for the "push_cornea" demo that handles the meshing process."""

from pathlib import Path

from rosaly_hydrogels.io.mesh import convert_msh_to_xdmf
from rosaly_hydrogels.mesh_geometries import CorneaGeometry, CorneaMeshGenerator, MeshOptions


def generate_mesh(geometry: CorneaGeometry, options: MeshOptions, mesh_folder: Path, mesh_stem_name: str) -> Path:
	"""Helper function to generate the cornea mesh.

	The mesh is exported and converted into xdmf format.

	Args:
		geometry (CorneaGeometry): The cornea geometry.
		options (MeshOptions): Generation options for gmsh.
		mesh_folder (Path): Path of the folder in which the generated mesh will be contained.
		mesh_stem_name (str): filename of the exported mesh file (will be contained in `mesh_folder`).

	Returns: The base path to the generated xdmf files.
	"""
	with CorneaMeshGenerator(geometry, options, mesh_folder) as generator:
		msh_file = generator.generate(mesh_stem_name)

	convert_msh_to_xdmf(msh_file)

	return mesh_folder / mesh_stem_name
