r"""Cornea mesh generation."""

from pathlib import Path

from fenicsoft.debug import check_mesh_quality, get_mesh_object_size_stats
from fenicsoft.io.mesh import convert_msh_to_xdmf, load_mesh_data
from fenicsoft.mesh_geometries import CorneaGeometry, CorneaMeshGenerator, MeshOptions


def generate_mesh(geometry: CorneaGeometry, options: MeshOptions, mesh_folder: Path, mesh_stem_name: str) -> Path:
	r"""Generate the cornea mesh with gmsh, convert it to XDMF and log its quality.

	Args:
	    geometry: Cornea geometry.
	    options: Gmsh options.
	    mesh_folder: Output folder.
	    mesh_stem_name: Mesh file name (in ``mesh_folder``).

	Returns:
	    Base path of the XDMF files.
	"""
	with CorneaMeshGenerator(geometry, options, mesh_folder) as generator:
		msh_file = generator.generate(mesh_stem_name)

	convert_msh_to_xdmf(msh_file)

	xdmf_base_path = mesh_folder / mesh_stem_name

	mesh, _, _, _ = load_mesh_data(xdmf_base_path)
	check_mesh_quality(mesh, output_dir=mesh_folder)
	get_mesh_object_size_stats(mesh)

	return xdmf_base_path
