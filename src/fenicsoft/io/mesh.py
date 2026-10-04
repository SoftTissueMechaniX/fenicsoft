"""Mesh processing utilities for ANR ROSALY.

This module provides tools for converting GMSH files to FEniCS-compatible
XDMF formats and loading those meshes directly into DOLFIN structures.

"""
# ----------------------------------- #
#             Libraries               #
# ----------------------------------- #

import logging
from pathlib import Path
from typing import Set, Tuple

import dolfin
import meshio
from dolfin import Mesh, MeshFunction

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- ADD THESE LINES TO SILENCE FENICS INTERNALS ---
for module in ["ffc", "FFC", "ufl", "dolfin"]:
	logging.getLogger(module).setLevel(logging.DEBUG)

# ----------------------------------- #
#              Content                #
# ----------------------------------- #


PHYS_DATA_KEY = "gmsh:physical"


def convert_msh_to_xdmf(msh_path: Path, prune_z: bool = False) -> None:
	"""Convert a GMSH .msh file to .xdmf files compatible with FEniCS/DOLFIN.

	This function automatically detects the dimensionality of the input mesh.
	It extracts the highest-dimensional cells as the 'domain' and the
	cells of one lower dimension as the 'boundaries'. It creates separate
	XDMF files for each component found.

	For 3D meshes:
		- Domain: Tetrahedra, Hexahedra, Wedges, Pyramids.
		- Boundaries: Triangles, Quads.
		- Note: prune_z is ignored to preserve 3D geometry.

	For 2D meshes:
		- Domain: Triangles, Quads.
		- Boundaries: Lines.

	Args:
		msh_path (Path): The file path to the source .msh file.
		prune_z (bool, optional): If True, removes the z-coordinate from points.
			Automatically disabled if 3D cells are detected. Defaults to False.

	Returns:
		None: The function writes .xdmf and .h5 files to disk but returns nothing.

	Raises:
		FileNotFoundError: If the source msh_path does not exist.
		ValueError: If the mesh contains no recognizable cell types.

	Example:
		>>> from pathlib import Path
		>>> path = Path("meshes/cylinder.msh")
		>>> convert_msh_to_xdmf(path, prune_z=True)
		# Output: meshes/cylinder_domain.xdmf, meshes/cylinder_boundaries.xdmf

	"""
	if not msh_path.exists():
		logger.error(f"File not found: {msh_path}")
		raise FileNotFoundError(f"File not found: {msh_path}")

	logger.info(f"Reading mesh: {msh_path}")
	msh = meshio.read(str(msh_path))

	print("Fields found in msh:", msh.cell_data_dict.keys())

	# Define cell hierarchies
	cells_3d = {"tetra", "hexahedron", "wedge", "pyramid"}
	cells_2d = {"triangle", "quad"}
	cells_1d = {"line"}

	# Detect existing cell types in the mesh
	existing_types: Set[str] = {c.type for c in msh.cells}

	# Determine dimensionality and roles
	if existing_types.intersection(cells_3d):
		logger.info("Detected 3D Mesh.")
		domain_types = cells_3d
		boundary_types = cells_2d
		if prune_z:
			logger.warning("Argument 'prune_z=True' ignored for 3D mesh.")
			prune_z = False

	else:
		logger.info("Detected 2D Mesh.")
		domain_types = cells_2d
		boundary_types = cells_1d

	# Handle point pruning (Z-coordinate)
	points = msh.points[:, :2] if prune_z else msh.points

	def _extract_and_write(target_types: set[str], name_suffix: str) -> None:
		"""Extract specific cell types and write to XDMF."""
		# Find which of the target types actually exist in this mesh
		valid_types = existing_types.intersection(target_types)

		if not valid_types:
			logger.debug(f"No cells found for suffix '{name_suffix}' (looked for {target_types})")
			return

		for cell_type in valid_types:
			cells = {cell_type: msh.get_cells_type(cell_type)}
			cell_data = {key: [msh.get_cell_data(key, cell_type)] for key in msh.cell_data_dict}

			# Create the sub-mesh
			out_mesh = meshio.Mesh(
				points=points,
				cells=cells,
				cell_data=cell_data,
				field_data=msh.field_data,
				point_sets=msh.point_sets,
				cell_sets=msh.cell_sets,
			)

			# Construct output path
			# If we have mixed types (e.g. tri and quad), we append the type to avoid overwrite
			if len(valid_types) > 1:
				out_name = f"{msh_path.stem}_{name_suffix}_{cell_type}.xdmf"
			else:
				out_name = f"{msh_path.stem}_{name_suffix}.xdmf"

			out_path = msh_path.parent / out_name

			logger.info(f"Writing {name_suffix} ({cell_type}): {out_path}")
			meshio.write(str(out_path), out_mesh)

	# Execute exports
	_extract_and_write(domain_types, "domain")
	_extract_and_write(boundary_types, "boundaries")

	logger.info("Conversion msh -> xdmf complete.")

	return


def load_mesh_data(
	xdmf_base_path: Path, data_label: str = PHYS_DATA_KEY
) -> Tuple[Mesh, MeshFunction, MeshFunction, MeshFunction]:
	"""Load mesh geometry and physical tags (domains/boundaries) from XDMF files.

	Args:
		xdmf_base_path (Path): msh_filename. match msh_filename.stem
		markers (list): List of expected physical tags.
		data_label (str): The label used for the data array in the XDMF file.

	Returns:
		Tuple[Mesh, MeshFunction, MeshFunction, MeshFunction]: (mesh, domains_mf, boundaries_mf, points_mf)

	Raises:
		FileNotFoundError: If the domain XDMF file is not found.

	"""
	domain_path = Path(f"{xdmf_base_path}_domain.xdmf")
	boundary_path = Path(f"{xdmf_base_path}_boundaries.xdmf")

	if not domain_path.exists():
		raise FileNotFoundError(f"Domain mesh not found: {domain_path}")

	# Initialize Empty Mesh
	mesh = dolfin.Mesh()

	with dolfin.XDMFFile(str(domain_path)) as xdmf:
		xdmf.read(mesh)

	dim = mesh.topology().dim()
	domains_mvc = dolfin.MeshValueCollection("size_t", mesh, dim)

	with dolfin.XDMFFile(str(domain_path)) as xdmf:
		xdmf.read(domains_mvc, data_label)

	domains_mf = dolfin.cpp.mesh.MeshFunctionSizet(mesh, domains_mvc)

	boundaries_mvc = dolfin.MeshValueCollection("size_t", mesh, dim - 1)

	if boundary_path.exists():
		with dolfin.XDMFFile(str(boundary_path)) as xdmf:
			xdmf.read(boundaries_mvc, data_label)
	else:
		dolfin.warning(f"Boundary file not found: {boundary_path}. Boundaries will be empty.")

	boundaries_mf = dolfin.cpp.mesh.MeshFunctionSizet(mesh, boundaries_mvc)

	# Create Points Tags (Vertex markers) - Required by dolfin_mech
	points_mf = dolfin.MeshFunction("size_t", mesh, 0)
	points_mf.set_all(0)

	dolfin.info("Mesh loaded successfully.")

	return mesh, domains_mf, boundaries_mf, points_mf
