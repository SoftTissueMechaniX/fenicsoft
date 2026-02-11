"""Mesh processing utilities for ANR ROSALY.

This module provides tools for converting GMSH files to FEniCS-compatible
XDMF formats and loading those meshes directly into DOLFIN structures.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""
# ----------------------------------- #
#             Libraries               #
# ----------------------------------- #

import logging
from pathlib import Path
from typing import Tuple

import dolfin
import meshio

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- ADD THESE LINES TO SILENCE FENICS INTERNALS ---
for module in ["ffc", "FFC", "ufl", "dolfin"]:
	logging.getLogger(module).setLevel(logging.DEBUG)

# ----------------------------------- #
#              Content                #
# ----------------------------------- #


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
	----
		msh_path (Path): The file path to the source .msh file.
		prune_z (bool, optional): If True, removes the z-coordinate from points.
			Defaults to False. Automatically disabled if 3D cells are detected.

	Returns:
	-------
		None: The function writes .xdmf and .h5 files to disk but returns nothing.

	Raises:
	------
		FileNotFoundError: If the source msh_path does not exist.
		ValueError: If the mesh contains no recognizable cell types.

	Example:
	-------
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

	# Define cell hierarchies
	cells_3d = {"tetra", "hexahedron", "wedge", "pyramid"}
	cells_2d = {"triangle", "quad"}
	cells_1d = {"line"}

	# Detect existing cell types in the mesh
	existing_types = {c.type for c in msh.cells}

	# Determine dimensionality and roles
	has_3d = bool(existing_types.intersection(cells_3d))

	if has_3d:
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

		# Iterate over valid types (e.g., handling mixed meshes with Triangles AND Quads)
		for cell_type in valid_types:
			try:
				cells = msh.get_cells_type(cell_type)
			except ValueError:
				continue

			# Extract Physical Tags (Standard GMSH "gmsh:physical" tag)
			cell_data_dict = {}
			if "gmsh:physical" in msh.cell_data_dict:
				try:
					phys_data = msh.get_cell_data("gmsh:physical", cell_type)
					cell_data_dict = {"name_to_read": [phys_data]}
				except ValueError:
					logger.warning(f"Could not extract physical tags for {cell_type}")

			# Create the sub-mesh
			out_mesh = meshio.Mesh(points=points, cells={cell_type: cells}, cell_data=cell_data_dict)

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


def load_mesh_data(
	xdmf_base_path: str, data_label: str = "name_to_read"
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.MeshFunction]:
	"""Load mesh geometry and physical tags (domains/boundaries) from XDMF files.

	Args:
	----
		xdmf_base_path (str): msh_filename. match msh_filename.stem
		markers (list): Dictionary of expected physical tags.
		data_label (str): The label used for the data array in the XDMF file.

	Returns:
	-------
		tuple: (mesh, domains_mf, boundaries_mf, points_mf)

	Raises:
	------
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
