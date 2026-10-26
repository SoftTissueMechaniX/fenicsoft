r"""GMSH ``.msh`` to XDMF conversion and loading of the mesh and its tags into dolfin."""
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
	r"""Convert a GMSH ``.msh`` into ``<stem>_domain.xdmf`` and ``<stem>_boundaries.xdmf`` (next to it).

	Domain = highest-dimensional cells (3D: tetra, hexahedron, wedge, pyramid; else 2D: triangle, quad); boundaries =
	cells of one dimension lower. If several cell types are present, one file per type (``<stem>_domain_<type>.xdmf``).

	Args:
	    msh_path: Source ``.msh`` file.
	    prune_z: Drop the z coordinate (2D meshes only, ignored in 3D). Defaults to False.

	Raises:
	    FileNotFoundError: If ``msh_path`` does not exist.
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
		r"""Write the cells of ``target_types`` present in the mesh to ``<stem>_<name_suffix>.xdmf``."""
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
	r"""Load a mesh and its tags from ``<base>_domain.xdmf`` and ``<base>_boundaries.xdmf``.

	A missing boundaries file gives empty boundary tags (warning). Point tags are all 0 (required by ``dolfin_mech``).

	Args:
	    xdmf_base_path: Common path prefix of the XDMF files (``.msh`` path without suffix).
	    data_label: Name of the tag array in the XDMF files. Defaults to ``"gmsh:physical"``.

	Returns:
	    ``(mesh, domains_mf, boundaries_mf, points_mf)``.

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
