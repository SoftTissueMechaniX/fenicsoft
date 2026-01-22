#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Refactored using: Gemini AI        #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#

#------------------------------------#
#             Libraries              #
#------------------------------------#

import gmsh
import meshio
import dataclasses
from pathlib import Path
from typing import Dict, Union, Tuple
import fenics
import dolfin
import numpy as np
import logging


# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- ADD THESE LINES TO SILENCE FENICS INTERNALS ---
logging.getLogger("ffc").setLevel(logging.WARNING)
logging.getLogger("FFC").setLevel(logging.WARNING)
logging.getLogger("ufl").setLevel(logging.WARNING)
logging.getLogger("dolfin").setLevel(logging.WARNING)
#------------------------------------#
#              Content               #
#------------------------------------#

@dataclasses.dataclass
class GmshKeys:
    """Namespace for valid Gmsh option keys to avoid typo errors."""
    TERMINAL        = "General.Terminal"
    THREADS         = "General.NumThreads"
    ALGORITHM_2D    = "Mesh.Algorithm"
    ALGORITHM_3D    = "Mesh.Algorithm3D"
    SCALING_FACTOR  = "Mesh.MeshSizeFactor"
    SIZE_CURVATURE  = "Mesh.MeshSizeFromCurvature"
    SIZE_BOUNDARY   = "Mesh.MeshSizeExtendFromBoundary"
    OPTIMIZE        = "Mesh.OptimizeNetgen"
    OPTIMIZE_NETGEN = "Mesh.OptimizeNetgen"
    SMOOTHING       = "Mesh.Smoothing"
    MSH_VERSION     = "Mesh.MshFileVersion"
    BINARY          = "Mesh.Binary"

@dataclasses.dataclass
class MeshOptions:
    """
    Configuration container for Gmsh generation parameters.

    Attributes:
        min_size (float): Global minimum mesh element size (Mesh.MeshSizeMin).
        max_size (float): Global maximum mesh element size (Mesh.MeshSizeMax).
        generate_quads (bool): If True, recombines triangles to generate quadrilaterals (2D) 
                                or prisms/hexahedra (3D). Defaults to False. it is hard to load the quads. try forcing a "Transfinite" 
                                (structured grid) algorithm in Gmsh but triangles are recommended
        extra_opts (Dict[str, float]): A dictionary of additional Gmsh option keys and values.
            
            Common 'extra_opts' keys:
            -------------------------
            General Settings:
                - "General.Terminal": 1 to show output in console, 0 to hide.
                - "General.NumThreads": Number of threads for parallel meshing (e.g., 4).
                
            Mesh Generation Algorithms (2D):
                - "Mesh.Algorithm": 
                    1: MeshAdapt, 2: Automatic, 5: Delaunay, 6: Frontal-Delaunay, 
                    8: Frontal-Delaunay for Quads.
            
            Mesh Generation Algorithms (3D):
                - "Mesh.Algorithm3D": 
                    1: Delaunay, 4: Frontal, 10: HXT (Parallel Delaunay).

            Refinement & Sizing:
                - "Mesh.MeshSizeFactor": Global scaling factor (default 1.0).
                - "Mesh.MeshSizeFromCurvature": 0 (off) or >0 (number of elements per 2*pi).
                - "Mesh.MeshSizeExtendFromBoundary": 0 (off) or 1 (on).
            
            Optimization (Smoothing):
                - "Mesh.Optimize": 1 to enable specific tetrahedral optimizer.
                - "Mesh.OptimizeNetgen": 1 to enable Netgen optimizer (high quality).
                - "Mesh.Smoothing": Number of smoothing steps (int, e.g., 10).
            
            File Output:
                - "Mesh.MshFileVersion": File format version (e.g., 2.2 for legacy, 4.1 for modern).
                - "Mesh.Binary": 1 to write binary .msh files (smaller), 0 for ASCII.
    """
    min_size: float
    max_size: float
    generate_quads: bool = False
    extra_opts: Dict[str, Union[float,int]] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        """Validates options after initialization."""
        if self.min_size > self.max_size:
            raise ValueError(
                f"min_size ({self.min_size}) cannot be larger than max_size ({self.max_size})"
            )
        if self.min_size <= 0:
            raise ValueError("Mesh size must be positive.")

    def configure_gmsh(self) -> None:
        """
        Applies these options to the active Gmsh session.
        
        This maps the class attributes to their corresponding Gmsh option names
        and applies any extra options provided.
        """
        gmsh.option.setNumber("Mesh.MeshSizeMin", self.min_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", self.max_size)

        if self.generate_quads:
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.Algorithm", 8) 
        else:
            gmsh.option.setNumber("Mesh.RecombineAll", 0)

        for key, value in self.extra_opts.items():
            try:
                gmsh.option.setNumber(key, value)
            except Exception as e:
                raise ValueError(f"Failed to set Gmsh option '{key}': {e}")

def tagging_sanity_check(domains_mf: dolfin.MeshFunction, 
                        boundaries_mf: dolfin.MeshFunction, 
                        markers: dict) -> None:
    """
    Validates that tags in domain and boundary MeshFunctions match the expected markers.

    This function aggregates unique integer tags found in the provided MeshFunctions
    and compares them against the values in the 'markers' dictionary.
    
    It ignores large initialization values (assumed > 9999) often used by FEniCS 
    to denote unmarked entities.

    (MPI Compatible: Aggregates tags from all processors before checking)

    Args:
        domains_mf (dolfin.MeshFunction): The cell/volume markers (dim N).
        boundaries_mf (dolfin.MeshFunction): The facet/boundary markers (dim N-1).
        markers (dict): A dictionary of {name: int_tag} expected in the simulation.

    Raises:
        ValueError: If there are missing expected tags or unexpected found tags.
    """
    # 1. Collect Local Tags (found on this processor)
    local_domain_tags = set(domains_mf.array())
    local_boundary_tags = set(boundaries_mf.array())
    local_all_tags = local_domain_tags.union(local_boundary_tags)

    # 2. Gather Tags from All Processors
    # 'comm.allgather' sends the local set from every rank to every other rank
    comm = dolfin.MPI.comm_world
    gathered_tag_sets = comm.allgather(local_all_tags)
    
    # 3. Unite into a Global Set
    # This combines the sets: e.g., [{1,2}, {2,3}] -> {1, 2, 3}
    global_found_tags = set().union(*gathered_tag_sets)

    # 4. Standard Filtering and Validation
    # Filter out FEniCS default initialization values (often size_t max).
    real_found_tags = {t for t in global_found_tags if t < 9999}
    expected_tags = set(markers.values())
    
    missing_tags = expected_tags - real_found_tags
    unexpected_tags = real_found_tags - expected_tags

    # Log info only on Rank 0 to avoid clutter
    if dolfin.MPI.rank(comm) == 0:
        dolfin.info(f"Tags found in mesh (Global): {sorted(list(real_found_tags))}")
        dolfin.info(f"Tags expected from markers:  {sorted(list(expected_tags))}")

    errors = []
    if missing_tags:
        errors.append(f"Missing expected tags (Global): {missing_tags}")
    
    if unexpected_tags:
        errors.append(f"Found unexpected/undefined tags in mesh: {unexpected_tags}")

    if errors:
        error_msg = "Tagging Inconsistency Detected:\n" + "\n".join(errors)
        dolfin.error(error_msg)
        raise ValueError(error_msg)
    
    # Only print success on master
    if dolfin.MPI.rank(comm) == 0:
        dolfin.info("Tagging sanity check passed.")

def get_element_size_stats_legacy(mesh_obj: fenics.Mesh) -> dict:
    """
    Calculates the volume-weighted mean and standard deviation of the element size parameter (h).

    This metric weights larger cells more heavily, providing a better representation 
    of the physical domain's discretization than a simple arithmetic mean.
    
    Works for both 2D (Triangles) and 3D (Tetrahedra) automatically via FEniCS UFL.

    Args:
        mesh_obj (fenics.Mesh): The legacy FEniCS/DOLFIN mesh object.

    Returns:
        Dict[str, float]: A dictionary containing:
            - 'mean_h': The volume-weighted average cell diameter.
            - 'std_dev_h': The volume-weighted standard deviation.
            Returns zeros if the mesh volume is effectively zero.

    Example:
        >>> mesh = fenics.UnitSquareMesh(10, 10)
        >>> stats = get_element_size_stats_legacy(mesh)
        >>> dolfin.info(f"Mean size: {stats['mean_h']:.4f}")
    """
    h = fenics.CellDiameter(mesh_obj)
    dx = fenics.Measure("dx", domain=mesh_obj)

    # 1. Total Volume (MPI: assemble performs global reduction automatically)
    total_vol = fenics.assemble(fenics.Constant(1.0) * dx)
    
    if total_vol < np.finfo(float).eps:
        return {'mean_h': 0.0, 'std_dev_h': 0.0}

    # 2. Weighted Mean
    mean_h = fenics.assemble(h * dx) / total_vol
    
    # 3. Weighted Variance
    # Optimization: Wrap mean_h in Constant to prevent JIT recompilation loops
    mu_c = fenics.Constant(mean_h)
    variance_h = fenics.assemble((h - mu_c)**2 * dx) / total_vol
    
    # Clamp to zero to handle negative floating point noise
    variance_h = max(0.0, variance_h)
    
    return {
        'mean_h': mean_h,
        'std_dev_h': np.sqrt(variance_h)
    }

def convert_msh_to_xdmf(msh_path: Path, prune_z: bool = False) -> None:
    """
    Converts a GMSH .msh file to .xdmf files compatible with FEniCS/DOLFIN.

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
            Defaults to False. Automatically disabled if 3D cells are detected.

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

    def _extract_and_write(target_types: set, name_suffix: str):
        """Helper to extract specific cell types and write to XDMF."""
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
            out_mesh = meshio.Mesh(
                points=points,
                cells={cell_type: cells},
                cell_data=cell_data_dict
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


def load_mesh_data(
    xdmf_base_path: str, 
    markers: Dict[str, int], 
    data_label: str = "name_to_read"
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.MeshFunction]:
    """
    Loads mesh geometry and physical tags (domains/boundaries) from XDMF files.

    Args:
        xdmf_base_path (str): msh_filename. match msh_filename.stem
        markers (dict): Dictionary of expected physical tags.
        data_label (str): The label used for the data array in the XDMF file.

    Returns:
        tuple: (mesh, domains_mf, boundaries_mf, points_mf)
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

    tagging_sanity_check(domains_mf, boundaries_mf, markers)
    
    dolfin.info("Mesh loaded successfully.")
    return mesh, domains_mf, boundaries_mf, points_mf