#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#
#
import gmsh
import meshio
from typing import Any
import os
import numpy
# 
#------------------------------------#
#         Meshing Functions          #
#------------------------------------#
#
def create_mesh(mesh: meshio.Mesh, cell_type: str, prune_z: bool = False) -> meshio.Mesh:
    """
    Extracts a specific cell type from a meshio object and formats it for FEniCS/DOLFIN import.
    
    This function isolates specific geometric entities (e.g., 3D: "tetra", "hexahedron", "wedge", "pyramid" ; 2D: "triangle", "quad"; 1D: "line" or lines) and 
    their associated physical tags, removing the z-coordinate if necessary for 2D simulations.

    :param mesh: The input meshio Mesh object containing mixed cell types.
    :param cell_type: The type of cell to extract (e.g., "triangle", "line").
    :param prune_z: If True, removes the z-coordinate from points (useful for 2D planar meshes).
    :return: A new meshio.Mesh object containing only the specified cell type and formatted data.
    """
    cells = mesh.get_cells_type(cell_type)
    cell_data = mesh.get_cell_data("gmsh:physical", cell_type)
    points = mesh.points[:, :2] if prune_z else mesh.points
    out_mesh = meshio.Mesh(points=points, cells={cell_type: cells}, cell_data={"name_to_read": [cell_data]})
    return out_mesh
#
def setup_gmsh_options(options: dict[str, Any]):
    """Configures Gmsh global settings and mesh size constraints. 
    Possibilities:
    - General.Terminal
    - Mesh.MeshSizeMin
    - Mesh.MeshSizeMax
    - Mesh.Optimize
    - Mesh.OptimizeNetgen
    - Mesh.MshFileVersion
    - Mesh.MeshSizeExtendFromBoundary
    - Mesh.MeshSizeFromPoints
    - Mesh.MeshSizeFromCurvature
    - Mesh.MeshSizeFactor
    """
    for option, value in options.items():
        gmsh.option.setNumber(option, value)
# 
def apply_physical_groups(geometry: dict[str, Any], markers: dict[str, int]):
    """Identifies geometric entities and assigns physical markers based on coordinates."""
    L, H = geometry["Length"], geometry["Height"]
    
    # Get all 1D entities (lines)
    lines = gmsh.model.getEntities(1)
    
    # Grouping logic based on Center of Mass
    groups = { "Left": [], "Top": [], "Right": [], "Bottom": [] }
    
    for line in lines:
        com = gmsh.model.occ.getCenterOfMass(line[0], line[1])
        if   numpy.isclose(com[0], 0):      groups["Left"].append(line[1])
        elif numpy.isclose(com[1], H):    groups["Top"].append(line[1])
        elif numpy.isclose(com[0], L):    groups["Right"].append(line[1])
        elif numpy.isclose(com[1], 0):    groups["Bottom"].append(line[1])

    # Register physical groups for boundaries
    for name, tag in markers.items():
        if name in groups:
            gmsh.model.addPhysicalGroup(1, groups[name], tag, name=name)
            
    # Register physical group for the surface (Domain)
    surfaces = gmsh.model.getEntities(2)
    surface_tags = [s[1] for s in surfaces]
    if "Domain" in markers:
        gmsh.model.addPhysicalGroup(2, surface_tags, markers["Domain"], name="Domain")
# 
def gmsh_rectangle(
    geometry: dict[str, Any], 
    markers : dict[str, int], 
    export  : dict[str, str], 
    options : dict[str, Any]
) -> bool:
    """
    Refactored mesh generator. Returns True if successful.
    """
    try:
        # Initialization
        if not gmsh.is_initialized():
            gmsh.initialize()
        gmsh.clear()
        gmsh.model.add("Rectangle_Mesh")

        # Directory Setup
        output_dir = export.get("folder", "mesh")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Geometry Creation
        setup_gmsh_options(options)
        gmsh.model.occ.addRectangle(0, 0, 0, geometry["Length"], geometry["Height"])
        gmsh.model.occ.synchronize()

        # Tagging
        apply_physical_groups(geometry, markers)
        gmsh.model.occ.synchronize()

        # Mesh Generation
        gmsh.model.mesh.generate(2)
        
        # Export and Conversion
        base_path = os.path.join(output_dir, export.get("filename", "mesh"))
        msh_path = f"{base_path}.msh"
        gmsh.write(msh_path)

        # Convert to XDMF for FEniCS/Paraview
        msh = meshio.read(msh_path)
        
        line_mesh = create_mesh(msh, "line", prune_z=True)
        meshio.write(f"{base_path}_boundaries.xdmf", line_mesh)
        
        triangle_mesh = create_mesh(msh, "triangle", prune_z=True)
        meshio.write(f"{base_path}_domain.xdmf", triangle_mesh)

        print(f"Successfully generated mesh: {base_path}")
        return True

    except Exception as e:
        print(f"Mesh generation failed: {e}")
        return False
    finally:
        if gmsh.is_initialized():
            gmsh.finalize()
# 
def tagging_sanity_check(domains_mf, boundaries_mf, markers):
    found_tags = set(boundaries_mf.array())
    # Filter out the large SIZE_MAX number to see "real" tags
    real_bc_tags = {t for t in found_tags if t < 1000}
    print(f"Tags found in boundary mesh: {real_bc_tags}")
    found_domain_tags = set(domains_mf.array())
    print(f"Tags found in domain mesh: {found_domain_tags}")
    print(f"Expected tags: {list(markers.values())}")