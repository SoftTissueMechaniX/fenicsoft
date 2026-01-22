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
import numpy as np
import logging
import dataclasses
from pathlib import Path
from typing import Dict, List, Optional
from ..io.mesh import MeshOptions

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

#------------------------------------#
#           Configuration            #
#------------------------------------#

@dataclasses.dataclass
class RectangularGeometry:
    """Defines the dimensions and markers for a rectangle."""
    length: float
    height: float
    markers: Dict[str, int] = dataclasses.field(default_factory=lambda: {
        "Left": 1, "Top": 2, "Right": 3, "Bottom": 4, "Domain": 10
    })

#------------------------------------#
#         Meshing Classes            #
#------------------------------------#

class RectangleMeshGenerator:
    """
    Handles the generation of a rectangular mesh using Gmsh.
    """
    def __init__(self, geometry: RectangularGeometry, options: MeshOptions, output_dir: Path):
        self.geo = geometry
        self.opts = options
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _apply_physical_groups(self):
        """
        Identifies boundaries and assigns physical markers.
        Uses Bounding Box logic which is robust for rectangles.
        """
        # 1D Boundaries
        lines = gmsh.model.getEntities(1)
        eps = 1e-6
        
        group_map: Dict[str, List[int]] = {name: [] for name in self.geo.markers.keys()}

        for (dim, tag) in lines:
            bbox = gmsh.model.getBoundingBox(dim, tag)
            xmin, ymin, _, xmax, ymax, _ = bbox
            if np.isclose(xmin, 0, atol=eps) and np.isclose(xmax, 0, atol=eps):
                if "Left" in group_map: group_map["Left"].append(tag)
            elif np.isclose(xmin, self.geo.length, atol=eps) and np.isclose(xmax, self.geo.length, atol=eps):
                if "Right" in group_map: group_map["Right"].append(tag)
            elif np.isclose(ymin, 0, atol=eps) and np.isclose(ymax, 0, atol=eps):
                if "Bottom" in group_map: group_map["Bottom"].append(tag)
            elif np.isclose(ymin, self.geo.height, atol=eps) and np.isclose(ymax, self.geo.height, atol=eps):
                if "Top" in group_map: group_map["Top"].append(tag)

        # Assign Boundary Tags
        for name, tags in group_map.items():
            if tags and name in self.geo.markers:
                gmsh.model.addPhysicalGroup(1, tags, self.geo.markers[name], name=name)

        # Assign Domain Tag
        surfaces = gmsh.model.getEntities(2)
        surface_tags = [s[1] for s in surfaces]
        if "Domain" in self.geo.markers:
            gmsh.model.addPhysicalGroup(2, surface_tags, self.geo.markers["Domain"], name="Domain")

    def generate(self, filename: str) -> Optional[Path]:
        """
        Generates the .msh file. Returns the path to the generated file or None if failed.
        """
        if not gmsh.is_initialized():
            gmsh.initialize()
        
        try:
            gmsh.clear()
            gmsh.model.add("Rectangle")

            self.opts.configure_gmsh()

            # Create Geometry
            gmsh.model.occ.addRectangle(0, 0, 0, self.geo.length, self.geo.height)
            gmsh.model.occ.synchronize()

            # Tagging
            self._apply_physical_groups()
            
            # Generate
            gmsh.model.mesh.generate(2)
            
            output_path = self.output_dir / f"{filename}.msh"
            gmsh.write(str(output_path))
            logger.info(f"Gmsh file generated at: {output_path}")
            
            return output_path

        except Exception as e:
            logger.error(f"Mesh generation failed: {e}")
            return None
        finally:
            if gmsh.is_initialized():
                gmsh.finalize()