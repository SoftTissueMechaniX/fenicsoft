# ----------------------------------- #
# Author:        Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Refactored using: Gemini AI         #
# Fund:          ANR ROSALY           #
# Date:          18-12-2025           #
# ----------------------------------- #

# ----------------------------------- #
#             Libraries               #
# ----------------------------------- #

import dataclasses
import logging
from enum import IntEnum, unique
from pathlib import Path
from typing import Dict, List, Tuple

import gmsh
import numpy as np

from ..io.mesh import MeshOptions

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class Marker(IntEnum):
	LEFT = 1  # Face facing -x (2D)
	RIGHT = 2  # Face facing +x (2D)
	FRONT = 3  # Face facing -y (2D)
	BACK = 4  # Face facing +y (2D)
	BOTTOM = 5  # Face facing -z (2D)
	TOP = 6  # Face facing +z (2D)

	DOMAIN = 10  # Whole box (3D)


@dataclasses.dataclass(slots=True, frozen=True)
class Geometry:
	"""Defines the dimensions and markers for a rectangle."""

	length: float  # Length in the x direction
	width: float  # Length in the y direction
	height: float  # length in the z direction

	markers: List[Marker] = dataclasses.field(
		default_factory=lambda: [
			Marker.LEFT,
			Marker.RIGHT,
			Marker.FRONT,
			Marker.BACK,
			Marker.TOP,
			Marker.BOTTOM,
			Marker.DOMAIN,
		]
	)


# ----------------------------------- #
#         Meshing Classes             #
# ----------------------------------- #


@dataclasses.dataclass(slots=True, frozen=True)
class MeshGenerator:
	"""
	Handles the generation of a rectangular mesh using Gmsh.
	"""

	geometry: Geometry
	options: MeshOptions
	output_dir: Path
	rel_tol: float = 1.0e-3

	def __post_init__(self) -> None:
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def _apply_physical_groups(self, gdim: int, gtag: int) -> None:
		"""
		Identifies boundaries and assigns physical markers.
		Uses Center of Mass logic which is robust for rectangles.
		"""

		fdim = gdim - 1
		group_map: Dict[Marker, List[int]] = {marker: [] for marker in self.geometry.markers}

		# Identify the edges
		for dim, tag in gmsh.model.getEntities(fdim):
			x, y, z = gmsh.model.occ.getCenterOfMass(dim, tag)

			identification: List[Tuple[Marker, float, float, float]] = [
				(Marker.LEFT, x, 0.0, self.geometry.length),
				(Marker.RIGHT, x, self.geometry.length, self.geometry.length),
				(Marker.FRONT, y, 0.0, self.geometry.width),
				(Marker.BACK, y, self.geometry.width, self.geometry.width),
				(Marker.TOP, z, 0.0, self.geometry.height),
				(Marker.BOTTOM, z, self.geometry.height, self.geometry.height),
			]

			for marker, elem, comp, tol in identification:
				if marker in self.geometry.markers and np.isclose(elem, comp, atol=abs(self.rel_tol * tol)):
					group_map[marker].append(tag)
					break

		# Assign Boundary Tags
		for marker, tags in group_map.items():
			if len(tags) != 0 and marker in self.geometry.markers:
				gmsh.model.addPhysicalGroup(fdim, tags, marker, name=marker.name)

		# Assign Domain Tag
		if Marker.DOMAIN in self.geometry.markers:
			gmsh.model.addPhysicalGroup(gdim, [gtag], Marker.DOMAIN, name=Marker.DOMAIN.name)

		return

	def generate(self, filename: str) -> Path:
		"""
		Generates the .msh file. Returns the path to the generated file or None if failed.
		"""

		if not gmsh.is_initialized():
			gmsh.initialize()

		gmsh.clear()
		gmsh.model.add("Box")

		self.options.configure_gmsh()

		# Create Geometry
		gdim = 3
		gtag = gmsh.model.occ.addBox(
			*(0, 0, 0),
			*(self.geometry.length, self.geometry.width, self.geometry.height),
		)
		gmsh.model.occ.synchronize()

		# Tagging
		self._apply_physical_groups(gdim, gtag)

		# Generate
		gmsh.model.mesh.generate(gdim)

		output_path = self.output_dir / f"{filename}.msh"
		gmsh.write(str(output_path))
		logger.info(f"Gmsh file generated at: {output_path}")

		gmsh.finalize()

		return output_path
