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
from typing import Dict, List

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
	LEFT = 1
	TOP = 2
	RIGHT = 3
	BOTTOM = 4
	DOMAIN = 10


@dataclasses.dataclass(slots=True)
class Geometry:
	"""Defines the dimensions and markers for a rectangle."""

	length: float
	height: float

	markers: List[Marker] = dataclasses.field(
		default_factory=lambda: [
			Marker.LEFT,
			Marker.RIGHT,
			Marker.TOP,
			Marker.BOTTOM,
			Marker.DOMAIN,
		]
	)


# ----------------------------------- #
#         Meshing Classes             #
# ----------------------------------- #


@dataclasses.dataclass(slots=True)
class MeshGenerator:
	"""
	Handles the generation of a rectangular mesh using Gmsh.
	"""

	geometry: Geometry
	options: MeshOptions
	output_dir: Path

	def __post_init__(self) -> None:
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def _apply_physical_groups(self) -> None:
		"""
		Identifies boundaries and assigns physical markers.
		Uses Bounding Box logic which is robust for rectangles.
		"""

		eps = 1e-6
		group_map: Dict[Marker, int] = {}

		# Identify the edges
		for dim, tag in gmsh.model.getEntities(1):
			x, y, _ = gmsh.model.occ.getCenterOfMass(dim, tag)

			identification = zip(
				[Marker.LEFT, Marker.RIGHT, Marker.BOTTOM, Marker.TOP],
				[(x, 0), (x, self.geometry.length), (y, 0), (y, self.geometry.height)],
			)

			for marker, elems in identification:
				if marker in self.geometry.markers and np.isclose(*elems, atol=eps):
					group_map[marker] = tag
					break

		# Assign Boundary Tags
		for marker, tags in group_map.items():
			if tags and marker in self.geometry.markers:
				gmsh.model.addPhysicalGroup(1, [tags], marker.value, name=marker.name)

		# Assign Domain Tag
		surfaces = gmsh.model.getEntities(2)
		print(surfaces.__len__())
		surface_tags = [s[1] for s in surfaces]
		if Marker.DOMAIN in self.geometry.markers:
			gmsh.model.addPhysicalGroup(2, surface_tags, Marker.DOMAIN.value, name=Marker.DOMAIN.name)

		return

	def generate(self, filename: str) -> Path:
		"""
		Generates the .msh file. Returns the path to the generated file or None if failed.
		"""
		if not gmsh.is_initialized():
			gmsh.initialize()

		gmsh.clear()
		gmsh.model.add("Rectangle")

		self.options.configure_gmsh()

		# Create Geometry
		gmsh.model.occ.addRectangle(0, 0, 0, self.geometry.length, self.geometry.height)
		gmsh.model.occ.synchronize()

		# Tagging
		self._apply_physical_groups()

		# Generate
		gmsh.model.mesh.generate(2)

		output_path = self.output_dir / f"{filename}.msh"
		gmsh.write(str(output_path))
		logger.info(f"Gmsh file generated at: {output_path}")

		return output_path
