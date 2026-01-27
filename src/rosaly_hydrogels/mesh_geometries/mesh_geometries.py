import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum, auto, unique
from pathlib import Path
from typing import ClassVar, Dict, List, Sequence, Tuple

import gmsh
import numpy

from ..io.mesh import MeshOptions

# (xmin, ymin, zmin, xmax, ymax, zmax)
BoundingBox = Tuple[float, float, float, float, float, float]


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@unique
class Marker(IntEnum):
	"""
	gdim: Dimension of the object
	fdim: Dimension of the faces (gdim - 1)
	"""

	LEFT = auto()  # Face facing -x (fdim)
	RIGHT = auto()  # Face facing +x (fdim)
	FRONT = auto()  # Face facing -y (fdim)
	BACK = auto()  # Face facing +y (fdim)
	BOTTOM = auto()  # Face facing -z (fdim)
	TOP = auto()  # Face facing +z (fdim)

	WALL = auto()  # Side wall of a cylinder (fdim)

	DOMAIN = auto()  # Whole object (gdim)


@dataclass(slots=True, frozen=True)
class Geometry(ABC):
	"""
	TODO: format the documentation so that it is compatible with Sphynx Autodoc

	dimension: Dimension of the object - Has to be defined by the subclass
	identifiers: List of elements and their corresponding bounding box - Has to be defined by the subclass
	coordinates_order: Tuple of order of magnitude the object is is the three charthesian directions - Has to be defined by the subclass
	markers: Compatibility layer for Thomas's code (preferably do not use..)
	create: Function that executes all the gmsh commands to create the initial geometry - Has to be defined by the subclass
	deform: Function that executes all the gmsh commands to deform the initial geometry
	"""

	dimension: ClassVar[int]

	@property
	@abstractmethod
	def identifiers(self) -> Sequence[Tuple[Marker, int, BoundingBox]]:
		"""
		[(marker, dim, bounding_box)]
		"""
		pass

	@property
	@abstractmethod
	def coordinates_order(self) -> Tuple[float, float, float]:
		pass

	@property  # TODO: make so we don´t have to make this a property anymore
	def markers(self) -> List[Marker]:
		"""
		Compatibility layer for Thomas's code

		TODO:
			Refactor Thomas's code so that we dont have to use this anymore
		"""

		return [marker for marker, _, _ in self.identifiers]

	@abstractmethod
	def create(self) -> None:
		pass

	def deform(self) -> None:
		return None


@dataclass(slots=True, frozen=True)
class MeshGenerator:
	"""
	Handles the generation of a rectangle mesh using Gmsh.
	"""

	geometry: Geometry
	options: MeshOptions
	output_dir: Path
	rel_tol: float = 1.0e-1

	def __post_init__(self) -> None:
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def _apply_physical_groups(self) -> None:
		"""
		Identifies boundaries and assigns physical markers.
		Uses Bounding Box logic which is robust for rectangles.

		NOTE: Unttill now the elements are tagged *before* the base shape is deformed!

		NOTE: Maybe for the future modify this to be able to apply tags to different sections of the same element/surface ???
		"""

		def are_bounding_box_equal(
			box: BoundingBox, ref: BoundingBox, order: Tuple[float, float, float], rel_tol: float
		) -> bool:
			return all(numpy.isclose(box[i], ref[i], atol=abs(rel_tol * order[i % 3])) for i in range(6))

		def identify_elements(dim: int) -> Dict[Marker, List[int]]:
			identifiers = [(marker, bbox) for marker, edim, bbox in self.geometry.identifiers if edim == dim]
			group_map = {marker: [] for marker, _ in identifiers}

			for _, tag in gmsh.model.getEntities(dim):
				bbox = gmsh.model.getBoundingBox(dim, tag)

				for marker, ref in identifiers:
					if are_bounding_box_equal(bbox, ref, self.geometry.coordinates_order, self.rel_tol):
						group_map[marker].append(tag)
						break

			return group_map

		def tag_elements(group_map: Dict[Marker, List[int]], dim: int) -> None:
			for marker, tags in [(marker, tags) for marker, tags in group_map.items() if len(tags) != 0]:
				gmsh.model.addPhysicalGroup(dim, tags, marker, name=marker.name)

		gdim = self.geometry.dimension
		fdim = gdim - 1

		# Model
		tag_elements(identify_elements(gdim), gdim)
		# Boundaries
		tag_elements(identify_elements(fdim), fdim)

		return

	def generate(self, filename: str) -> Path:
		"""
		Generates the .msh file. Returns the path to the generated file or None if failed.
		"""

		if not gmsh.is_initialized():
			gmsh.initialize()

		gmsh.clear()
		gmsh.model.add(str(self.geometry))

		self.options.configure_gmsh()

		# Create Geometry
		self.geometry.create()
		gmsh.model.occ.synchronize()

		# Tagging
		self._apply_physical_groups()

		# Generate
		gmsh.model.mesh.generate(self.geometry.dimension)

		# Deform
		self.geometry.deform()

		output_path = self.output_dir / f"{filename}.msh"
		gmsh.write(str(output_path))
		logger.info(f"Gmsh file generated at: {output_path}")

		gmsh.finalize()

		return output_path
