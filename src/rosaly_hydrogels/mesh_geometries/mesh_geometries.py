from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import ClassVar, Dict, List, Sequence, Tuple, Union

import gmsh
import numpy

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class GmshKeys:
	"""Namespace for valid Gmsh option keys to avoid typo errors."""

	TERMINAL = "General.Terminal"
	THREADS = "General.NumThreads"
	ALGORITHM_2D = "Mesh.Algorithm"
	ALGORITHM_3D = "Mesh.Algorithm3D"
	SCALING_FACTOR = "Mesh.MeshSizeFactor"
	SIZE_CURVATURE = "Mesh.MeshSizeFromCurvature"
	SIZE_BOUNDARY = "Mesh.MeshSizeExtendFromBoundary"
	OPTIMIZE = "Mesh.OptimizeNetgen"
	OPTIMIZE_NETGEN = "Mesh.OptimizeNetgen"
	SMOOTHING = "Mesh.Smoothing"
	MSH_VERSION = "Mesh.MshFileVersion"
	BINARY = "Mesh.Binary"


@dataclass(slots=True, frozen=True)
class MeshOptions:
	"""
	Configuration container for Gmsh generation parameters.

	Attributes:
		min_size (float): Global minimum mesh element size (Mesh.MeshSizeMin).
		max_size (float): Global maximum mesh element size (Mesh.MeshSizeMax).
		generate_quads (bool): If True, recombines triangles to generate quadrilaterals (2D)
					or prisms/hexahedra (3D). Defaults to False. it is hard to load the quads.
					try forcing a "Transfinite"	(structured grid) algorithm in Gmsh but triangles are recommended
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
	extra_opts: Dict[str, Union[float, int]] = field(default_factory=dict)

	def __post_init__(self):
		"""Validates options after initialization."""

		if self.min_size > self.max_size:
			raise ValueError(f"min_size ({self.min_size}) cannot be larger than max_size ({self.max_size})")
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


@dataclass(slots=True, frozen=True)
class BoundingBox:
	x_min: Tuple[float, float, float]
	x_max: Tuple[float, float, float]

	@classmethod
	def from_tuple(cls, t: Tuple[float, float, float, float, float, float]) -> BoundingBox:
		return cls((t[0], t[1], t[2]), (t[3], t[4], t[5]))

	def is_close_to(self, other: BoundingBox, ref_lengths: Tuple[float, float, float], rel_tol: float) -> bool:
		return all(
			numpy.isclose(self.x_min[i], other.x_min[i], atol=abs(rel_tol * ref_lengths[i]))
			and numpy.isclose(self.x_max[i], other.x_max[i], atol=abs(rel_tol * ref_lengths[i]))
			for i in range(3)
		)


@dataclass(slots=True, frozen=True)
class CenterOfMass:
	x: float
	y: float
	z: float

	@classmethod
	def from_tuple(cls, t: Tuple[float, float, float]) -> CenterOfMass:
		return cls(t[0], t[1], t[2])

	def is_close_to(self, other: CenterOfMass, ref_lengths: Tuple[float, float, float], rel_tol: float) -> bool:
		return all(
			(
				numpy.isclose(self.x, other.x, atol=abs(rel_tol * ref_lengths[0])),
				numpy.isclose(self.y, other.y, atol=abs(rel_tol * ref_lengths[1])),
				numpy.isclose(self.z, other.z, atol=abs(rel_tol * ref_lengths[2])),
			)
		)


@dataclass(slots=True, frozen=True)
class NumberOfEdges:
	"""
	Number of edges this surface has (dim - 1)
	"""

	n: int


@dataclass(slots=True, frozen=True)
class Everything:
	pass


Identifier = Union[BoundingBox, CenterOfMass, NumberOfEdges, Everything]


class Marker(IntEnum):
	"""
	Base class for mesh markers
	"""

	pass


@dataclass(slots=True, frozen=True)
class Geometry(ABC):
	"""
	TODO: format the documentation so that it is compatible with Sphynx Autodoc

	dimension: Dimension of the object:
					Has to be defined by the subclass
	identifiers: List of elements and their corresponding bounding box (before deformation):
					Has to be defined by the subclass
	coordinates_order: Tuple of order of magnitude the object is is the three charthesian directions:
					Has to be defined by the subclass
	markers: Compatibility layer for Thomas's code (preferably do not use..)
	create: Function that executes all the gmsh commands to create the initial geometry:
					Has to be defined by the subclass
	deform: Function that executes all the gmsh commands to deform the initial geometry
	"""

	dimension: ClassVar[int]

	@property
	@abstractmethod
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""
		[(marker, dim, bounding_box)]
		"""
		pass

	@property
	@abstractmethod
	def ref_lengths(self) -> Tuple[float, float, float]:
		pass

	@property  # TODO: make so we don´t have to make this a property anymore
	def markers(self) -> List[Marker]:
		"""
		Compatibility layer for Thomas's code

		TODO:
			Refactor Thomas's code so that we dont have to use this anymore
		"""

		return [marker for marker, _, _ in self.identifiers]


@dataclass(slots=True, frozen=True)
class MeshGenerator(ABC):
	"""
	Handles the generation of a rectangle mesh using Gmsh.
	"""

	geometry: Geometry
	options: MeshOptions
	output_dir: Path
	rel_tol: float = 1.0e-2

	@abstractmethod
	def initialize(self) -> None:
		pass

	def deform(self) -> None:
		return None

	def __post_init__(self) -> None:
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def __enter__(self):
		gmsh.initialize()
		return self

	def __exit__(self, exc_type, exc_val, exc_tb):
		gmsh.finalize()

	def _apply_physical_groups(self) -> None:
		"""
		Identifies boundaries and assigns physical markers.
		Uses Bounding Box logic which is robust for rectangles.

		NOTE: Unttill now the elements are tagged *before* the base shape is deformed!

		NOTE: Maybe for the future modify this to be able to apply tags to different sections of same element/surface
		"""

		def identify_elements(dim: int) -> Dict[Marker, List[int]]:
			identifiers = [(marker, ref) for marker, edim, ref in self.geometry.identifiers if edim == dim]
			group_map: Dict[Marker, List[int]] = {marker: [] for marker, _ in identifiers}
			entities = gmsh.model.getEntities(dim)

			for marker, ref in identifiers:
				for _, tag in entities:
					match ref:
						case BoundingBox():
							bbox = BoundingBox.from_tuple(gmsh.model.occ.getBoundingBox(dim, tag))
							matched = bbox.is_close_to(ref, self.geometry.ref_lengths, self.rel_tol)
						case CenterOfMass():
							com = CenterOfMass.from_tuple(gmsh.model.occ.getCenterOfMass(dim, tag))
							matched = com.is_close_to(ref, self.geometry.ref_lengths, self.rel_tol)
						case NumberOfEdges():
							edges = gmsh.model.getBoundary([(dim, tag)])
							matched = NumberOfEdges(len(edges)) == ref
						case Everything():
							matched = True
						case _:
							raise ValueError(
								f'The reference (here of type "{type(ref)}") should be a valid Identifier: {Identifier}'
							)

					if matched:
						group_map[marker].append(tag)
						break
				else:
					raise ValueError(f"Couldn't match the identifier: {marker.name} - {ref} ({dim})")

			return group_map

		def tag_elements(group_map: Dict[Marker, List[int]], dim: int) -> None:
			for marker, tags in [(marker, tags) for marker, tags in group_map.items() if len(tags) != 0]:
				gmsh.model.addPhysicalGroup(dim, tags, marker, name=marker.name)

		for dim in range(self.geometry.dimension + 1):
			tag_elements(identify_elements(dim), dim)

		return

	def generate(self, filename: Path) -> Path:
		"""
		Generates the .msh file. Returns the path to the generated file or None if failed.
		"""

		gmsh.model.add(str(self.geometry))

		self.options.configure_gmsh()

		# Create Geometry
		self.initialize()
		gmsh.model.occ.synchronize()

		# Tagging
		self._apply_physical_groups()

		# Generate
		gmsh.model.mesh.generate(self.geometry.dimension)

		# Deform
		self.deform()

		output_path = self.output_dir / f"{filename}.msh"
		gmsh.write(str(output_path))
		logger.info(f"Gmsh file generated at: {output_path}")

		return output_path
