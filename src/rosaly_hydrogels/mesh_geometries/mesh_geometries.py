"""Mesh generation infrastructure for ROSALY.

This module provides the abstract base classes and configuration containers
for geometric modeling and Gmsh-based mesh generation, including robust
physical group tagging via geometric identifiers.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Sequence, Tuple, Union

import gmsh
import numpy

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class GmshKeys:
	"""Namespace for valid Gmsh option keys to avoid typo errors.

	see https://gmsh.info/doc/texinfo/gmsh.html#Mesh-options.
	"""

	TERMINAL = "General.Terminal"
	GEOMETRY_TOLERANCE = "Geometry.Tolerance"
	THREADS = "General.NumThreads"
	ALGORITHM_2D = "Mesh.Algorithm"
	ALGORITHM_3D = "Mesh.Algorithm3D"
	SCALING_FACTOR = "Mesh.MeshSizeFactor"
	SIZE_CURVATURE = "Mesh.MeshSizeFromCurvature"
	SIZE_BOUNDARY = "Mesh.MeshSizeExtendFromBoundary"
	OPTIMIZE = "Mesh.Optimize"
	OPTIMIZE_NETGEN = "Mesh.OptimizeNetgen"
	SMOOTHING = "Mesh.Smoothing"
	MSH_VERSION = "Mesh.MshFileVersion"
	BINARY = "Mesh.Binary"


@dataclass(slots=True, frozen=True)
class RefinementZone:
	"""Configuration for local mesh refinement near a specific marker.

	This class defines a spatial refinement zone based on a distance gradient.
	The element size will be ``min_size`` for any distance up to ``dist_min``
	from the target marker, then linearly interpolate up to the global
	maximum size at ``dist_max``.

	.. code-block:: text

				Size
				^
		global  |           __________
		max_size|          /
				|         /
		min_size|________/
				|
				+--------+--------+---> Distance
					dist_min  dist_max

	Args:
	    marker (Marker): The physical group marker to refine around.
	    min_size (float): The target element size within the immediate vicinity.
	    dist_min (float): Distance from the marker where ``min_size`` is constant.
	    dist_max (float): Distance from the marker where refinement ends.

	"""

	marker: Marker
	min_size: float
	dist_min: float
	dist_max: float


@dataclass(slots=True, frozen=True)
class MeshOptions:
	"""Configuration container for Gmsh generation parameters.

	Attributes:
		min_size (float): Global minimum mesh element size (Mesh.MeshSizeMin).
		max_size (float): Global maximum mesh element size (Mesh.MeshSizeMax).
		generate_quads (bool): If True, recombines triangles to generate quadrilaterals (2D)
					or prisms/hexahedra (3D). Defaults to False. it is hard to load the quads.
					try forcing a "Transfinite"	(structured grid) algorithm in Gmsh but triangles are recommended
		refinements (List[RefinementZone]): A list of local refinement rules applied
					to specific geometric markers. These are combined using a Min field to
					ensure the smallest requested size is always respected.
		extra_opts (Dict[str, float]): A dictionary of additional Gmsh option keys and values.

			**Common 'extra_opts' keys:**

			* General Settings:
				- "General.Terminal": 1 to show output in console, 0 to hide.
				- "General.NumThreads": Number of threads for parallel meshing (e.g., 4).

			* Mesh Generation Algorithms (2D):
				- "Mesh.Algorithm":
					1: MeshAdapt, 2: Automatic, 5: Delaunay, 6: Frontal-Delaunay,
					8: Frontal-Delaunay for Quads.

			* Mesh Generation Algorithms (3D):
				- "Mesh.Algorithm3D":
					1: Delaunay, 4: Frontal, 10: HXT (Parallel Delaunay).

			* Refinement & Sizing:
				- "Mesh.MeshSizeFactor": Global scaling factor (default 1.0).
				- "Mesh.MeshSizeFromCurvature": 0 (off) or >0 (number of elements per 2*pi).
				- "Mesh.MeshSizeExtendFromBoundary": 0 (off) or 1 (on).

			* Optimization (Smoothing):
				- "Mesh.Optimize": 1 to enable specific tetrahedral optimizer.
				- "Mesh.OptimizeNetgen": 1 to enable Netgen optimizer (high quality).
				- "Mesh.Smoothing": Number of smoothing steps (int, e.g., 10).

			* File Output:
				- "Mesh.MshFileVersion": File format version (e.g., 2.2 for legacy, 4.1 for modern).
				- "Mesh.Binary": 1 to write binary .msh files (smaller), 0 for ASCII.

	"""

	min_size: float
	max_size: float
	generate_quads: bool = False
	refinements: List[RefinementZone] = field(default_factory=list)
	extra_opts: Dict[str, Union[float, int]] = field(default_factory=dict)

	def __post_init__(self):
		"""Validate options after initialization."""
		if self.min_size > self.max_size:
			raise ValueError(f"min_size ({self.min_size}) cannot be larger than max_size ({self.max_size})")
		if self.min_size <= 0:
			raise ValueError("Mesh size must be positive.")

	def configure_gmsh(self) -> None:
		"""Apply these options to the active Gmsh session.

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
	"""Define a 3D axial bounding box for element identification.

	Args:
	    x_min (Tuple[float, float, float]): Minimum (x, y, z) coordinates.
	    x_max (Tuple[float, float, float]): Maximum (x, y, z) coordinates.

	"""

	x_min: Tuple[float, float, float]
	x_max: Tuple[float, float, float]

	@classmethod
	def from_tuple(cls, t: Tuple[float, float, float, float, float, float]) -> BoundingBox:
		"""Create a BoundingBox from a flat 6-element tuple."""
		return cls((t[0], t[1], t[2]), (t[3], t[4], t[5]))

	def is_close_to(self, other: BoundingBox, ref_lengths: Tuple[float, float, float], rel_tol: float) -> bool:
		"""Check if two bounding boxes are equivalent within a relative tolerance."""
		return all(
			numpy.isclose(self.x_min[i], other.x_min[i], atol=abs(rel_tol * ref_lengths[i]))
			and numpy.isclose(self.x_max[i], other.x_max[i], atol=abs(rel_tol * ref_lengths[i]))
			for i in range(3)
		)


@dataclass(slots=True, frozen=True)
class InBoundingBox:
	"""Identify all entities within a specific 3D axial bounding box.

	This identifier is essential for geometries involving Boolean operations (e.g., fragment,
	cut) where a single logical boundary face is split into multiple geometric surfaces.
	It performs a spatial search using ``gmsh.model.getEntitiesInBoundingBox``.

	Args:
	    x_min, y_min, z_min (float): Lower-bound coordinates of the search volume.
	    x_max, y_max, z_max (float): Upper-bound coordinates of the search volume.
	"""

	x_min: float
	y_min: float
	z_min: float
	x_max: float
	y_max: float
	z_max: float

	@classmethod
	def from_center_and_dims(
		cls, center: Tuple[float, float, float], dims: Tuple[float, float, float], eps: float = 1e-6
	):
		"""Helper to create a box around a plane or point with a small tolerance."""
		return cls(
			center[0] - dims[0] / 2 - eps,
			center[1] - dims[1] / 2 - eps,
			center[2] - dims[2] / 2 - eps,
			center[0] + dims[0] / 2 + eps,
			center[1] + dims[1] / 2 + eps,
			center[2] + dims[2] / 2 + eps,
		)


@dataclass(slots=True, frozen=True)
class CenterOfMass:
	"""Represent the center of mass of a geometric entity.

	Args:
	    x (float): X coordinate.
	    y (float): Y coordinate.
	    z (float): Z coordinate.

	"""

	x: float
	y: float
	z: float

	@classmethod
	def from_tuple(cls, t: Tuple[float, float, float]) -> CenterOfMass:
		"""Create a CenterOfMass from a 3-element tuple."""
		return cls(t[0], t[1], t[2])

	def is_close_to(self, other: CenterOfMass, ref_lengths: Tuple[float, float, float], rel_tol: float) -> bool:
		"""Check if two centers of mass are equivalent within a relative tolerance."""
		return all(
			(
				numpy.isclose(self.x, other.x, atol=abs(rel_tol * ref_lengths[0])),
				numpy.isclose(self.y, other.y, atol=abs(rel_tol * ref_lengths[1])),
				numpy.isclose(self.z, other.z, atol=abs(rel_tol * ref_lengths[2])),
			)
		)


@dataclass(slots=True, frozen=True)
class NumberOfEdges:
	"""Identify a surface by its number of boundary edges.

	Args:
	    n (int): Expected number of edges.

	"""

	n: int


@dataclass(slots=True, frozen=True)
class Everything:
	"""Identify all entities of a given dimension."""

	pass


Identifier = Union[BoundingBox, CenterOfMass, NumberOfEdges, Everything, InBoundingBox]


class Marker(IntEnum):
	"""Base class for mesh physical markers."""

	pass


@dataclass(slots=True, frozen=True)
class Geometry(ABC):
	"""Abstract base class for geometric definitions.

	Subclasses must define the topological dimension, identification
	logic for physical groups, and reference lengths for tolerances.
	"""

	dimension: ClassVar[int]

	@property
	@abstractmethod
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return a mapping of markers to geometric identifiers."""
		pass

	@property
	@abstractmethod
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Return the characteristic lengths used for tolerance calculations."""
		pass

	@property  # TODO: make so we don´t have to make this a property anymore
	def markers(self) -> List[Marker]:
		"""Return the list of markers associated with the geometry.

		Note:
		    This property serves as a compatibility layer and may be
		    refactored in future versions.

		"""
		return [marker for marker, _, _ in self.identifiers]


@dataclass(slots=True, frozen=True)
class MeshGenerator(ABC):
	"""Handle the generation and deformation of meshes using Gmsh.

	Args:
	    geometry (Geometry): Geometric primitive to mesh.
	    options (MeshOptions): Gmsh configuration parameters.
	    output_dir (Path): Directory where the .msh file will be saved.
	    rel_tol (float): Relative tolerance for geometric matching.

	"""

	geometry: Geometry
	options: MeshOptions
	output_dir: Path
	rel_tol: float = 1.0e-2

	@abstractmethod
	def initialize(self) -> None:
		"""Build the initial geometry in the Gmsh model."""
		pass

	def deform(self) -> None:
		"""Apply geometric deformations to the mesh nodes."""
		return None

	def __post_init__(self) -> None:
		"""Ensure the output directory exists."""
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def __enter__(self):
		"""Initialize the Gmsh API context."""
		gmsh.initialize()
		return self

	def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any):
		"""Finalize the Gmsh API context."""
		gmsh.finalize()

	def _apply_physical_groups(self) -> None:
		"""Identify boundaries and assigns physical markers.

		Uses Bounding Box logic which is robust for rectangles.

		Note:
			Unttill now the elements are tagged *before* the base shape is deformed!
			Maybe for the future modify this to be able to apply tags to different sections of same element/surface
		"""

		def identify_elements(dim: int) -> Dict[Marker, List[int]]:
			identifiers = [(marker, ref) for marker, edim, ref in self.geometry.identifiers if edim == dim]
			group_map: Dict[Marker, List[int]] = {marker: [] for marker, _ in identifiers}

			entities = gmsh.model.getEntities(dim)

			for marker, ref in identifiers:
				match ref:
					case InBoundingBox():
						# Direct lookup of all entities in the spatial range
						tags_in_box = gmsh.model.occ.getEntitiesInBoundingBox(
							ref.x_min, ref.y_min, ref.z_min, ref.x_max, ref.y_max, ref.z_max, dim
						)
						group_map[marker].extend([t[1] for t in tags_in_box])

					case BoundingBox():
						for _, tag in entities:
							bbox = BoundingBox.from_tuple(gmsh.model.occ.getBoundingBox(dim, tag))
							if bbox.is_close_to(ref, self.geometry.ref_lengths, self.rel_tol):
								group_map[marker].append(tag)

					case CenterOfMass():
						for _, tag in entities:
							com = CenterOfMass.from_tuple(gmsh.model.occ.getCenterOfMass(dim, tag))
							if com.is_close_to(ref, self.geometry.ref_lengths, self.rel_tol):
								group_map[marker].append(tag)

					case NumberOfEdges():
						for _, tag in entities:
							edges = gmsh.model.getBoundary([(dim, tag)])
							if NumberOfEdges(len(edges)) == ref:
								group_map[marker].append(tag)

					case Everything():
						group_map[marker].extend([t[1] for t in entities])

				# Validation: Ensure we found something
				if not group_map[marker]:
					raise ValueError(f"Couldn't match the identifier: {marker.name} - {ref} ({dim})")

			return group_map

		def tag_elements(group_map: Dict[Marker, List[int]], dim: int) -> None:
			for marker, tags in [(marker, tags) for marker, tags in group_map.items() if len(tags) != 0]:
				gmsh.model.addPhysicalGroup(dim, list(set(tags)), marker, name=marker.name)  # set avoids duplicates

		for dim in range(self.geometry.dimension + 1):
			tag_elements(identify_elements(dim), dim)

		return

	def _configure_mesh_fields(self) -> None:
		"""Applies all refinement zones and combines them using a Min field."""
		if not self.options.refinements:
			return

		field_ids = []
		for zone in self.options.refinements:
			entities = []
			# dim 1 = Curves (Edges), dim 2 = Surfaces
			for dim in [1, 2]:
				# FIX: Check if this marker was actually assigned to this dimension
				# to avoid "Physical Group does not exist" errors.
				physical_groups = gmsh.model.getPhysicalGroups(dim)
				available_tags = [tag for _, tag in physical_groups]

				if zone.marker.value in available_tags:
					tags = gmsh.model.getEntitiesForPhysicalGroup(dim, zone.marker.value)
					entities.extend(tags)

			if not entities:
				logger.warning(f"No entities found for refinement marker: {zone.marker.name}")
				continue

			# Create Distance field
			d_field = gmsh.model.mesh.field.add("Distance")
			# Ensure we pass the list of surface/curve tags
			gmsh.model.mesh.field.setNumbers(d_field, "SurfacesList", [t for t in entities])

			# Create Threshold field (Size Gradient)
			t_field = gmsh.model.mesh.field.add("Threshold")
			gmsh.model.mesh.field.setNumber(t_field, "InField", d_field)
			gmsh.model.mesh.field.setNumber(t_field, "SizeMin", zone.min_size)
			gmsh.model.mesh.field.setNumber(t_field, "SizeMax", self.options.max_size)
			gmsh.model.mesh.field.setNumber(t_field, "DistMin", zone.dist_min)
			gmsh.model.mesh.field.setNumber(t_field, "DistMax", zone.dist_max)

			field_ids.append(t_field)

		if field_ids:
			# Combine all fields and keep the minimum size
			min_field = gmsh.model.mesh.field.add("Min")
			gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", field_ids)
			gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

	def generate(self, mesh_stem_name: str) -> Path:
		"""Generate the .msh file.

		Args:
		    mesh_stem_name (str): The name of the output file (without extension).

		Returns:
		    Path: The path to the generated .msh file.

		"""
		gmsh.model.add(str(self.geometry))

		self.options.configure_gmsh()

		# Create Geometry
		self.initialize()
		gmsh.model.occ.synchronize()

		# Tagging
		self._apply_physical_groups()

		# Fields for local refinement
		self._configure_mesh_fields()

		# Generate
		gmsh.model.mesh.generate(self.geometry.dimension)

		# Deform
		self.deform()

		output_path = self.output_dir / f"{mesh_stem_name}.msh"
		gmsh.write(str(output_path))
		logger.info(f"Gmsh file generated at: {output_path}")

		return output_path
