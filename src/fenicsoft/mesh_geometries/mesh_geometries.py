r"""Gmsh mesh generation: geometry definitions, physical-group tagging and generation options.

A :class:`Geometry` lists :class:`Tagger` objects (marker, dimension, identifier); a :class:`MeshGenerator` builds
the OCC model, tags physical groups (id = marker value, name = marker name), meshes and writes the ``.msh``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Sequence, Tuple, Union

import gmsh
import numpy

logger = logging.getLogger(__name__)


class GmshKeys:
	r"""Gmsh option keys as constants, to avoid typos (https://gmsh.info/doc/texinfo/gmsh.html#Mesh-options)."""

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
	SAVE_ALL = "Mesh.SaveAll"


@dataclass(slots=True, frozen=True)
class RefinementZone:
	r"""Local refinement near a marker, as a function of the distance :math:`d` to it.

	.. math::
		h(d) = \begin{cases} h_{min} & d \le d_{min} \\
		\text{linear from } h_{min} \text{ to } h_{max} & d_{min} < d < d_{max} \\
		h_{max} & d \ge d_{max} \end{cases}

	with :math:`h_{max}` the global ``MeshOptions.max_size``.

	Args:
	    marker: Physical group to refine around (its curves and surfaces).
	    min_size: :math:`h_{min}`.
	    dist_min: :math:`d_{min}`.
	    dist_max: :math:`d_{max}`.
	"""

	marker: Marker
	min_size: float
	dist_min: float
	dist_max: float


@dataclass(slots=True, frozen=True)
class MeshOptions:
	r"""Gmsh generation parameters.

	Attributes:
	    min_size: Global ``Mesh.MeshSizeMin``.
	    max_size: Global ``Mesh.MeshSizeMax``.
	    generate_quads: Recombine the 2D (surface) triangles into quadrangles (``Mesh.RecombineAll``,
	        ``Mesh.Algorithm = 8``). It does not produce hexahedra: volumes are not recombined (that needs
	        ``Mesh.Recombine3DAll`` or a transfinite/extruded volume, e.g. via ``extra_opts``), so a 3D mesh becomes
	        mixed (tetrahedra plus pyramids under the quad faces). Quad meshes are hard to load downstream:
	        triangles are recommended.
	    refinements: Local :class:`RefinementZone` rules, combined by a Min field (smallest size wins).
	    extra_opts: Additional Gmsh options ``{key: value}`` (see :class:`GmshKeys` for common keys).
	"""

	min_size: float
	max_size: float
	generate_quads: bool = False
	refinements: List[RefinementZone] = field(default_factory=list)
	extra_opts: Dict[str, Union[float, int]] = field(default_factory=dict)

	def __post_init__(self):
		r"""Check sizes.

		Raises:
		    ValueError: If ``min_size > max_size`` or ``min_size <= 0``.
		"""
		if self.min_size > self.max_size:
			raise ValueError(f"min_size ({self.min_size}) cannot be larger than max_size ({self.max_size})")
		if self.min_size <= 0:
			raise ValueError("Mesh size must be positive.")

	def configure_gmsh(self) -> None:
		r"""Apply the options to the active Gmsh session.

		Raises:
		    ValueError: If Gmsh rejects a key of ``extra_opts``.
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
				raise ValueError(f"Failed to set Gmsh option '{key}': {e}") from e


@dataclass(slots=True, frozen=True)
class BoundingBox:
	r"""Axis-aligned box matched against an entity's bounding box (within ``rel_tol * ref_lengths``).

	Args:
	    x_min: Minimum (x, y, z).
	    x_max: Maximum (x, y, z).
	"""

	x_min: Tuple[float, float, float]
	x_max: Tuple[float, float, float]

	@classmethod
	def from_tuple(cls, t: Tuple[float, float, float, float, float, float]) -> BoundingBox:
		r"""Build from Gmsh's flat ``(xmin, ymin, zmin, xmax, ymax, zmax)``.

		Args:
		    t: Flat bounds, as returned by ``gmsh.model.getBoundingBox``.

		Returns:
		    The bounding box.
		"""
		return cls((t[0], t[1], t[2]), (t[3], t[4], t[5]))

	def is_close_to(self, other: BoundingBox, ref_lengths: Tuple[float, float, float], rel_tol: float) -> bool:
		r"""Return True if every bound matches within ``rel_tol * ref_lengths[i]`` per axis."""
		return all(
			numpy.isclose(self.x_min[i], other.x_min[i], atol=abs(rel_tol * ref_lengths[i]))
			and numpy.isclose(self.x_max[i], other.x_max[i], atol=abs(rel_tol * ref_lengths[i]))
			for i in range(3)
		)


@dataclass(slots=True, frozen=True)
class InBoundingBox:
	r"""Select all entities inside a search box (``gmsh.model.occ.getEntitiesInBoundingBox``).

	Needed after Boolean operations (fragment, cut) that split one logical face into several surfaces.

	Args:
	    x_min, y_min, z_min: Lower corner of the search box.
	    x_max, y_max, z_max: Upper corner of the search box.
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
	) -> InBoundingBox:
		r"""Build the box ``center ± dims/2`` padded by ``eps`` (e.g. a plane with a zero dimension).

		Args:
		    center: Box center :math:`(x, y, z)`.
		    dims: Box sizes along :math:`x, y, z` (0 for a plane).
		    eps: Padding added on every side.

		Returns:
		    The search box.
		"""
		return cls(
			center[0] - dims[0] / 2 - eps,
			center[1] - dims[1] / 2 - eps,
			center[2] - dims[2] / 2 - eps,
			center[0] + dims[0] / 2 + eps,
			center[1] + dims[1] / 2 + eps,
			center[2] + dims[2] / 2 + eps,
		)


@dataclass(slots=True, frozen=True)
class InBoundingBoxExcludingClaimed:
	r"""Like :class:`InBoundingBox`, minus entities already tagged by an earlier Tagger of the same dimension.

	For a "remainder" region whose bounding box equals that of the whole region (an interior notch does not change
	the outer extent), a plain :class:`InBoundingBox` would also catch the sub-features. Ordering constraint: list
	this Tagger *after* the taggers of the sub-features in :attr:`Geometry.identifiers` (taggers are processed in
	list order per dimension).

	Args:
	    x_min, y_min, z_min: Lower corner of the search box.
	    x_max, y_max, z_max: Upper corner of the search box.
	"""

	x_min: float
	y_min: float
	z_min: float
	x_max: float
	y_max: float
	z_max: float


@dataclass(slots=True, frozen=True)
class CenterOfMass:
	r"""Select entities whose center of mass matches (x, y, z) within ``rel_tol * ref_lengths``.

	Args:
	    x: X coordinate.
	    y: Y coordinate.
	    z: Z coordinate.
	"""

	x: float
	y: float
	z: float

	@classmethod
	def from_tuple(cls, t: Tuple[float, float, float]) -> CenterOfMass:
		r"""Build from a 3-tuple.

		Args:
		    t: Coordinates ``(x, y, z)``, as returned by ``gmsh.model.occ.getCenterOfMass``.

		Returns:
		    The center of mass selector.
		"""
		return cls(t[0], t[1], t[2])

	def is_close_to(self, other: CenterOfMass, ref_lengths: Tuple[float, float, float], rel_tol: float) -> bool:
		r"""Return True if each coordinate matches within ``rel_tol * ref_lengths[i]``."""
		return all(
			(
				numpy.isclose(self.x, other.x, atol=abs(rel_tol * ref_lengths[0])),
				numpy.isclose(self.y, other.y, atol=abs(rel_tol * ref_lengths[1])),
				numpy.isclose(self.z, other.z, atol=abs(rel_tol * ref_lengths[2])),
			)
		)


@dataclass(slots=True, frozen=True)
class NumberOfEdges:
	r"""Select entities with exactly ``n`` boundary entities (e.g. a cylinder wall has 2 edges).

	Args:
	    n: Expected number of boundary entities.
	"""

	n: int


@dataclass(slots=True, frozen=True)
class Everything:
	r"""Select all entities of the Tagger's dimension."""

	pass


Identifier = Union[BoundingBox, CenterOfMass, NumberOfEdges, Everything, InBoundingBox, InBoundingBoxExcludingClaimed]
"""General identifier type."""


class Marker(IntEnum):
	r"""Base enum of physical markers (value = physical group id)."""

	pass


@dataclass(slots=True, frozen=True)
class Tagger:
	r"""Tag the entities of one dimension selected by an identifier with a marker.

	Args:
	    marker: Physical marker.
	    dimension: Entity dimension (0 to 3).
	    identifier: Selection rule (:class:`BoundingBox`, :class:`InBoundingBox`, :class:`CenterOfMass`, ...).
	"""

	marker: Marker
	dimension: int
	identifier: Identifier


FieldFunction = Callable[[float, float, float], Tuple[float, float, float]]
"""General type for a field function.

Consists of a function that takes as an argument coordinates (x, y, z)
and returns a vector under the form (x, y, z).
"""


@dataclass(slots=True, frozen=True)
class Geometry(ABC):
	r"""Abstract geometry: dimension, taggers of the physical groups and reference lengths for tolerances."""

	dimension: ClassVar[int]

	@property
	@abstractmethod
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers, processed in list order per dimension.

		Returns:
		    Sequence of :class:`Tagger`.
		"""
		pass

	@property
	@abstractmethod
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return the (x, y, z) reference lengths scaling the matching tolerance."""
		pass

	@property  # TODO: make so we don´t have to make this a property anymore
	def markers(self) -> Sequence[Marker]:
		r"""Return the markers of :attr:`identifiers` (compatibility layer)."""
		return [tagger.marker for tagger in self.identifiers]

	@property
	def fields(self) -> Dict[str, FieldFunction]:
		r"""Return the nodal fields ``{name: f(x, y, z) -> (vx, vy, vz)}`` written with the mesh (none by default)."""
		return {}


@dataclass(slots=True, frozen=True)
class MeshGenerator(ABC):
	r"""Build, tag, mesh and write a :class:`Geometry` with Gmsh; use as a context manager.

	Args:
	    geometry: Geometry to mesh.
	    options: Gmsh parameters.
	    output_dir: Directory of the ``.msh`` (created if missing).
	    rel_tol: Relative tolerance of the geometric matching.
	"""

	geometry: Geometry
	options: MeshOptions
	output_dir: Path
	rel_tol: float = 1.0e-2

	@abstractmethod
	def initialize(self) -> None:
		r"""Build the OCC geometry in the current Gmsh model."""
		pass

	def deform(self) -> None:
		r"""Move mesh nodes after meshing (optional, no-op by default)."""
		return None

	def __post_init__(self) -> None:
		r"""Create ``output_dir``."""
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def __enter__(self):
		r"""Initialize Gmsh and apply :attr:`options`."""
		gmsh.initialize()
		self.options.configure_gmsh()

		return self

	def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any):
		r"""Finalize Gmsh."""
		gmsh.finalize()

	def _apply_physical_groups(self) -> None:
		r"""Create one physical group per marker and dimension from :attr:`Geometry.identifiers`.

		Tags are applied before :meth:`deform`, i.e. on the undeformed shape.

		Raises:
		    ValueError: If an identifier matches no entity.
		"""

		def identify_elements(dim: int) -> Dict[Marker, List[int]]:
			identifiers = [
				(tagger.marker, tagger.identifier) for tagger in self.geometry.identifiers if tagger.dimension == dim
			]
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

					case InBoundingBoxExcludingClaimed():
						# Same spatial lookup as InBoundingBox, but excluding any tag
						# already claimed by an earlier Tagger of this dimension --
						# see the identifier's own docstring for why this is needed
						# (a "remainder" region's own bounding box coincides with a
						# larger region's, so a plain InBoundingBox query would also
						# match the smaller, already-tagged sub-features within it).
						tags_in_box = gmsh.model.occ.getEntitiesInBoundingBox(
							ref.x_min, ref.y_min, ref.z_min, ref.x_max, ref.y_max, ref.z_max, dim
						)
						already_claimed = {tag for tags in group_map.values() for tag in tags}
						group_map[marker].extend([t[1] for t in tags_in_box if t[1] not in already_claimed])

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

	def _set_fields(self) -> Dict[str, int]:
		r"""Create one Gmsh nodal view per :attr:`Geometry.fields` entry.

		Returns:
		    ``{field name: view tag}``.
		"""
		node_tags, coords, _ = gmsh.model.mesh.getNodes(returnParametricCoord=False)

		field_index: Dict[str, int] = {}

		for f_name, f_func in self.geometry.fields.items():
			view_tag = gmsh.view.add(f_name)
			data = []
			for i in range(len(node_tags)):
				data.extend(f_func(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]))

			gmsh.view.addHomogeneousModelData(
				view_tag,
				0,
				str(self.geometry),
				"NodeData",
				node_tags,
				data,
			)

			field_index[f_name] = view_tag

		return field_index

	def _configure_mesh_fields(self) -> None:
		r"""Set the background size field: one Distance + Threshold per :class:`RefinementZone`, combined by Min.

		The Distance field is computed to the marker's curves (``CurvesList``, dim 1) and surfaces
		(``SurfacesList``, dim 2). Zones whose marker has no curve or surface physical group are skipped with a
		warning.
		"""
		if not self.options.refinements:
			return

		field_ids = []
		list_option_by_dim = {1: "CurvesList", 2: "SurfacesList"}

		for zone in self.options.refinements:
			entities_by_dim: Dict[int, List[int]] = {}
			for dim in list_option_by_dim:
				# Only query the dimensions where the marker exists ("Physical Group does not exist" otherwise)
				available_tags = [tag for _, tag in gmsh.model.getPhysicalGroups(dim)]

				if zone.marker.value in available_tags:
					tags = gmsh.model.getEntitiesForPhysicalGroup(dim, zone.marker.value)
					if len(tags) > 0:
						entities_by_dim[dim] = [int(t) for t in tags]

			if not entities_by_dim:
				logger.warning(f"No entities found for refinement marker: {zone.marker.name}")
				continue

			# Distance to the marker's curves and/or surfaces
			d_field = gmsh.model.mesh.field.add("Distance")
			for dim, tags in entities_by_dim.items():
				gmsh.model.mesh.field.setNumbers(d_field, list_option_by_dim[dim], tags)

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

		return

	def generate(self, mesh_stem_name: str) -> Path:
		r"""Build, tag, refine, mesh, deform and write ``output_dir/<mesh_stem_name>.msh``.

		Field views are appended to the same ``.msh`` file (no separate view file is written).

		Args:
		    mesh_stem_name: File name without extension.

		Returns:
		    Path of the ``.msh`` file.
		"""
		gmsh.model.add(str(self.geometry))

		self.initialize()
		gmsh.model.occ.synchronize()

		self._apply_physical_groups()

		# Fields for local refinement
		self._configure_mesh_fields()

		# Generate
		gmsh.model.mesh.generate(self.geometry.dimension)

		field_indexes = self._set_fields()
		self.deform()

		output_path = self.output_dir / f"{mesh_stem_name}.msh"
		gmsh.write(str(output_path))
		logger.info(f"Gmsh mesh file generated at: {output_path}")

		for field_name, view_tag in field_indexes.items():
			gmsh.view.write(view_tag, str(output_path), append=True)
			logger.info(f"Gmsh view '{field_name}' appended to: {output_path}")

		return output_path
