"""Unit tests for the mesh generation infrastructure.

This module validates the data containers for mesh options and the
logic for geometric identifiers (BoundingBox, CenterOfMass).
Validates the Gmsh context management and the physical group tagging
mechanism using a mock concrete geometry.
"""

from pathlib import Path
from typing import Sequence, Tuple

import gmsh
import pytest

from fenicsoft.mesh_geometries.mesh_geometries import (
	BoundingBox,
	CenterOfMass,
	Everything,
	Geometry,
	InBoundingBox,
	Marker,
	MeshGenerator,
	MeshOptions,
	RefinementZone,
	Tagger,
)


def test_mesh_options_validation() -> None:
	"""Verify that MeshOptions raises errors for invalid size parameters."""
	with pytest.raises(ValueError, match="cannot be larger than max_size"):
		MeshOptions(min_size=10.0, max_size=1.0)

	with pytest.raises(ValueError, match="must be positive"):
		MeshOptions(min_size=-1.0, max_size=1.0)


def test_bounding_box_logic() -> None:
	"""Verify the comparison logic of BoundingBox objects."""
	bbox1 = BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
	bbox2 = BoundingBox((0.001, 0.0, 0.0), (1.001, 1.0, 1.0))

	ref_lengths = (1.0, 1.0, 1.0)

	assert bbox1.is_close_to(bbox2, ref_lengths, rel_tol=0.1)

	assert not bbox1.is_close_to(bbox2, ref_lengths, rel_tol=0.0001)


def test_center_of_mass_from_tuple() -> None:
	"""Verify CenterOfMass initialization from Gmsh-style tuples."""
	com = CenterOfMass.from_tuple((1.5, 2.5, 3.5))
	assert com.x == 1.5
	assert com.y == 2.5
	assert com.z == 3.5


def test_mesh_options_invalid_extra_opt() -> None:
	"""Trigger ValueError for invalid Gmsh option keys."""
	gmsh.initialize()
	try:
		opts = MeshOptions(min_size=1.0, max_size=2.0, extra_opts={"Invalid.Key": 1.0})
		with pytest.raises(ValueError, match="Failed to set Gmsh option"):
			opts.configure_gmsh()
	finally:
		gmsh.finalize()


def test_in_bounding_box_from_center() -> None:
	"""Verify the center-and-dims helper for bounding boxes."""
	bbox = InBoundingBox.from_center_and_dims((0, 0, 0), (2, 2, 2), eps=0.1)
	assert bbox.x_min == -1.1
	assert bbox.x_max == 1.1


def test_geometry_markers_property() -> None:
	"""Verify the markers compatibility property."""
	from fenicsoft.mesh_geometries.mesh_geometries import Geometry

	class LocalMarker(Marker):
		TEST_DOMAIN = 1

	class LocalGeometry(Geometry):
		dimension = 2

		@property
		def identifiers(self) -> Sequence[Tagger]:
			return [Tagger(LocalMarker.TEST_DOMAIN, 2, Everything())]

		@property
		def ref_lengths(self) -> Tuple[float, float, float]:
			return (1.0, 1.0, 1.0)

	geom = LocalGeometry()
	assert LocalMarker.TEST_DOMAIN in geom.markers


def test_abstract_base_class_coverage(tmp_path: Path):
	"""Trigger the 'pass' statements in abstract methods."""

	class CoverageGeometry(Geometry):
		dimension = 3

		@property
		def identifiers(self):
			return super().identifiers

		@property
		def ref_lengths(self):
			return super().ref_lengths

	class CoverageGenerator(MeshGenerator):
		def initialize(self):
			return super().initialize()

	geom = CoverageGeometry()
	_ = geom.identifiers
	_ = geom.ref_lengths

	gen = CoverageGenerator(geom, None, tmp_path)  # type: ignore
	gen.initialize()


def test_mesh_generator_unmatched_identifier_error(tmp_path: Path) -> None:
	"""Trigger ValueError when an identifier matches no entities."""

	class FailMarker(Marker):
		VOID = 99

	class FailGeometry(Geometry):
		dimension = 2

		@property
		def identifiers(self) -> Sequence[Tagger]:
			return [Tagger(FailMarker.VOID, 2, CenterOfMass(10.0, 10.0, 10.0))]

		@property
		def ref_lengths(self):
			return (1.0, 1.0, 1.0)

	class MockGen(MeshGenerator):
		def initialize(self) -> None:
			import gmsh

			gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)

	options = MeshOptions(min_size=0.1, max_size=0.1)

	with MockGen(FailGeometry(), options, tmp_path) as generator:
		with pytest.raises(ValueError, match="Couldn't match the identifier: VOID"):
			generator.generate("fail_test")


class MockMarker(Marker):
	"""Simple markers for testing."""

	DOMAIN = 1
	UNUSED = 99


class MockGeometry(Geometry):
	"""A simple 1x1 square geometry for integration testing."""

	dimension = 2

	@property
	def identifiers(self) -> Sequence[Tagger]:
		"""Define identifiers."""
		return [Tagger(MockMarker.DOMAIN, 2, Everything())]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Define ref_lengths."""
		return (1.0, 1.0, 0.0)


class MockGenerator(MeshGenerator):
	"""Concrete generator for MockGeometry."""

	def initialize(self) -> None:
		"""Initialize."""
		gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)


def test_mesh_generator_context_management(tmp_path: Path) -> None:
	"""Verify that the generator correctly initializes and finalizes Gmsh.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	options = MeshOptions(min_size=0.1, max_size=0.1)
	geom = MockGeometry()

	with MockGenerator(geom, options, tmp_path) as generator:
		msh_file = generator.generate("test_output")

		assert msh_file.exists()
		groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(groups) > 0
		assert groups[0][1] == MockMarker.DOMAIN.value


def test_mesh_options_configure_gmsh_integration() -> None:
	"""Verify that MeshOptions correctly sets numbers in the Gmsh API."""
	gmsh.initialize()
	try:
		opts = MeshOptions(min_size=0.05, max_size=0.5, generate_quads=True)
		opts.configure_gmsh()

		assert gmsh.option.getNumber("Mesh.MeshSizeMin") == 0.05
		assert gmsh.option.getNumber("Mesh.MeshSizeMax") == 0.5
		assert gmsh.option.getNumber("Mesh.RecombineAll") == 1
	finally:
		gmsh.finalize()


def test_mesh_generator_unmatched_identifier(tmp_path: Path) -> None:
	"""Trigger ValueError when an identifier matches nothing."""
	options = MeshOptions(min_size=0.1, max_size=0.1)

	class BrokenGeometry(MockGeometry):
		@property
		def identifiers(self) -> Sequence[Tagger]:  # type: ignore
			return [Tagger(MockMarker.DOMAIN, 2, BoundingBox((10, 10, 10), (11, 11, 11)))]

	with MockGenerator(BrokenGeometry(), options, tmp_path) as generator:
		with pytest.raises(ValueError, match="Couldn't match the identifier"):
			generator.generate("fail_test")


def test_mesh_generator_unrecognized_identifier_falls_through(tmp_path: Path) -> None:
	"""Trigger the match-statement fallthrough for an identifier type handled by no case.

	`Identifier` is a `Union` of `BoundingBox`, `CenterOfMass`, `NumberOfEdges`,
	`Everything` and `InBoundingBox`, but nothing prevents a caller from
	constructing a `Tagger` with some other object at runtime. When that
	happens, none of the `match`/`case` branches (including the final
	`case Everything():`) match, so control falls straight through to the
	"couldn't match" check with an empty `group_map` entry.
	"""
	options = MeshOptions(min_size=0.1, max_size=0.1)

	class UnknownIdentifier:
		"""A stand-in identifier type that is not part of the `Identifier` union."""

	class BrokenGeometry(MockGeometry):
		@property
		def identifiers(self) -> Sequence[Tagger]:  # type: ignore
			return [Tagger(MockMarker.DOMAIN, 2, UnknownIdentifier())]  # type: ignore

	with MockGenerator(BrokenGeometry(), options, tmp_path) as generator:
		with pytest.raises(ValueError, match="Couldn't match the identifier"):
			generator.generate("fail_test")


def test_mesh_generator_unused_refinement_warning(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger warning for unused refinement zones."""
	import logging

	zone = RefinementZone(marker=MockMarker.UNUSED, min_size=0.01, dist_min=0.1, dist_max=0.5)
	options = MeshOptions(min_size=0.1, max_size=0.1, refinements=[zone])
	geom = MockGeometry()

	with MockGenerator(geom, options, tmp_path) as generator:
		with caplog.at_level(logging.WARNING):
			generator.generate("refine_test")
		assert "No entities found for refinement marker" in caplog.text


def test_mesh_generator_default_deform(tmp_path: Path) -> None:
	"""Exercise the default empty deform method."""
	options = MeshOptions(min_size=0.1, max_size=0.1)
	generator = MockGenerator(MockGeometry(), options, tmp_path)
	assert generator.deform() is None


def test_everything_identifier_instantiation():
	"""Trigger the 'pass' in the Everything dataclass."""
	from fenicsoft.mesh_geometries.mesh_geometries import Everything

	obj = Everything()
	assert isinstance(obj, Everything)


def test_marker_base_class():
	"""Trigger the 'pass' in the Marker base class."""
	from fenicsoft.mesh_geometries.mesh_geometries import Marker

	class TestMarker(Marker):
		VAL = 1

	assert issubclass(TestMarker, Marker)
