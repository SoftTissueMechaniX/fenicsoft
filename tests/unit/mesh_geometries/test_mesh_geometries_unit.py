"""Unit tests for the mesh generation infrastructure.

This module validates the data containers for mesh options and the
logic for geometric identifiers (BoundingBox, CenterOfMass).
"""

from pathlib import Path
from typing import Sequence, Tuple

import gmsh
import pytest

from rosaly_hydrogels.mesh_geometries.mesh_geometries import (
	BoundingBox,
	CenterOfMass,
	Everything,
	Geometry,
	InBoundingBox,
	Marker,
	MeshGenerator,
	MeshOptions,
)


def test_mesh_options_validation() -> None:
	"""Verify that MeshOptions raises errors for invalid size parameters."""
	# Min size > Max size should fail
	with pytest.raises(ValueError, match="cannot be larger than max_size"):
		MeshOptions(min_size=10.0, max_size=1.0)

	# Negative size should fail
	with pytest.raises(ValueError, match="must be positive"):
		MeshOptions(min_size=-1.0, max_size=1.0)


def test_bounding_box_logic() -> None:
	"""Verify the comparison logic of BoundingBox objects."""
	bbox1 = BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
	bbox2 = BoundingBox((0.001, 0.0, 0.0), (1.001, 1.0, 1.0))

	ref_lengths = (1.0, 1.0, 1.0)

	# Within 10% tolerance
	assert bbox1.is_close_to(bbox2, ref_lengths, rel_tol=0.1)
	# Outside 0.01% tolerance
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
	from rosaly_hydrogels.mesh_geometries.mesh_geometries import Geometry

	class LocalMarker(Marker):
		TEST_DOMAIN = 1

	class LocalGeometry(Geometry):
		dimension = 2

		@property
		def identifiers(self) -> Sequence[Tuple[Marker, int, Everything]]:
			return [(LocalMarker.TEST_DOMAIN, 2, Everything())]

		@property
		def ref_lengths(self) -> Tuple[float, float, float]:
			return (1.0, 1.0, 1.0)

	geom = LocalGeometry()
	assert LocalMarker.TEST_DOMAIN in geom.markers


def test_abstract_base_class_coverage(tmp_path: Path):
	"""Trigger the 'pass' statements in abstract methods."""

	# We use a dummy subclass to access the base class 'pass' lines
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
	_ = geom.identifiers  # Accessing the property hits 'pass'
	_ = geom.ref_lengths  # Accessing the property hits 'pass'

	# Provide a valid tmp_path to satisfy __post_init__ directory creation
	gen = CoverageGenerator(geom, None, tmp_path)  # type: ignore
	gen.initialize()  # Hits the 'pass' in the base class initialize()


def test_mesh_generator_unmatched_identifier_error(tmp_path: Path) -> None:
	"""Trigger ValueError when an identifier matches no entities."""

	class FailMarker(Marker):
		VOID = 99

	class FailGeometry(Geometry):
		dimension = 2

		@property
		def identifiers(self):
			# Define a CenterOfMass far outside the 1x1 rectangle
			return [(FailMarker.VOID, 2, CenterOfMass(10.0, 10.0, 10.0))]

		@property
		def ref_lengths(self):
			return (1.0, 1.0, 1.0)

	class MockGen(MeshGenerator):
		def initialize(self) -> None:
			import gmsh

			# Create a 1x1 rectangle at the origin
			gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)

	options = MeshOptions(min_size=0.1, max_size=0.1)

	# Use context manager to handle gmsh init/finalize
	with MockGen(FailGeometry(), options, tmp_path) as generator:
		# This will trigger the 'if not group_map[marker]' branch
		with pytest.raises(ValueError, match="Couldn't match the identifier: VOID"):
			generator.generate("fail_test")
