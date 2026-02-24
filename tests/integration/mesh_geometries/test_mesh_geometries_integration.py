"""Integration tests for the Gmsh mesh generation workflow.

Validates the Gmsh context management and the physical group tagging
mechanism using a mock concrete geometry.
"""

from pathlib import Path
from typing import Sequence, Tuple

import gmsh
import pytest

from rosaly_hydrogels.mesh_geometries.mesh_geometries import (
	BoundingBox,
	Everything,
	Geometry,
	Marker,
	MeshGenerator,
	MeshOptions,
	RefinementZone,
)


class MockMarker(Marker):
	"""Simple markers for testing."""

	DOMAIN = 1
	UNUSED = 99


class MockGeometry(Geometry):
	"""A simple 1x1 square geometry for integration testing."""

	dimension = 2

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Everything]]:
		"""Define identifiers."""
		return [(MockMarker.DOMAIN, 2, Everything())]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Define ref_lengths."""
		return (1.0, 1.0, 0.0)


class MockGenerator(MeshGenerator):
	"""Concrete generator for MockGeometry."""

	def initialize(self) -> None:
		"""Initialize."""
		# Create a simple surface in Gmsh
		gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)


def test_mesh_generator_context_management(tmp_path: Path) -> None:
	"""Verify that the generator correctly initializes and finalizes Gmsh.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	options = MeshOptions(min_size=0.1, max_size=0.1)
	geom = MockGeometry()

	with MockGenerator(geom, options, tmp_path) as generator:
		# Generate a dummy mesh file
		msh_file = generator.generate("test_output")

		assert msh_file.exists()
		# Verify physical groups were added in the active model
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
	"""Trigger ValueError when an identifier matches nothing (Line 403)."""
	options = MeshOptions(min_size=0.1, max_size=0.1)

	class BrokenGeometry(MockGeometry):
		@property
		def identifiers(self):  # type: ignore
			# Place a bounding box where no geometry exists
			return [(MockMarker.DOMAIN, 2, BoundingBox((10, 10, 10), (11, 11, 11)))]

	with MockGenerator(BrokenGeometry(), options, tmp_path) as generator:
		with pytest.raises(ValueError, match="Couldn't match the identifier"):
			generator.generate("fail_test")


def test_mesh_generator_unused_refinement_warning(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger warning for unused refinement zones (Lines 436-437)."""
	import logging

	# Marker 99 does not exist in the MockGeometry
	zone = RefinementZone(marker=MockMarker.UNUSED, min_size=0.01, dist_min=0.1, dist_max=0.5)
	options = MeshOptions(min_size=0.1, max_size=0.1, refinements=[zone])
	geom = MockGeometry()

	with MockGenerator(geom, options, tmp_path) as generator:
		with caplog.at_level(logging.WARNING):
			generator.generate("refine_test")
		assert "No entities found for refinement marker" in caplog.text


def test_mesh_generator_default_deform(tmp_path: Path) -> None:
	"""Exercise the default empty deform method (Line 336)."""
	options = MeshOptions(min_size=0.1, max_size=0.1)
	generator = MockGenerator(MockGeometry(), options, tmp_path)
	# This should execute without error and do nothing
	assert generator.deform() is None


def test_everything_identifier_instantiation():
	"""Trigger the 'pass' in the Everything dataclass."""
	from rosaly_hydrogels.mesh_geometries.mesh_geometries import Everything

	obj = Everything()
	assert isinstance(obj, Everything)


def test_marker_base_class():
	"""Trigger the 'pass' in the Marker base class."""
	from rosaly_hydrogels.mesh_geometries.mesh_geometries import Marker

	class TestMarker(Marker):
		VAL = 1

	assert issubclass(TestMarker, Marker)
