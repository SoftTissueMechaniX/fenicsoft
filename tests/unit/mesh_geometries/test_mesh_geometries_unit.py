r"""Unit tests for :mod:`fenicsoft.mesh_geometries.mesh_geometries`.

Mesh options, identifiers, gmsh context and physical group tagging (on a mock unit-square geometry).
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
	r"""``min_size > max_size`` or a negative size raises ``ValueError``."""
	with pytest.raises(ValueError, match="cannot be larger than max_size"):
		MeshOptions(min_size=10.0, max_size=1.0)

	with pytest.raises(ValueError, match="must be positive"):
		MeshOptions(min_size=-1.0, max_size=1.0)


def test_bounding_box_logic() -> None:
	r"""``BoundingBox.is_close_to`` accepts a 0.001 shift at ``rel_tol=0.1`` and rejects it at 1e-4."""
	bbox1 = BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
	bbox2 = BoundingBox((0.001, 0.0, 0.0), (1.001, 1.0, 1.0))

	ref_lengths = (1.0, 1.0, 1.0)

	assert bbox1.is_close_to(bbox2, ref_lengths, rel_tol=0.1)

	assert not bbox1.is_close_to(bbox2, ref_lengths, rel_tol=0.0001)


def test_center_of_mass_from_tuple() -> None:
	r"""``CenterOfMass.from_tuple`` sets x, y, z."""
	com = CenterOfMass.from_tuple((1.5, 2.5, 3.5))
	assert com.x == 1.5
	assert com.y == 2.5
	assert com.z == 3.5


def test_mesh_options_invalid_extra_opt() -> None:
	r"""An unknown gmsh option key raises ``ValueError`` in ``configure_gmsh``."""
	gmsh.initialize()
	try:
		opts = MeshOptions(min_size=1.0, max_size=2.0, extra_opts={"Invalid.Key": 1.0})
		with pytest.raises(ValueError, match="Failed to set Gmsh option"):
			opts.configure_gmsh()
	finally:
		gmsh.finalize()


def test_in_bounding_box_from_center() -> None:
	r"""``InBoundingBox.from_center_and_dims`` gives half-dims plus ``eps`` (x in [-1.1, 1.1])."""
	bbox = InBoundingBox.from_center_and_dims((0, 0, 0), (2, 2, 2), eps=0.1)
	assert bbox.x_min == -1.1
	assert bbox.x_max == 1.1


def test_geometry_markers_property() -> None:
	r"""``Geometry.markers`` lists the identifier markers."""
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


def test_abstract_base_class_coverage(tmp_path: Path) -> None:
	r"""Abstract bodies (``identifiers``, ``ref_lengths``, ``initialize``) return ``None``; ``output_dir`` exists."""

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
	assert geom.identifiers is None
	assert geom.ref_lengths is None

	output_dir = tmp_path / "not_yet_created"
	gen = CoverageGenerator(geom, None, output_dir)  # type: ignore
	assert output_dir.is_dir()
	assert gen.initialize() is None
	assert gen.deform() is None


def test_mesh_generator_unmatched_identifier_error(tmp_path: Path) -> None:
	r"""An identifier matching no entity raises ``ValueError("Couldn't match the identifier: VOID")``."""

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
	r"""Test markers."""

	DOMAIN = 1
	UNUSED = 99


class MockGeometry(Geometry):
	r"""1x1 square geometry, whole domain tagged ``DOMAIN``."""

	dimension = 2

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""One ``Everything`` tagger on ``DOMAIN``."""
		return [Tagger(MockMarker.DOMAIN, 2, Everything())]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""``(1, 1, 0)``."""
		return (1.0, 1.0, 0.0)


class MockGenerator(MeshGenerator):
	r"""Generator for :class:`MockGeometry`."""

	def initialize(self) -> None:
		r"""Adds the unit rectangle."""
		gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)


def test_mesh_generator_context_management(tmp_path: Path) -> None:
	r"""The context manager generates a ``.msh`` with the ``DOMAIN`` physical group."""
	options = MeshOptions(min_size=0.1, max_size=0.1)
	geom = MockGeometry()

	with MockGenerator(geom, options, tmp_path) as generator:
		msh_file = generator.generate("test_output")

		assert msh_file.exists()
		groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(groups) > 0
		assert groups[0][1] == MockMarker.DOMAIN.value


def test_mesh_options_configure_gmsh_integration() -> None:
	r"""``configure_gmsh`` sets ``MeshSizeMin``, ``MeshSizeMax`` and ``RecombineAll``."""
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
	r"""A bounding box outside the domain raises ``ValueError("Couldn't match the identifier")``."""
	options = MeshOptions(min_size=0.1, max_size=0.1)

	class BrokenGeometry(MockGeometry):
		@property
		def identifiers(self) -> Sequence[Tagger]:  # type: ignore
			return [Tagger(MockMarker.DOMAIN, 2, BoundingBox((10, 10, 10), (11, 11, 11)))]

	with MockGenerator(BrokenGeometry(), options, tmp_path) as generator:
		with pytest.raises(ValueError, match="Couldn't match the identifier"):
			generator.generate("fail_test")


def test_mesh_generator_unrecognized_identifier_falls_through(tmp_path: Path) -> None:
	r"""An identifier outside the ``Identifier`` union matches no case and raises ``ValueError``."""
	options = MeshOptions(min_size=0.1, max_size=0.1)

	class UnknownIdentifier:
		r"""Type outside the ``Identifier`` union."""

	class BrokenGeometry(MockGeometry):
		@property
		def identifiers(self) -> Sequence[Tagger]:  # type: ignore
			return [Tagger(MockMarker.DOMAIN, 2, UnknownIdentifier())]  # type: ignore

	with MockGenerator(BrokenGeometry(), options, tmp_path) as generator:
		with pytest.raises(ValueError, match="Couldn't match the identifier"):
			generator.generate("fail_test")


def test_mesh_generator_unused_refinement_warning(tmp_path: Path, caplog) -> None:  # type: ignore
	r"""A refinement zone on an unused marker logs a warning."""
	import logging

	zone = RefinementZone(marker=MockMarker.UNUSED, min_size=0.01, dist_min=0.1, dist_max=0.5)
	options = MeshOptions(min_size=0.1, max_size=0.1, refinements=[zone])
	geom = MockGeometry()

	with MockGenerator(geom, options, tmp_path) as generator:
		with caplog.at_level(logging.WARNING):
			generator.generate("refine_test")
		assert "No entities found for refinement marker" in caplog.text


def test_mesh_generator_refinement_on_empty_physical_group_warns(
	tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
	r"""A marker whose physical group exists but holds no entity is skipped with the same warning.

	``getEntitiesForPhysicalGroup`` is patched to return no tag for the existing ``DOMAIN`` group (dim 2).
	"""
	import logging

	monkeypatch.setattr(gmsh.model, "getEntitiesForPhysicalGroup", lambda dim, tag: [])
	zone = RefinementZone(marker=MockMarker.DOMAIN, min_size=0.01, dist_min=0.1, dist_max=0.5)
	options = MeshOptions(min_size=0.1, max_size=0.1, refinements=[zone])

	with MockGenerator(MockGeometry(), options, tmp_path) as generator:
		with caplog.at_level(logging.WARNING):
			generator.generate("refine_empty_test")

	assert "No entities found for refinement marker: DOMAIN" in caplog.text


def test_mesh_generator_refinement_on_curve_marker(tmp_path: Path) -> None:
	r"""A refinement zone on a curve (dim 1) marker refines near that curve only.

	The left edge :math:`x = 0` of the unit square is refined (``min_size = 0.02``, ``max_size = 0.2``): the strip
	:math:`x < 0.1` must hold several times more nodes than the strip :math:`x > 0.9`. A curve tag read as a surface
	tag (``SurfacesList``) would refine the whole square uniformly.
	"""
	import numpy as np

	class EdgeMarker(Marker):
		DOMAIN = 1
		LEFT = 2

	class EdgeGeometry(Geometry):
		dimension = 2

		@property
		def identifiers(self) -> Sequence[Tagger]:
			return [
				Tagger(EdgeMarker.LEFT, 1, InBoundingBox(-1e-6, -1e-6, -1e-6, 1e-6, 1.0 + 1e-6, 1e-6)),
				Tagger(EdgeMarker.DOMAIN, 2, Everything()),
			]

		@property
		def ref_lengths(self) -> Tuple[float, float, float]:
			return (1.0, 1.0, 0.0)

	zone = RefinementZone(marker=EdgeMarker.LEFT, min_size=0.02, dist_min=0.05, dist_max=0.3)
	options = MeshOptions(min_size=0.02, max_size=0.2, refinements=[zone])

	with MockGenerator(EdgeGeometry(), options, tmp_path) as generator:
		generator.generate("refine_curve_test")
		_, coords, _ = gmsh.model.mesh.getNodes()

	x = np.asarray(coords)[0::3]
	n_left = int(np.sum(x < 0.1))
	n_right = int(np.sum(x > 0.9))

	assert n_right > 0
	assert n_left > 3 * n_right


def test_mesh_generator_default_deform(tmp_path: Path) -> None:
	r"""Default ``deform`` returns ``None``."""
	options = MeshOptions(min_size=0.1, max_size=0.1)
	generator = MockGenerator(MockGeometry(), options, tmp_path)
	assert generator.deform() is None


def test_everything_identifier_instantiation():
	r"""``Everything`` instantiates."""
	from fenicsoft.mesh_geometries.mesh_geometries import Everything

	obj = Everything()
	assert isinstance(obj, Everything)


def test_marker_base_class():
	r"""``Marker`` can be subclassed."""
	from fenicsoft.mesh_geometries.mesh_geometries import Marker

	class TestMarker(Marker):
		VAL = 1

	assert issubclass(TestMarker, Marker)
