"""Unit tests for cornea geometry and bicone math.

This module validates the biconic surface calculations and the
elliptical frustum geometry parameters.
"""

from pathlib import Path

import gmsh
import numpy as np
import pytest

from rosaly_hydrogels.mesh_geometries.cornea import Bicone, CorneaGeometry, CorneaMarker, CorneaMeshGenerator
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


@pytest.fixture
def standard_bicone() -> Bicone:
	"""Create a standard bicone for testing."""
	return Bicone(r_x=7.8, r_y=7.7, q_x=-0.25, q_y=-0.25)


def test_bicone_validation() -> None:
	"""Verify that invalid bicone parameters raise ValueError."""
	with pytest.raises(ValueError, match="strictly positive"):
		Bicone(r_x=0, r_y=7.8, q_x=0, q_y=0)

	with pytest.raises(ValueError, match="negative"):
		Bicone(r_x=7.8, r_y=7.8, q_x=1.5, q_y=0)


def test_bicone_get_z(standard_bicone: Bicone) -> None:
	"""Verify height calculation at the apex and a known point."""
	assert standard_bicone.get_z(0.0, 0.0) == 0.0

	z_val = standard_bicone.get_z(1.0, 1.0)
	assert z_val > 0
	assert isinstance(z_val, float)


def test_cornea_geometry_ref_lengths() -> None:
	"""Verify that reference lengths are correctly identified."""
	b = Bicone(7.8, 7.8, 0, 0)
	geom = CorneaGeometry(bicone_bot=b, bicone_top=b, a0=5.0, b0=5.0, a1=6.0, b1=6.0, spacing=0.5)
	assert geom.ref_lengths == (5.0, 5.0, 0.5)


def test_cornea_identifiers_structure() -> None:
	"""Ensure all required markers are present in the identifiers list."""
	b = Bicone(7.8, 7.8, 0, 0)
	geom = CorneaGeometry(b, b, 5, 5, 5, 5, 0.5)

	markers = [tagger.marker for tagger in geom.identifiers]
	assert CorneaMarker.BOTTOM in markers
	assert CorneaMarker.TOP in markers
	assert CorneaMarker.WALL in markers
	assert CorneaMarker.DOMAIN in markers


def test_cornea_geometry_validation() -> None:
	"""Verify that invalid cornea geometry parameters raise ValueError."""
	b = Bicone(7.8, 7.8, 0, 0)

	with pytest.raises(ValueError, match="must be strictly positive"):
		CorneaGeometry(b, b, a0=0, b0=5, a1=5, b1=5, spacing=0.5)

	with pytest.raises(ValueError, match="spacing .* must be strictly positive"):
		CorneaGeometry(b, b, 5, 5, 5, 5, spacing=-1.0)


def test_cornea_generation_and_deformation(tmp_path: Path) -> None:
	"""Verify the full cornea generation pipeline.

	Checks that nodes are moved from their initial frustum positions
	during the deformation phase.
	"""
	b_bot = Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0)
	b_top = Bicone(r_x=7.0, r_y=7.0, q_x=0.0, q_y=0.0)
	geom = CorneaGeometry(bicone_bot=b_bot, bicone_top=b_top, a0=4.0, b0=4.0, a1=4.0, b1=4.0, spacing=1.0)
	opts = MeshOptions(min_size=1.0, max_size=1.0)
	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		gmsh.model.add("CorneaTest")
		generator.initialize()
		gmsh.model.occ.synchronize()
		gmsh.model.mesh.generate(3)

		_, coords_before, _ = gmsh.model.mesh.getNodes()
		coords_before = np.copy(coords_before)

		generator.deform()

		_, coords_after, _ = gmsh.model.mesh.getNodes()

		assert not np.array_equal(coords_before, coords_after)

		np.testing.assert_array_almost_equal(coords_before[0::3], coords_after[0::3])
		np.testing.assert_array_almost_equal(coords_before[1::3], coords_after[1::3])


def test_cornea_tagging_integration(tmp_path: Path) -> None:
	"""Verify that physical groups are correctly assigned to the cornea loft."""
	b = Bicone(8, 8, 0, 0)
	geom = CorneaGeometry(b, b, 5, 5, 5, 5, 0.5)
	opts = MeshOptions(1.0, 1.0)

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.generate("cornea_test")

		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(surf_groups) >= 3


def test_cornea_generation_with_swapped_radii(tmp_path: Path) -> None:
	"""Verify geometry initialization when r_x < r_y."""
	b = Bicone(r_x=8.0, r_y=8.0, q_x=0.0, q_y=0.0)
	geom = CorneaGeometry(bicone_bot=b, bicone_top=b, a0=3.0, b0=5.0, a1=3.0, b1=5.0, spacing=1.0)
	opts = MeshOptions(min_size=1.0, max_size=1.0)

	generator = CorneaMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		vols = gmsh.model.getEntities(dim=3)
		assert len(vols) > 0
