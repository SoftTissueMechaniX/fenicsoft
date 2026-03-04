"""Unit tests for the box geometry definition.

This module validates the coordinate calculations for box faces and
the integrity of the BoxMarker enumeration.
"""

from pathlib import Path

import gmsh

from rosaly_hydrogels.mesh_geometries.box import BoxGeometry, BoxMarker, BoxMeshGenerator
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


def test_box_geometry_dimensions() -> None:
	"""Verify that BoxGeometry correctly stores and returns dimensions."""
	geom = BoxGeometry(length=10.0, width=5.0, height=2.0)
	assert geom.length == 10.0
	assert geom.width == 5.0
	assert geom.height == 2.0
	assert geom.ref_lengths == (10.0, 5.0, 2.0)


def test_box_identifiers_logic() -> None:
	"""Verify that bounding boxes for faces are correctly calculated.

	Specifically checks the TOP and RIGHT faces for correct coordinate alignment.
	"""
	len, wid, hei = 1.0, 2.0, 3.0
	geom = BoxGeometry(length=len, width=wid, height=hei)
	ids = {tagger.marker: tagger.identifier for tagger in geom.identifiers}

	assert ids[BoxMarker.TOP].x_min == (0.0, 0.0, hei)
	assert ids[BoxMarker.TOP].x_max == (len, wid, hei)

	assert ids[BoxMarker.RIGHT].x_min == (len, 0.0, 0.0)
	assert ids[BoxMarker.RIGHT].x_max == (len, wid, hei)

	assert ids[BoxMarker.DOMAIN].x_min == (0.0, 0.0, 0.0)
	assert ids[BoxMarker.DOMAIN].x_max == (len, wid, hei)


def test_box_marker_uniqueness() -> None:
	"""Ensure all BoxMarkers are unique and distinct from base Marker."""
	markers = list(BoxMarker)
	assert len(markers) == len(set(markers))
	assert BoxMarker.LEFT != BoxMarker.RIGHT


def test_box_mesh_generation_flow(tmp_path: Path) -> None:
	"""Test the complete generation and tagging of a 3D box mesh.

	This ensures that all 7 physical groups (6 faces + 1 volume) are
	correctly identified by Gmsh.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	geom = BoxGeometry(length=1.0, width=1.0, height=1.0)
	opts = MeshOptions(min_size=0.5, max_size=0.5)

	generator = BoxMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("unit_box")

		assert msh_path.exists()

		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		vol_groups = gmsh.model.getPhysicalGroups(dim=3)

		assert len(surf_groups) == 6
		assert len(vol_groups) == 1

		top_tag = BoxMarker.TOP.value
		assert any(g[1] == top_tag for g in surf_groups)

		name = gmsh.model.getPhysicalName(2, top_tag)
		assert name == "TOP"


def test_box_deform_placeholder(tmp_path: Path) -> None:
	"""Ensure the deform method (defaulting to None) doesn't break the flow."""
	geom = BoxGeometry(1, 1, 1)
	opts = MeshOptions(0.5, 0.5)
	generator = BoxMeshGenerator(geom, opts, tmp_path)

	generator.deform()
