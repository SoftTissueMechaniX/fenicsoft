"""Unit tests for the rectangle geometry definition.

This module validates the 2D coordinate logic for rectangle edges and
the integrity of the RectangleMarker enumeration.
Validates the Gmsh 2D rectangle creation and the identification of
1D boundary edges versus the 2D domain surface.
"""

from pathlib import Path

import gmsh
import numpy as np
import pytest

from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions
from rosaly_hydrogels.mesh_geometries.rectangle import RectangleGeometry, RectangleMarker, RectangleMeshGenerator


def test_rectangle_geometry_initialization() -> None:
	"""Verify that RectangleGeometry correctly stores dimensions and ref_lengths."""
	len, wid = 10.0, 2.0
	geom = RectangleGeometry(length=len, width=wid)
	assert geom.length == len
	assert geom.width == wid
	assert geom.ref_lengths == (10.0, 2.0, 2.0)


def test_rectangle_identifiers_logic() -> None:
	"""Verify that 1D bounding boxes for edges are correctly calculated.

	Specifically checks the RIGHT and BACK edges for correct coordinate alignment.
	"""
	len, wid = 5.0, 3.0
	geom = RectangleGeometry(length=len, width=wid)
	ids = {tagger.marker: tagger.identifier for tagger in geom.identifiers}

	assert ids[RectangleMarker.RIGHT].x_min == (len, 0.0, 0.0)
	assert ids[RectangleMarker.RIGHT].x_max == (len, wid, 0.0)

	assert ids[RectangleMarker.BACK].x_min == (0.0, wid, 0.0)
	assert ids[RectangleMarker.BACK].x_max == (len, wid, 0.0)

	assert ids[RectangleMarker.DOMAIN].x_min == (0.0, 0.0, 0.0)
	assert ids[RectangleMarker.DOMAIN].x_max == (len, wid, 0.0)


def test_rectangle_marker_values() -> None:
	"""Ensure RectangleMarkers are distinct and properly enumerated."""
	assert RectangleMarker.LEFT != RectangleMarker.RIGHT
	assert len(set(RectangleMarker)) == 5


def test_rectangle_mesh_generation_and_tagging(tmp_path: Path) -> None:
	"""Verify the full pipeline for generating a 2D rectangle mesh.

	This confirms that the 4 edges and the 1 surface are correctly
	identified by Gmsh using BoundingBox logic.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	geom = RectangleGeometry(length=1.0, width=1.0)
	opts = MeshOptions(min_size=0.2, max_size=0.2)

	generator = RectangleMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("unit_rectangle")

		assert msh_path.exists()

		edge_groups = gmsh.model.getPhysicalGroups(dim=1)
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)

		assert len(edge_groups) == 4
		assert len(surf_groups) == 1

		left_tag = RectangleMarker.LEFT.value
		name = gmsh.model.getPhysicalName(1, left_tag)
		assert name == "LEFT"


def test_rectangle_area_calculation(tmp_path: Path) -> None:
	"""Verify that the generated surface area matches L * W."""
	len, wid = 2.0, 4.0
	geom = RectangleGeometry(length=len, width=wid)
	opts = MeshOptions(1.0, 1.0)
	generator = RectangleMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		surfaces = gmsh.model.getEntities(dim=2)
		actual_area = gmsh.model.occ.getMass(2, surfaces[0][1])

		assert actual_area == pytest.approx(len * wid)


def test_rectangle_mesh_vertex_positions(tmp_path: Path) -> None:
	"""Verify that mesh vertices stay within the geometric bounds."""
	length, width = 5.0, 2.0
	geom = RectangleGeometry(length=length, width=width)
	opts = MeshOptions(min_size=1.0, max_size=1.0)
	generator = RectangleMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.generate("vertex_check")
		_node_tags, coords, _ = gmsh.model.mesh.getNodes()
		points = coords.reshape(-1, 3)

		assert np.min(points[:, 0]) >= -1e-9
		assert np.max(points[:, 0]) <= length + 1e-9
		assert np.min(points[:, 1]) >= -1e-9
		assert np.max(points[:, 1]) <= width + 1e-9

		has_origin = any(np.allclose(p, [0, 0, 0], atol=1e-7) for p in points)
		has_far_corner = any(np.allclose(p, [length, width, 0], atol=1e-7) for p in points)

		assert has_origin, "Mesh does not contain the origin vertex."
		assert has_far_corner, "Mesh does not contain the far corner vertex."


def test_rectangle_mesh_connectivity(tmp_path: Path) -> None:
	"""Ensure basic manifold connectivity (no dangling elements)."""
	geom = RectangleGeometry(length=1.0, width=1.0)
	opts = MeshOptions(min_size=0.5, max_size=0.5)
	generator = RectangleMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.generate("connectivity_check")

		_, _, node_conns = gmsh.model.mesh.getElements(dim=2)

		nodes_in_elements = set()
		for conn in node_conns:
			nodes_in_elements.update(conn.astype(int))

		node_tags, _, _ = gmsh.model.mesh.getNodes()
		all_node_tags_set = set(node_tags.astype(int))

		assert len(nodes_in_elements) > 0
		assert nodes_in_elements.issubset(all_node_tags_set), f"Missing nodes: {nodes_in_elements - all_node_tags_set}"
