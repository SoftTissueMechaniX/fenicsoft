r"""Unit tests for :mod:`fenicsoft.mesh_geometries.box`: face bounding boxes, markers, gmsh generation."""

from pathlib import Path

import gmsh
import numpy as np

from fenicsoft.mesh_geometries.box import BoxGeometry, BoxMarker, BoxMeshGenerator
from fenicsoft.mesh_geometries.mesh_geometries import MeshGenerator, MeshOptions


def test_box_geometry_dimensions() -> None:
	r"""``BoxGeometry`` stores length, width, height and ``ref_lengths``."""
	geom = BoxGeometry(length=10.0, width=5.0, height=2.0)
	assert geom.length == 10.0
	assert geom.width == 5.0
	assert geom.height == 2.0
	assert geom.ref_lengths == (10.0, 5.0, 2.0)


def test_box_identifiers_logic() -> None:
	r"""TOP, RIGHT and DOMAIN bounding boxes have the expected corners."""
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
	r"""``BoxMarker`` members are unique."""
	markers = list(BoxMarker)
	assert len(markers) == len(set(markers))
	assert BoxMarker.LEFT != BoxMarker.RIGHT


def test_box_mesh_generation_flow(tmp_path: Path) -> None:
	r"""A unit box mesh has 6 surface groups and 1 volume group, TOP named ``"TOP"``."""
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


def test_box_deform_is_a_no_op(tmp_path: Path) -> None:
	r"""``deform`` is the inherited no-op: the mesh nodes do not move."""
	assert BoxMeshGenerator.deform is MeshGenerator.deform
	generator = BoxMeshGenerator(BoxGeometry(1, 1, 1), MeshOptions(0.5, 0.5), tmp_path)

	with generator:
		generator.generate("unit_box")
		_, nodes_before, _ = gmsh.model.mesh.getNodes()
		nodes_before = np.copy(nodes_before)

		assert generator.deform() is None

		_, nodes_after, _ = gmsh.model.mesh.getNodes()
		np.testing.assert_array_equal(nodes_after, nodes_before)
