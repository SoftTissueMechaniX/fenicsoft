r"""Unit tests for :mod:`fenicsoft.mesh_geometries.cylinder`: cap/wall identifiers and gmsh generation."""

from pathlib import Path

import gmsh
import pytest

from fenicsoft.mesh_geometries.cylinder import (
	CenterOfMass,
	CylinderGeometry,
	CylinderMarker,
	CylinderMeshGenerator,
	NumberOfEdges,
)
from fenicsoft.mesh_geometries.mesh_geometries import MeshOptions


def test_cylinder_geometry_properties() -> None:
	r"""``CylinderGeometry`` stores radius, height and ``ref_lengths = (r, r, h)``."""
	rad, hei = 5.0, 10.0
	geom = CylinderGeometry(radius=rad, height=hei)
	assert geom.radius == rad
	assert geom.height == hei
	assert geom.ref_lengths == (rad, rad, hei)


def test_cylinder_identifiers_logic() -> None:
	r"""Caps are ``CenterOfMass`` at z = 0 and z = h; WALL is ``NumberOfEdges(2)``."""
	hei = 2.5
	geom = CylinderGeometry(radius=1.0, height=hei)
	ids = {tagger.marker: tagger.identifier for tagger in geom.identifiers}

	assert isinstance(ids[CylinderMarker.BOTTOM], CenterOfMass)
	assert ids[CylinderMarker.BOTTOM].z == 0.0

	assert ids[CylinderMarker.TOP].z == hei

	assert isinstance(ids[CylinderMarker.WALL], NumberOfEdges)
	assert ids[CylinderMarker.WALL].n == 2


def test_cylinder_marker_uniqueness() -> None:
	r"""``CylinderMarker`` members are unique."""
	markers = list(CylinderMarker)
	assert len(markers) == len(set(markers))


def test_cylinder_mesh_generation_and_tagging(tmp_path: Path) -> None:
	r"""The cylinder mesh has 3 surface groups, the wall named ``"WALL"``."""
	geom = CylinderGeometry(radius=1.0, height=2.0)
	opts = MeshOptions(min_size=0.5, max_size=0.5)

	generator = CylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("test_cylinder")

		assert msh_path.exists()

		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(surf_groups) == 3

		wall_tag = CylinderMarker.WALL.value
		assert any(g[1] == wall_tag for g in surf_groups)

		name = gmsh.model.getPhysicalName(2, wall_tag)
		assert name == "WALL"


def test_cylinder_volume_consistency(tmp_path: Path) -> None:
	r"""The gmsh volume equals :math:`\pi r^2 h` (:math:`r = 1`, :math:`h = 3`)."""
	rad, hei = 1.0, 3.0
	geom = CylinderGeometry(radius=rad, height=hei)
	opts = MeshOptions(1.0, 1.0)
	generator = CylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		vol_entities = gmsh.model.getEntities(dim=3)
		actual_vol = gmsh.model.occ.getMass(3, vol_entities[0][1])

		import numpy as np

		expected_vol = np.pi * hei
		assert actual_vol == pytest.approx(expected_vol, rel=1e-5)
