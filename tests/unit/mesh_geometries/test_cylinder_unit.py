"""Unit tests for the cylinder geometry definition.

This module validates the coordinate logic for cylinder face centers and
the integrity of the CylinderMarker enumeration.
Validates the Gmsh cylinder primitive creation and the topological
identification of the lateral wall versus the circular caps.
"""

from pathlib import Path

import gmsh
import pytest

from rosaly_hydrogels.mesh_geometries.cylinder import (
	CenterOfMass,
	CylinderGeometry,
	CylinderMarker,
	CylinderMeshGenerator,
	NumberOfEdges,
)
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


def test_cylinder_geometry_properties() -> None:
	"""Verify that CylinderGeometry correctly stores radii and height."""
	rad, hei = 5.0, 10.0
	geom = CylinderGeometry(radius=rad, height=hei)
	assert geom.radius == rad
	assert geom.height == hei
	assert geom.ref_lengths == (rad, rad, hei)


def test_cylinder_identifiers_logic() -> None:
	"""Verify that markers are mapped to the correct geometric identifiers.

	Specifically checks that TOP and BOTTOM caps are centered correctly
	and the WALL uses the NumberOfEdges logic.
	"""
	hei = 2.5
	geom = CylinderGeometry(radius=1.0, height=hei)
	ids = {tagger.marker: tagger.identifier for tagger in geom.identifiers}

	assert isinstance(ids[CylinderMarker.BOTTOM], CenterOfMass)
	assert ids[CylinderMarker.BOTTOM].z == 0.0

	assert ids[CylinderMarker.TOP].z == hei

	assert isinstance(ids[CylinderMarker.WALL], NumberOfEdges)
	assert ids[CylinderMarker.WALL].n == 2


def test_cylinder_marker_uniqueness() -> None:
	"""Ensure all CylinderMarkers are distinct."""
	markers = list(CylinderMarker)
	assert len(markers) == len(set(markers))


def test_cylinder_mesh_generation_and_tagging(tmp_path: Path) -> None:
	"""Verify the full pipeline for generating a cylinder mesh.

	This confirms that the NumberOfEdges(2) logic correctly identifies
	the lateral wall in the Gmsh model.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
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
	"""Check if the generated volume matches the analytical cylinder volume."""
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
