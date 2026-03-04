"""Unit tests for the CubeMinusCylinder geometry definition.

This module validates the geometric calculations for the cylindrical cut
and ensure identifiers are correctly mapped.

Validates the Gmsh OpenCASCADE pipeline involving intersection, cutting,
and fragmentation for complex internal boundary tagging.
"""

from pathlib import Path

import gmsh
import numpy
import pytest

from rosaly_hydrogels.mesh_geometries.cube_minus_cylinder import (
	CubeMinusCylinderGeometry,
	CubeMinusCylinderMarker,
	CubeMinusCylinderMeshGenerator,
)
from rosaly_hydrogels.mesh_geometries.mesh_geometries import MeshOptions


@pytest.fixture
def sample_geom() -> CubeMinusCylinderGeometry:
	"""Create a sample geometry: 10x10x10 cube with a central hole."""
	return CubeMinusCylinderGeometry(
		length=10.0,
		width=10.0,
		height=10.0,
		cyl_center=(5.0, 0.0, 5.0),
		cyl_vector=(0.0, 10.0, 0.0),
		cyl_radius=1.0,
		sleeve_radius=2.0,
	)


def test_cylinder_bounding_box_logic(sample_geom: CubeMinusCylinderGeometry) -> None:
	"""Verify the internal cylinder wall bounding box calculation."""
	ids = {tagger.marker: tagger.identifier for tagger in sample_geom.identifiers}

	cyl_ref = ids[CubeMinusCylinderMarker.CYL_WALL]

	assert cyl_ref.x_min < 5.0 - 1.0
	assert cyl_ref.x_max > 5.0 + 1.0
	assert cyl_ref.x_max < 5.0 + 2.0


def test_markers_completeness(sample_geom: CubeMinusCylinderGeometry) -> None:
	"""Ensure all 8 markers are present in the identifiers."""
	markers = [tagger.marker for tagger in sample_geom.identifiers]
	assert len(markers) == 8
	assert CubeMinusCylinderMarker.CYL_WALL in markers
	assert CubeMinusCylinderMarker.DOMAIN in markers


def test_cube_minus_cylinder_ref_lengths(sample_geom: CubeMinusCylinderGeometry) -> None:
	"""Verify that reference lengths match the cube dimensions."""
	assert sample_geom.ref_lengths == (10.0, 10.0, 10.0)


def test_boolean_pipeline_and_tagging(tmp_path: Path) -> None:
	"""Verify that the Boolean operations produce the expected physical groups.

	This ensures that spatial tagging successfully finds the internal
	cylindrical surface created by the OCC cut.
	"""
	geom = CubeMinusCylinderGeometry(
		length=2.0,
		width=2.0,
		height=2.0,
		cyl_center=(1.0, 0.0, 1.0),
		cyl_vector=(0.0, 2.0, 0.0),
		cyl_radius=0.4,
		sleeve_radius=0.6,
	)
	opts = MeshOptions(min_size=0.5, max_size=0.5)

	generator = CubeMinusCylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("boolean_cube")

		assert msh_path.exists()

		volumes = gmsh.model.getEntities(dim=3)
		assert len(volumes) == 2

		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		group_names = [gmsh.model.getPhysicalName(2, g[1]) for g in surf_groups]

		assert "CYL_WALL" in group_names
		assert "LEFT" in group_names
		assert "TOP" in group_names


def test_conformal_fragmentation(tmp_path: Path) -> None:
	"""Verify that the fragment operation preserves total volume correctly."""
	geom = CubeMinusCylinderGeometry(2, 2, 2, (1, 0, 1), (0, 2, 0), 0.5, 0.8)
	opts = MeshOptions(0.5, 0.5)
	generator = CubeMinusCylinderMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		vols = gmsh.model.occ.getEntities(dim=3)
		total_vol = 0.0
		for v in vols:
			total_vol += gmsh.model.occ.getMass(v[0], v[1])

		expected_vol = 8.0 - (numpy.pi * 0.5)
		assert total_vol == pytest.approx(expected_vol, rel=1e-3)
