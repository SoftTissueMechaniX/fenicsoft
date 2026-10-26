r"""Unit tests for :mod:`fenicsoft.mesh_geometries.cube_minus_cylinder`.

Identifiers and the gmsh OCC cut/fragment pipeline that tags the internal cylinder wall.
"""

from pathlib import Path

import gmsh
import numpy
import pytest

from fenicsoft.mesh_geometries.cube_minus_cylinder import (
	CubeMinusCylinderGeometry,
	CubeMinusCylinderMarker,
	CubeMinusCylinderMeshGenerator,
)
from fenicsoft.mesh_geometries.mesh_geometries import MeshOptions


@pytest.fixture
def sample_geom() -> CubeMinusCylinderGeometry:
	r"""10x10x10 cube with a y-axis hole (radius 1, sleeve radius 2) centred at x = z = 5."""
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
	r"""The CYL_WALL bounding box lies between the hole radius and the sleeve radius."""
	ids = {tagger.marker: tagger.identifier for tagger in sample_geom.identifiers}

	cyl_ref = ids[CubeMinusCylinderMarker.CYL_WALL]

	assert cyl_ref.x_min < 5.0 - 1.0
	assert cyl_ref.x_max > 5.0 + 1.0
	assert cyl_ref.x_max < 5.0 + 2.0


def test_markers_completeness(sample_geom: CubeMinusCylinderGeometry) -> None:
	r"""The identifiers carry 8 markers, including CYL_WALL and DOMAIN."""
	markers = [tagger.marker for tagger in sample_geom.identifiers]
	assert len(markers) == 8
	assert CubeMinusCylinderMarker.CYL_WALL in markers
	assert CubeMinusCylinderMarker.DOMAIN in markers


def test_cube_minus_cylinder_ref_lengths(sample_geom: CubeMinusCylinderGeometry) -> None:
	r"""``ref_lengths`` are the cube dimensions."""
	assert sample_geom.ref_lengths == (10.0, 10.0, 10.0)


def test_boolean_pipeline_and_tagging(tmp_path: Path) -> None:
	r"""The cut gives 2 volumes and the CYL_WALL, LEFT and TOP surface groups."""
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
	r"""Fragmentation preserves the volume :math:`8 - \pi r^2 L` (:math:`r = 0.5`, :math:`L = 2`)."""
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
