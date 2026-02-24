"""Unit tests for the cylinder geometry definition.

This module validates the coordinate logic for cylinder face centers and
the integrity of the CylinderMarker enumeration.
"""

from rosaly_hydrogels.mesh_geometries.cylinder import CenterOfMass, CylinderGeometry, CylinderMarker, NumberOfEdges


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
	ids = {marker: ref for marker, _dim, ref in geom.identifiers}

	# BOTTOM cap should be at z=0
	assert isinstance(ids[CylinderMarker.BOTTOM], CenterOfMass)
	assert ids[CylinderMarker.BOTTOM].z == 0.0

	# TOP cap should be at z=H
	assert ids[CylinderMarker.TOP].z == hei

	# WALL should expect 2 edges (top and bottom circles)
	assert isinstance(ids[CylinderMarker.WALL], NumberOfEdges)
	assert ids[CylinderMarker.WALL].n == 2


def test_cylinder_marker_uniqueness() -> None:
	"""Ensure all CylinderMarkers are distinct."""
	markers = list(CylinderMarker)
	assert len(markers) == len(set(markers))
