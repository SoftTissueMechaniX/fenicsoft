"""Unit tests for the box geometry definition.

This module validates the coordinate calculations for box faces and
the integrity of the BoxMarker enumeration.
"""

from rosaly_hydrogels.mesh_geometries.box import BoxGeometry, BoxMarker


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
	ids = {marker: bbox for marker, _dim, bbox in geom.identifiers}

	# TOP face should be at z = H
	assert ids[BoxMarker.TOP].x_min == (0.0, 0.0, hei)
	assert ids[BoxMarker.TOP].x_max == (len, wid, hei)

	# RIGHT face should be at x = L
	assert ids[BoxMarker.RIGHT].x_min == (len, 0.0, 0.0)
	assert ids[BoxMarker.RIGHT].x_max == (len, wid, hei)

	# DOMAIN should cover the whole volume
	assert ids[BoxMarker.DOMAIN].x_min == (0.0, 0.0, 0.0)
	assert ids[BoxMarker.DOMAIN].x_max == (len, wid, hei)


def test_box_marker_uniqueness() -> None:
	"""Ensure all BoxMarkers are unique and distinct from base Marker."""
	markers = list(BoxMarker)
	assert len(markers) == len(set(markers))
	assert BoxMarker.LEFT != BoxMarker.RIGHT
