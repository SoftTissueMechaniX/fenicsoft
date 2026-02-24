"""Unit tests for the rectangle geometry definition.

This module validates the 2D coordinate logic for rectangle edges and
the integrity of the RectangleMarker enumeration.
"""

from rosaly_hydrogels.mesh_geometries.rectangle import RectangleGeometry, RectangleMarker


def test_rectangle_geometry_initialization() -> None:
	"""Verify that RectangleGeometry correctly stores dimensions and ref_lengths."""
	len, wid = 10.0, 2.0
	geom = RectangleGeometry(length=len, width=wid)
	assert geom.length == len
	assert geom.width == wid
	# ref_lengths should be (len, wid, min(len, wid))
	assert geom.ref_lengths == (10.0, 2.0, 2.0)


def test_rectangle_identifiers_logic() -> None:
	"""Verify that 1D bounding boxes for edges are correctly calculated.

	Specifically checks the RIGHT and BACK edges for correct coordinate alignment.
	"""
	len, wid = 5.0, 3.0
	geom = RectangleGeometry(length=len, width=wid)
	ids = {marker: bbox for marker, _dim, bbox in geom.identifiers}

	# RIGHT edge should be a line at x = len, from y=0 to y=wid
	assert ids[RectangleMarker.RIGHT].x_min == (len, 0.0, 0.0)
	assert ids[RectangleMarker.RIGHT].x_max == (len, wid, 0.0)

	# BACK edge should be a line at y = wid, from x=0 to x=L
	assert ids[RectangleMarker.BACK].x_min == (0.0, wid, 0.0)
	assert ids[RectangleMarker.BACK].x_max == (len, wid, 0.0)

	# DOMAIN should cover the 2D area
	assert ids[RectangleMarker.DOMAIN].x_min == (0.0, 0.0, 0.0)
	assert ids[RectangleMarker.DOMAIN].x_max == (len, wid, 0.0)


def test_rectangle_marker_values() -> None:
	"""Ensure RectangleMarkers are distinct and properly enumerated."""
	assert RectangleMarker.LEFT != RectangleMarker.RIGHT
	assert len(set(RectangleMarker)) == 5
