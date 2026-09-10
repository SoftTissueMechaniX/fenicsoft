"""Analytical closed-form solutions used as reference or imposed fields for ANR ROSALY demos.

This sub-package gathers standalone analytical (non-FEniCS) mechanics
solutions -- currently the four-point bending solution of a circular beam
-- that are "recalled" in FE demo docstrings and used to build imposed
displacement fields, in place of contact-driven loading rigs.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
"""

from . import beam_bending
from .beam_bending import (
	FourPointBendingConfig,
	axial_bending_stress,
	bending_moment,
	deflection,
	rigid_cross_section_point_displacement,
	rotation,
	shear_force,
	shear_stress,
)

__all__ = [
	"FourPointBendingConfig",
	"axial_bending_stress",
	"beam_bending",
	"bending_moment",
	"deflection",
	"rigid_cross_section_point_displacement",
	"rotation",
	"shear_force",
	"shear_stress",
]
