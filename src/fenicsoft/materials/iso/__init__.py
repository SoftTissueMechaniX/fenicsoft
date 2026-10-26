r"""Isotropic hyperelastic laws: neo-Hooke, Saint Venant-Kirchhoff, exponential.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import exponential, kirchhoff, neo_hooke

__all__ = [
	"exponential",
	"kirchhoff",
	"neo_hooke",
]
