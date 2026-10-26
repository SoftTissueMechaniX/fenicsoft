r"""Volumetric penalties :math:`\Psi_{vol}(J)` for near-incompressibility: quadratic, log-quadratic, Ogden.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .log_quad import LogQuadraticVolumetricPenalty
from .ogden import OgdenVolumetricPenalty
from .parameters import VolumetricPenaltyParameters
from .quad import QuadraticVolumetricPenalty

__all__ = [
	"LogQuadraticVolumetricPenalty",
	"OgdenVolumetricPenalty",
	"QuadraticVolumetricPenalty",
	"VolumetricPenaltyParameters",
]
