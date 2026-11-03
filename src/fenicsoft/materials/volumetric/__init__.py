r"""Volumetric penalties :math:`\Psi_{vol}(J)` for near-incompressibility: quadratic, log-quadratic, Ogden.

:mod:`~fenicsoft.materials.volumetric.compaction`: drained-skeleton energy with a compaction point
:math:`J_{\min} = \Phi_{s,0} + \Phi_c` (:math:`W \to \infty` when :math:`J \to J_{\min}^+`).

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .compaction import CompactionVolumetricPenalty, CompactionVolumetricPenaltyParameters
from .log_quad import LogQuadraticVolumetricPenalty
from .ogden import OgdenVolumetricPenalty
from .parameters import VolumetricPenaltyParameters
from .quad import QuadraticVolumetricPenalty

__all__ = [
	"CompactionVolumetricPenalty",
	"CompactionVolumetricPenaltyParameters",
	"LogQuadraticVolumetricPenalty",
	"OgdenVolumetricPenalty",
	"QuadraticVolumetricPenalty",
	"VolumetricPenaltyParameters",
]
