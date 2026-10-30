r"""Cell haptotaxis operators: flux up the substrate gradient (constant or saturated), substrate projection.

Author:
    Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
    2026
"""

from .constant import (
	HaptotaxisFlux,
	HaptotaxisFluxSmooth,
)
from .internal_variable import SubstrateProjection
from .saturated import (
	SaturatedHaptotaxisFlux,
	SaturatedHaptotaxisFluxSmooth,
)

__all__ = [
	"HaptotaxisFlux",
	"HaptotaxisFluxSmooth",
	"SaturatedHaptotaxisFlux",
	"SaturatedHaptotaxisFluxSmooth",
	"SubstrateProjection",
]
