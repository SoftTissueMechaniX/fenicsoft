r"""Active cell stress laws.

* :mod:`.activation`: activation schedule :math:`\alpha(t)` (constant, ramp, :math:`g(t)` per step), shared by the laws.
* :mod:`.iso`: isotropic active stress.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import activation, iso

__all__ = [
	"activation",
	"iso",
]
