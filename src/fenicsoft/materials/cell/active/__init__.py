r"""Active cell stress laws.

* :mod:`.activation`: activation schedule :math:`\alpha(t)` (constant, ramp, :math:`g(t)` per step), shared by the laws;
  ``ActivatedStep`` carries the config of its step.
* :mod:`.iso`: isotropic active stress.
* :mod:`~fenicsoft.materials.cell.active.hill`: Hill chain SEE -- (CE :math:`\parallel` PEE), stress branch of
  :math:`R_u`.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import activation, hill, iso

__all__ = [
	"activation",
	"hill",
	"iso",
]
