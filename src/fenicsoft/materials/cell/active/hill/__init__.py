r"""Hill chain SEE -- (CE :math:`\parallel` PEE): UFL functions and active stress law.

Series elastic element (SEE) in series with a contractile element (CE), the CE in parallel with a passive
element (PEE).

* :mod:`~fenicsoft.materials.cell.active.hill.functions`: UFL tensions and energies of the elements,
  :math:`f_{FL}`, :math:`h(D_a)`.
* :mod:`~fenicsoft.materials.cell.active.hill.law`: stress branch :math:`\mathbf S_h` of :math:`R_u`,
  :func:`~fenicsoft.materials.cell.active.hill.law.check_uniqueness`.

The CE evolution :math:`R_a` is :class:`~fenicsoft.operators.cell.hill.contractile_evolution.ContractileEvolution`.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    2026
"""

from . import functions
from .law import Constitutive, Parameters, check_uniqueness

__all__ = ["check_uniqueness", "Constitutive", "functions", "Parameters"]
