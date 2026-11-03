r"""Fluid (pore pressure) stress of the momentum row, PK1 and PK2 forms.

The pressure acts on the non-cell part of the mixture, :math:`\boldsymbol\sigma_f = -(1-\phi_c)\,p\,\mathbf I`
with :math:`\phi_c = \Phi_c/J`. Biphasic mixture (solid + liquid): leave ``phi_c`` at 0 (default).

Author:
    Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
    2026
"""

from . import pk1, pk2

__all__ = [
	"pk1",
	"pk2",
]
