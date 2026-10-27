r"""Characteristic scales :math:`L_0, \mu_0, t_0, \rho_0` for the dimensionless residuals.

* :mod:`.characteristic_scales`: :class:`CharacteristicScales`, :math:`t_0 = L_0^2 \eta/(k \kappa)` and the
  conversions :math:`\hat x = x/X_0`, :math:`x = X_0 \hat x` (floats and UFL expressions).
* :mod:`.time_steps`: steps and write periods of the integrator in :math:`\hat t = t/t_0`.

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from . import characteristic_scales, time_steps
from .characteristic_scales import CharacteristicScales
from .time_steps import nondimensionalize_step, nondimensionalize_write_period

__all__ = [
	"CharacteristicScales",
	"characteristic_scales",
	"nondimensionalize_step",
	"nondimensionalize_write_period",
	"time_steps",
]
