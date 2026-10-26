r"""Nondimensionalization utilities for the porous microtissue-pillar demo.

Status:
	:class:`CharacteristicScales` is active -- ``playground_biaxial_porous_spherical.py`` uses it
	unconditionally (via ``UserInputs.scales``) to rescale mesh coordinates, the liquid-pressure
	subsol, and every affected operator's ``scale_factor`` whenever ``UserInputs.nondimensionalize``
	is True. :class:`ScaledKinematics` is dormant -- built and unit-tested, exported here, but not
	currently constructed anywhere in the active pipeline; see its own module docstring for why.
	Kept local to this demo (``src/``, with tests in the sibling ``test/`` folder) rather than
	promoted to a ``fenicsoft.scaling`` package, since both remain demo-specific for now.

Main Features:
	:class:`CharacteristicScales`: four base characteristic scales (length, stress, time,
	density) plus the paired ``nondimensionalize_*``/``redimensionalize_*`` conversions derived
	from them.

	:class:`ScaledKinematics`: drop-in replacement for ``dolfin_mech.kinematics.Kinematics`` that
	redimensionalizes its ``U`` argument by a ``length_scale`` before computing the deformation
	gradient -- useful for a mesh-left-physical variant of the nondimensionalization, but not the
	one the active pipeline uses (which rescales the mesh coordinates themselves instead; see
	``ScaledKinematics``'s own module docstring, "Why this is currently unused").

Note:
	Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from .characteristic_scales import CharacteristicScales
from .scaled_kinematics import ScaledKinematics

__all__ = [
	"CharacteristicScales",
	"ScaledKinematics",
]
