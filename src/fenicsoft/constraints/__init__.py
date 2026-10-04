"""dolfin_mech-compatible constraints beyond the built-in scalar ``Constraint``.

Author:
	Thomas Lavigne (École Polytechnique, Palaiseau, France)
Date:
	2026
"""

from .expression_face_constraint import ExpressionFaceConstraint

__all__ = [
	"ExpressionFaceConstraint",
]
