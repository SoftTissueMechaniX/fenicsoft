"""Temporary module containing a copy of the `material_factory` method.

This part of the code is meant to be merged into the `dolfin_mech` library.
"""

from typing import Dict

from dolfin_mech.kinematics import Kinematics

from .holzapfel_gasser_ogden import HolzapfelGasserOgden
from .kirchhoff import Kirchhoff


def material_factory(kinematics: Kinematics, model: str, parameters: Dict):  # type: ignore
	"""Factory function to instantiate the appropriate material model class.

	List of currently implemented laws:
		Holzapfel-Gasser-Ogden model:
			model string: "HolzapfelGasserOgden" or "HGO"
			parameters required: "k_1", "k_2"

	Args:
	    kinematics (Kinematics): An instance of a Kinematics class.
	    model (str): The name of the material model (e.g., ``"Hooke"``, ``"NeoHookean"``, ``"SVK"``).
	    parameters (dict): Material parameters passed to the model constructor.

	Returns:
	    Material: An instance of the requested material model.

	Example:
	    >>> mat = material_factory(kin, "NH", {"E": 10.0, "nu": 0.3})
	"""
	match model:
		case "HolzapfelGasserOgden" | "HGO":
			material = HolzapfelGasserOgden(kinematics, parameters)
		case "SaintVenantKirchoff" | "SVK":
			material = Kirchhoff(kinematics, parameters)
		case _:
			raise ValueError('Material model ("' + model + '") not recognized. Aborting.')
	return material
