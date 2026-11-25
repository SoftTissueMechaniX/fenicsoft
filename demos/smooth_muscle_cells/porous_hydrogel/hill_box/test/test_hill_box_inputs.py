"""Integration: ``UserInputs`` of the Hill box demo rejects an unknown option at construction."""

from typing import Any, get_args

import pytest
from demos.smooth_muscle_cells.porous_hydrogel.hill_box import hill_box_uniaxial as demo


@pytest.mark.parametrize("name", ["permeability_law", "volumetric_law", "see_variant", "pee_variant"])
def test_unknown_option_raises(name: str) -> None:
	"""A value outside the ``Literal`` stops before any mesh or solve."""
	with pytest.raises(ValueError, match=name):
		options: dict[str, Any] = {name: "typo"}
		demo.UserInputs(**options)


def test_defaults_are_valid() -> None:
	"""Every default lies in its ``Literal``."""
	inputs = demo.UserInputs()
	for name, choices in demo._CHOICES.items():  # pyright: ignore[reportPrivateUsage]
		assert getattr(inputs, name) in get_args(choices)
