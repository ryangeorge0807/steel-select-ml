"""Carbon-equivalent calculation interface."""

from steelselect.schema import Composition


def calculate_carbon_equivalent(composition: Composition) -> float:
    """Calculate carbon equivalent for a composition.

    TODO: Choose a documented equation appropriate to the target steel domain.
    """
    raise NotImplementedError("TODO: implement carbon-equivalent calculation")
