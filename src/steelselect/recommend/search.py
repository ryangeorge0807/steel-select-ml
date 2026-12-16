"""Composition search interface."""

from collections.abc import Mapping, Sequence

from steelselect.schema import Composition, CompositionRange


def search_compositions(
    target_strengths_mpa: Mapping[str, float],
    composition_ranges: Mapping[str, CompositionRange],
) -> Sequence[Composition]:
    """Find compositions that satisfy requested strengths and ranges.

    TODO: Implement a search strategy after validated models and constraints
    are available.
    """
    raise NotImplementedError("TODO: implement composition search")
