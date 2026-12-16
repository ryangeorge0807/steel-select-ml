"""Carbon-equivalent calculation interface."""

from steelselect.schema import Composition

# International Institute of Welding (IIW) carbon-equivalent formula,
# widely used for structural/low-alloy steel weldability assessment:
# CE = C + Mn/6 + (Cr+Mo+V)/5 + (Ni+Cu)/15
IIW_MANGANESE_DIVISOR = 6.0
IIW_CR_MO_V_DIVISOR = 5.0
IIW_NI_CU_DIVISOR = 15.0


def calculate_carbon_equivalent(composition: Composition) -> float:
    """Calculate the IIW carbon equivalent for a composition.

    Elements absent from `composition` are treated as 0. Higher values
    indicate lower weldability (greater hardenability/cracking risk).
    """
    def get(element: str) -> float:
        return composition.get(element, 0.0)

    return (
        get("C")
        + get("Mn") / IIW_MANGANESE_DIVISOR
        + (get("Cr") + get("Mo") + get("V")) / IIW_CR_MO_V_DIVISOR
        + (get("Ni") + get("Cu")) / IIW_NI_CU_DIVISOR
    )
