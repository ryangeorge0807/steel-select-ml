"""Data loading interfaces for SteelSelect."""

from pathlib import Path

import pandas as pd

NIMS_SOURCE = "NIMS"
SOURCE_COLUMN = "source"

# Mendeley "A database of mechanical properties of steels" (jmwb9ddd43), raw
# column names as they appear in the downloaded .xlsx, mapped to the names
# used everywhere else in this project.
MENDELEY_COLUMN_RENAME = {
    "Entry": "entry",
    "Name": "name",
    "Processing condition": "processing_condition",
    "Cluster Number (0 to 11)": "cluster_number",
    "Cluster label": "cluster_label",
    "(Ultimate) Tensile strength (MPa)": "tensile_strength_mpa",
    "Yield strength (MPa)": "yield_strength_mpa",
    "Ductility (%)": "ductility_percent",
}

# All reported composition elements except Fe, which is reported as the
# balance (100 - sum of the others) rather than an independent measurement.
MENDELEY_COMPOSITION_COLUMNS = [
    "C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu", "Al",
    "N", "Ti", "S", "Zr", "P", "Nb", "B", "Co",
]

# Model inputs. P and S are left out: the forests learned a large negative
# effect of P on tensile strength that contradicts metallurgy, and dropping
# both costs little R2 (see README "Model without P and S").
MENDELEY_MODEL_ELEMENT_COLUMNS = [
    element for element in MENDELEY_COMPOSITION_COLUMNS if element not in ("P", "S")
]

# Classic alloying additions used to tell plain-carbon and low-alloy steels
# apart from stainless/high-alloy/superalloy grades. Mn, Si, Cu, Al, P, S, N
# are treated as common/residual elements present in ordinary steel, per the
# AISI/SAE carbon-steel convention, and excluded from this list.
MENDELEY_ALLOY_ELEMENT_COLUMNS = ["Cr", "Ni", "Mo", "V", "Nb", "Ti", "Co", "B", "Zr"]

# AISI/SAE-style thresholds: carbon steel has no significant alloying
# addition and Mn/Si within ordinary ranges; low-alloy steel has up to ~5%
# total alloying content, which already keeps Cr (one of the summed
# elements) well under the ~10.5% stainless threshold without a separate
# Cr check.
PLAIN_CARBON_MAX_ALLOY_ELEMENT_PERCENT = 0.10
PLAIN_CARBON_MAX_MN_PERCENT = 1.65
PLAIN_CARBON_MAX_SI_PERCENT = 0.60
LOW_ALLOY_MAX_ALLOY_SUM_PERCENT = 5.0

# Coarse processing type parsed from the free-text `processing_condition`
# column using keyword rules only -- never property values -- so the
# category is derivable for a brand-new, unmeasured composition.
PROCESSING_TYPE_COLUMN = "processing_type"
PROCESSING_TYPE_CATEGORIES = [
    "annealed",
    "normalized",
    "hot_rolled",
    "quenched_and_tempered",
    "carburized",
    "other",
]

# Human-readable labels for PROCESSING_TYPE_CATEGORIES, for UI display.
PROCESSING_TYPE_DISPLAY_NAMES: dict[str, str] = {
    "annealed": "Annealed",
    "normalized": "Normalized",
    "hot_rolled": "Hot rolled",
    "quenched_and_tempered": "Quenched & tempered",
    "carburized": "Carburized",
    "other": "Other",
}


def load_composition_data(path: Path) -> pd.DataFrame:
    """Load composition and strength records from a project data file.

    TODO: Define the supported file formats and dataset schema before loading.
    """
    raise NotImplementedError("TODO: implement composition data loading")


def filter_nims_source(data: pd.DataFrame) -> pd.DataFrame:
    """Return only the rows sourced from NIMS, leaving `data` unmodified."""
    return data[data[SOURCE_COLUMN] == NIMS_SOURCE].reset_index(drop=True)


def load_mendeley_steel_database(path: Path) -> pd.DataFrame:
    """Load the Mendeley steel mechanical-properties database (jmwb9ddd43).

    Reads the single-sheet workbook as-is, drops the blank spacer columns
    Excel left in place, drops the duplicate "Cluster Number" column, and
    renames the remaining columns to snake_case. The source file itself is
    never written to.
    """
    raw = pd.read_excel(path, sheet_name="Sheet1")
    renamed = raw.rename(columns=MENDELEY_COLUMN_RENAME)
    keep_columns = (
        ["entry", "name", "processing_condition", "cluster_number", "cluster_label"]
        + MENDELEY_COMPOSITION_COLUMNS
        + ["Fe", "tensile_strength_mpa", "yield_strength_mpa", "ductility_percent"]
    )
    return renamed[keep_columns].reset_index(drop=True)


def filter_plain_carbon_or_low_alloy(data: pd.DataFrame) -> pd.DataFrame:
    """Return rows classified as plain-carbon or low-alloy steel.

    A row is plain-carbon when every classic alloying element is below
    `PLAIN_CARBON_MAX_ALLOY_ELEMENT_PERCENT` and Mn/Si are within ordinary
    carbon-steel limits. A row is low-alloy when it is not plain-carbon and
    its alloying elements sum to no more than `LOW_ALLOY_MAX_ALLOY_SUM_PERCENT`
    -- since Cr is one of the (non-negative) summed elements, this already
    keeps Cr far below the ~10.5% stainless threshold, so no separate Cr
    check is needed. Rows meeting neither rule (e.g. stainless, maraging, or
    other high-alloy grades) are excluded.
    """
    alloy = data[MENDELEY_ALLOY_ELEMENT_COLUMNS]
    is_plain_carbon = (
        (alloy.max(axis=1) < PLAIN_CARBON_MAX_ALLOY_ELEMENT_PERCENT)
        & (data["Mn"] <= PLAIN_CARBON_MAX_MN_PERCENT)
        & (data["Si"] <= PLAIN_CARBON_MAX_SI_PERCENT)
    )
    is_low_alloy = ~is_plain_carbon & (alloy.sum(axis=1) <= LOW_ALLOY_MAX_ALLOY_SUM_PERCENT)
    return data[is_plain_carbon | is_low_alloy].reset_index(drop=True)


def parse_processing_type(processing_condition: str) -> str:
    """Classify a free-text processing condition into a coarse type by keyword only.

    Uses simple substring rules on the text alone -- never property values --
    so the category is derivable for a brand-new, unmeasured composition.
    Checked in priority order because a single description can mention more
    than one keyword (e.g. a carburized-and-tempered case-hardening route);
    the earliest matching rule wins.
    """
    text = str(processing_condition).lower()
    if "carburiz" in text:
        return "carburized"
    if "quench" in text and "temper" in text:
        return "quenched_and_tempered"
    if "normalized" in text:
        return "normalized"
    if "anneal" in text:
        return "annealed"
    if "hot rolled" in text:
        return "hot_rolled"
    return "other"


def add_processing_type_column(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `data` with a `processing_type` column parsed from `processing_condition`."""
    result = data.copy()
    result[PROCESSING_TYPE_COLUMN] = result["processing_condition"].map(parse_processing_type)
    return result
