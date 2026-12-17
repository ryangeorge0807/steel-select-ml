"""Compare feature sets: +cluster, +processing type, and with vs. without P and S.

Usage: PYTHONPATH=src python scripts/compare_feature_sets.py

This is a diagnostic report following up on a code-review finding that
`cluster_number` (a label the Mendeley dataset's own authors assigned,
by an undocumented method, before any train/test split existed) might be
acting more like a strength-level proxy than a reproducible processing
descriptor. It does not change the Streamlit app's model.
"""

from pathlib import Path

import pandas as pd

from steelselect.ml.data import (
    PROCESSING_TYPE_CATEGORIES,
    PROCESSING_TYPE_COLUMN,
    add_processing_type_column,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.training import (
    evaluate_mendeley_element_exclusion,
    evaluate_mendeley_feature_sets,
    summarize_fold_metrics,
)

RAW_DATA_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")
SAMPLES_PER_TYPE = 4

# Keyword a cluster_label would be expected to contain if its rows were
# truly dominated by the matching parsed processing_type. "other" has no
# single keyword, so it is never flagged.
EXPECTED_LABEL_KEYWORD = {
    "annealed": "anneal",
    "normalized": "normali",
    "hot_rolled": "hot rolled",
    "quenched_and_tempered": "quench",
    "carburized": "carburiz",
    "other": None,
}


def _print_sample_processing_strings(data: pd.DataFrame) -> None:
    print("\n=== Sample `processing_condition` strings per parsed processing_type ===")
    counts = data[PROCESSING_TYPE_COLUMN].value_counts()
    for processing_type in PROCESSING_TYPE_CATEGORIES:
        samples = (
            data.loc[data[PROCESSING_TYPE_COLUMN] == processing_type, "processing_condition"]
            .drop_duplicates()
            .head(SAMPLES_PER_TYPE)
            .tolist()
        )
        print(f"\n{processing_type} ({counts.get(processing_type, 0)} rows):")
        for sample in samples:
            print(f"  - {sample}")


def _print_cluster_processing_type_mismatches(data: pd.DataFrame) -> None:
    print("\n=== cluster_label vs. parsed processing_type mismatches ===")
    print(
        "Flags any (cluster_label, processing_type) pair where the "
        "processing_type's keyword does not literally appear in that "
        "cluster's own label text.\n"
    )

    pairs = data.groupby(["cluster_label", PROCESSING_TYPE_COLUMN]).size().reset_index(name="n_rows")
    flagged = 0
    for _, row in pairs.iterrows():
        keyword = EXPECTED_LABEL_KEYWORD[row[PROCESSING_TYPE_COLUMN]]
        label_text = str(row["cluster_label"]).lower()
        if keyword is not None and keyword not in label_text:
            flagged += 1
            print(
                f"  MISMATCH: cluster_label={row['cluster_label']!r} "
                f"processing_type={row[PROCESSING_TYPE_COLUMN]!r} ({row['n_rows']} rows)"
            )
    print(f"\n{flagged} of {len(pairs)} (cluster_label, processing_type) pairs flagged.")


def main() -> None:
    data = load_mendeley_steel_database(RAW_DATA_PATH)
    data = filter_plain_carbon_or_low_alloy(data)
    data = add_processing_type_column(data)

    print(f"Rows: {len(data)}")
    print(data[PROCESSING_TYPE_COLUMN].value_counts())

    _print_sample_processing_strings(data)
    _print_cluster_processing_type_mismatches(data)

    for target_column in ["yield_strength_mpa", "tensile_strength_mpa"]:
        print(f"\n=== {target_column}: composition-only vs. +cluster vs. +processing_type ===")
        results = evaluate_mendeley_feature_sets(data, target_column)
        summary = summarize_fold_metrics(results)
        print(summary.to_string(index=False))

        print(f"\n=== {target_column}: production model with vs. without P and S ===")
        results = evaluate_mendeley_element_exclusion(data, target_column)
        print(summarize_fold_metrics(results).to_string(index=False))


if __name__ == "__main__":
    main()
