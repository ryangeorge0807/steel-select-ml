"""Train and save the Mendeley plain-carbon/low-alloy yield and tensile models.

Usage: python scripts/train_mendeley_models.py
"""

from pathlib import Path

from steelselect.ml.data import filter_plain_carbon_or_low_alloy, load_mendeley_steel_database
from steelselect.ml.training import (
    evaluate_mendeley_strength_models,
    save_mendeley_models,
    summarize_fold_metrics,
    train_mendeley_strength_model,
)

RAW_DATA_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")


def main() -> None:
    data = load_mendeley_steel_database(RAW_DATA_PATH)
    data = filter_plain_carbon_or_low_alloy(data)
    print(f"Training rows (plain-carbon + low-alloy): {len(data)}")

    for target_column in ["yield_strength_mpa", "tensile_strength_mpa"]:
        print(f"\n=== {target_column}: GroupKFold(5) evaluation, no tuning ===")
        results = evaluate_mendeley_strength_models(data, target_column)
        summary = summarize_fold_metrics(results)
        print(summary.to_string(index=False))

    yield_model = train_mendeley_strength_model(data, "yield_strength_mpa")
    tensile_model = train_mendeley_strength_model(data, "tensile_strength_mpa")
    paths = save_mendeley_models(yield_model, tensile_model)

    print("\nSaved models:")
    for target_column, path in paths.items():
        print(f"  {target_column}: {path}")


if __name__ == "__main__":
    main()
