"""Train and save the Mendeley plain-carbon/low-alloy yield and tensile models.

Usage: python scripts/train_mendeley_models.py
"""

from pathlib import Path

from steelselect.ml.data import (
    add_processing_type_column,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.training import (
    compute_permutation_importance,
    evaluate_mendeley_strength_models,
    save_mendeley_models,
    save_permutation_importance,
    summarize_fold_metrics,
    train_mendeley_strength_model,
)

RAW_DATA_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")


def main() -> None:
    data = load_mendeley_steel_database(RAW_DATA_PATH)
    data = filter_plain_carbon_or_low_alloy(data)
    data = add_processing_type_column(data)
    print(f"Training rows (plain-carbon + low-alloy): {len(data)}")

    importances = {}
    for target_column in ["yield_strength_mpa", "tensile_strength_mpa"]:
        print(f"\n=== {target_column}: GroupKFold(5) evaluation, no tuning ===")
        results = evaluate_mendeley_strength_models(data, target_column)
        summary = summarize_fold_metrics(results)
        print(summary.to_string(index=False))

        print(f"\n--- {target_column}: permutation importance on held-out folds ---")
        importance = compute_permutation_importance(data, target_column)
        importances[target_column] = importance
        print(importance.head(10).to_string(index=False))

    yield_model = train_mendeley_strength_model(data, "yield_strength_mpa")
    tensile_model = train_mendeley_strength_model(data, "tensile_strength_mpa")
    model_paths = save_mendeley_models(yield_model, tensile_model)
    importance_paths = save_permutation_importance(
        importances["yield_strength_mpa"], importances["tensile_strength_mpa"]
    )

    print("\nSaved models:")
    for target_column, path in model_paths.items():
        print(f"  {target_column}: {path}")
    print("\nSaved permutation importance:")
    for target_column, path in importance_paths.items():
        print(f"  {target_column}: {path}")


if __name__ == "__main__":
    main()
