"""Train and save the Mendeley plain-carbon/low-alloy yield and tensile models.

Usage: python scripts/train_mendeley_models.py
"""

from pathlib import Path

from steelselect.ml.data import (
    add_processing_type_column,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.metadata import build_model_metadata, save_model_metadata
from steelselect.ml.training import (
    build_composition_grid,
    build_mendeley_rf_pipeline,
    compare_yield_approaches,
    compute_permutation_importance,
    evaluate_mendeley_strength_models,
    percent_yield_above_tensile,
    save_mendeley_models,
    save_permutation_importance,
    summarize_fold_metrics,
    train_mendeley_strength_model,
)

RAW_DATA_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")


def _print_yield_comparison(data, yield_model, tensile_model) -> None:
    print("\n=== yield: separate models vs. ratio x tensile (same GroupKFold) ===")
    results, violations = compare_yield_approaches(data)
    print(summarize_fold_metrics(results).to_string(index=False))
    print("\n% of held-out predictions with yield > tensile (mean, std over folds):")
    print(violations.groupby("model_name")["percent_yield_above_tensile"].agg(["mean", "std"]))

    grid = build_composition_grid(data)
    direct = build_mendeley_rf_pipeline().fit(
        data[grid.columns], data["yield_strength_mpa"].to_numpy()
    )
    tensile = tensile_model.predict(grid)
    print(f"\n% of {len(grid)} grid points with yield > tensile:")
    for name, model in {"separate_models": direct, "ratio_times_tensile": yield_model}.items():
        print(f"  {name}: {percent_yield_above_tensile(model.predict(grid), tensile):.1f}")


def main() -> None:
    data = load_mendeley_steel_database(RAW_DATA_PATH)
    data = filter_plain_carbon_or_low_alloy(data)
    data = add_processing_type_column(data)
    print(f"Training rows (plain-carbon + low-alloy): {len(data)}")

    fold_results = {}
    importances = {}
    for target_column in ["yield_strength_mpa", "tensile_strength_mpa"]:
        print(f"\n=== {target_column}: GroupKFold(5) evaluation, no tuning ===")
        results = evaluate_mendeley_strength_models(data, target_column)
        fold_results[target_column] = results
        summary = summarize_fold_metrics(results)
        print(summary.to_string(index=False))

        print(f"\n--- {target_column}: permutation importance on held-out folds ---")
        importance = compute_permutation_importance(data, target_column)
        importances[target_column] = importance
        print(importance.head(10).to_string(index=False))

    yield_model = train_mendeley_strength_model(data, "yield_strength_mpa")
    tensile_model = train_mendeley_strength_model(data, "tensile_strength_mpa")
    _print_yield_comparison(data, yield_model, tensile_model)
    model_paths = save_mendeley_models(yield_model, tensile_model)
    importance_paths = save_permutation_importance(
        importances["yield_strength_mpa"], importances["tensile_strength_mpa"]
    )
    metadata_path = save_model_metadata(
        build_model_metadata(data, fold_results, importances, RAW_DATA_PATH.name)
    )

    print("\nSaved models:")
    for target_column, path in model_paths.items():
        print(f"  {target_column}: {path}")
    print("\nSaved permutation importance:")
    for target_column, path in importance_paths.items():
        print(f"  {target_column}: {path}")
    print(f"\nSaved model metadata: {metadata_path}")


if __name__ == "__main__":
    main()
