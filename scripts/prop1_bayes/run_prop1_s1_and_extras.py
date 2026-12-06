"""Recompute S1, DeWitt, ALICE, threshold and biopsy endpoints from the production outer fits."""

from run_prop1_bayes_full import OUT_DIR, fit_models, load_inputs, model_hits

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data, folds = load_inputs("subfamily")
    model_hits("subfamily", data, fit_models(data, folds))
