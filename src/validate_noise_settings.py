"""Reproduce the development grid using only folds 1–9. No model files are written."""
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_noise import (
    FOLDS, OUTPUTS, SPECS, clip_scores, fit, load_features, metrics, training_mask,
)


def validate(model_id):
    data, features = load_features(SPECS[model_id][2])
    labels = (data["class"] == "car_horn").to_numpy()
    rows = []
    for bg_weight in (.25, .70):
        weights = np.where(labels, .04 + .96 * data.strength**2, 1.)
        weights[data.kind == "background"] = bg_weight
        weights[data.review == "negative"] = 2.
        results = {1.2: [], 1.4: []}
        for fold in FOLDS[:-1]:
            train = training_mask(data, [fold, 10])
            valid = (data.kind == "original") & (data.fold == fold)
            estimator, _ = fit(features[train], labels[train], weights[train])
            raw = estimator.predict_proba(features[valid])[:, 1]
            for rise_weight in results:
                results[rise_weight].append(clip_scores(data[valid], raw, rise_weight))
        for rise_weight, threshold in product(results, (.75, .80, .85)):
            clips = pd.concat(results[rise_weight], ignore_index=True)
            clips["triggered"] = clips.score >= threshold
            rows.append(dict(model=model_id, background_weight=bg_weight, rise_weight=rise_weight,
                             threshold=threshold, **metrics(clips)))
    return rows


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        grid = pd.DataFrame(row for model_id in SPECS for row in validate(model_id))
    grid.to_csv(OUTPUTS / "noise_settings_dev.csv", index=False, encoding="utf-8-sig")
    selected = grid[grid.recall >= .80].sort_values("f1", ascending=False).drop_duplicates("model")
    print(selected.to_string(index=False))
