import tqdm
import pandas as pd
from sklearn.model_selection import cross_validate

from ssp.data import load_share
from ssp.utils import ModuleFeaturesIterator
from ssp.resampling import cv_results_to_df, GroupedCv5x2
from ssp.models import LGBMClassifierWithSSP, LGBMClassifierWithoutSSP

# Prepare data --------------------------------------------------------------------------------------
data = load_share()
module_iterator = ModuleFeaturesIterator(
    data=data, out_dir="information_substitution", module_combination_depth=1
)

# Generate predictions and performance metrics -----------------------------------------------------
cv_performances = []
for module_features in tqdm.tqdm(
    module_iterator,
    desc="Computing information substitution value",
):
    # Prepare inputs
    X = module_features.subset.copy()
    y = X.pop("target").astype(int)
    groups = X.index.get_level_values(0)

    # Baseline (^$) keeps SSP; all other modules drop SSP
    estimator = (
        LGBMClassifierWithSSP()
        if module_features.modules == ["^$"]
        else LGBMClassifierWithoutSSP()
    )

    resamples = cross_validate(
        estimator=estimator,
        X=X,
        y=y,
        scoring=["balanced_accuracy", "roc_auc"],
        error_score="raise",
        cv=GroupedCv5x2,
        n_jobs=-1,
        groups=groups,
    )

    module_performance = cv_results_to_df(
        resamples, modules=module_features.modules_str
    )
    module_features.write_to_disc(module_performance)
    cv_performances.append(module_performance)

cv_performances = pd.concat(cv_performances, ignore_index=True)
