import tqdm
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_validate

from ssp.data import load_share
from ssp.utils import ModuleFeaturesIterator
from ssp.resampling import cv_results_to_df, GroupedCv5x2

# Setup data -----------------------------------------------------------------------------------------------------------
data = load_share()
data["target"] = data.pop("ex009_")
module_iterator = ModuleFeaturesIterator(
    data=data,
    out_dir="ssp_predictions",
    module_combination_depth=2,
    include_all_modules=False,
)

# Generate predictions for SSP and compute performance metrics for each module combination.-----------------------------
ssp_performances = pd.DataFrame()
for module_features in tqdm.tqdm(module_iterator, "Predicting SSPs for bias analysis"):
    # Prepare inputs
    X = module_features.subset.copy()
    y = X.pop("target")
    X = X.drop(columns=X.filter(regex="^ex009_").columns).copy()

    # Run cross validation
    resamples = cross_validate(
        estimator=LGBMRegressor(
            verbose=0,
            max_bin=63,  # Faster training
            n_jobs=1,
        ),
        X=X,
        y=y,
        error_score="raise",
        cv=GroupedCv5x2,
        scoring=["neg_mean_squared_error", "neg_mean_absolute_error", "r2"],
        n_jobs=-1,
        groups=X.index.get_level_values(0),
    )

    module_performance = cv_results_to_df(
        resamples, modules=module_features.modules_str
    )
    module_features.write_to_disc(module_performance)
    ssp_performances = pd.concat(
        [ssp_performances, module_performance], ignore_index=True
    )
