import pandas as pd
import tqdm
from sklearn.model_selection import cross_validate

from ssp.data import load_share
from ssp.models import LGBMClassifierWithSSP
from ssp.utils import ModuleFeaturesIterator
from ssp.resampling import RepeatedGroupKFold, cv_results_to_df, GroupedCv5x2

# Setup data -----------------------------------------------------------------------------------------------------------
data = load_share()
modules_iterator = ModuleFeaturesIterator(
    data=data,
    out_dir="osp_predictions",  # osp stands for objective survival probability
    module_combination_depth=2,
    include_all_modules=False,
)

# Generate predictions for objective survival probability (OSP) and compute performance metrics
# for each module combination.
module_runs = []
for module_features in tqdm.tqdm(
    modules_iterator,
    desc="Predicting mortality probability for bias analysis",
):
    X = module_features.subset.copy()
    y = X.pop("target").astype(int)
    groups = X.index.get_level_values(0)

    resamples = cross_validate(
        estimator=LGBMClassifierWithSSP(n_jobs=1),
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
    module_runs.append(module_performance)

osp_performances = pd.concat(module_runs, ignore_index=True)
