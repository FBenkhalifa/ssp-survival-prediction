import tqdm
import pandas as pd

from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from ssp.data import load_share
from ssp.resampling import GroupedCv5x2
from ssp.utils import ModuleFeaturesIterator
from ssp.models import LGBMClassifierWithSSP, LGBMClassifierWithoutSSP


# Prepare data --------------------------------------------------------------------------------------
data = load_share()
module_iterator = ModuleFeaturesIterator(
    data=data,
    out_dir="added_value",
    module_combination_depth=1,
    include_all_modules=True,
)

module_runs = []

# Gemerate cross-validated performance metrics for models with and without SSP features --------------------------------
for module_features in tqdm.tqdm(module_iterator, desc="Computing added value"):
    X = module_features.subset.copy()
    y = X.pop("target").astype(int)
    groups = X.index.get_level_values(0)

    # Estimate models on each fold and compute performance metrics.
    # To apply Dietterich's 5x2 approach, we need to be able to access repad_id and fold_id
    # directly, so we cannot use cross_validate here.
    module_run = []
    for train_idx, test_idx, repeat_id, fold_id in GroupedCv5x2.split(
        X, y, groups, return_repeat_id=True
    ):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        for with_treatment, model in [
            (True, LGBMClassifierWithSSP()),
            (False, LGBMClassifierWithoutSSP()),
        ]:
            model.fit(X_train, y_train)

            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)

            module_run.append(
                {
                    "modules": module_features.modules_str,
                    "repeat_id": repeat_id,
                    "fold_id": fold_id,
                    "with_treatment": with_treatment,
                    "roc_auc": roc_auc_score(y_test, y_prob),
                    "balanced_accuracy_score": balanced_accuracy_score(y_test, y_pred),
                }
            )

    module_df = pd.DataFrame(module_run)
    module_features.write_to_disc(module_df)
    module_runs.extend(module_run)

performances = pd.DataFrame(module_runs)
