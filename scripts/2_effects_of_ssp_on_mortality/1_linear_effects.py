import tqdm
import numpy as np
import pandas as pd

from econml import dml
from lightgbm import LGBMClassifier, LGBMRegressor

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from ssp.utils import ModuleFeaturesIterator, check_lpm_predictions
from ssp.data import load_share, split_Y_T_W_groups
from ssp.models import (
    generate_crossfitted_nuisance_predictions,
    estimate_cluster_robust_final_stage,
)


# Prepare estimation ---------------------------------------------------------------------------------------------------
data = load_share()
module_iterator = ModuleFeaturesIterator(
    data=data,
    out_dir="linear_effects",
    module_combination_depth=1,
    include_all_modules=True,
)

# Run estimation for each module ---------------------------------------------------------------------------------------
linear_effects = []
for module_features in tqdm.tqdm(module_iterator, desc="Fitting linear effects"):
    # Prepare inputs
    subset = module_features.subset.copy()
    Y, T, W, groups = split_Y_T_W_groups(data=subset)
    cv = GroupKFold(n_splits=3, random_state=13, shuffle=True)
    model_y = LGBMClassifier(objective="binary", max_bin=63, n_jobs=-1, verbose=-1)
    model_t = LGBMRegressor(n_jobs=-1, max_bin=63, verbose=-1)

    # Cross-fit first-stage nuisance predictions models
    g_hat, m_hat, SSPs = generate_crossfitted_nuisance_predictions(
        model_y=model_y,
        model_t=model_t,
        W=W,
        Y=Y,
        T=T,
        groups=groups,
        cv=cv,
    )

    # Compute final stage residual-on-residual regression with cluster-robust standard errors
    dml_clustered = estimate_cluster_robust_final_stage(
        Y=Y,
        T=SSPs,
        g_hat=g_hat,
        m_hat=m_hat,
        groups=groups,
    )

    # Cross-check validity of the approach. Fit EconML DML model. This is to compare econMLs point
    # estimation with ours, but we will not use econML's inference, as it cannot handle clusters.
    model = dml.DML(
        model_y=clone(model_y),
        model_t=clone(model_t),
        model_final=LinearRegression(
            fit_intercept=False
        ),  # Cannot add regression model handelling cluster here, as DML does not pass groups to the fina-stage model
        allow_missing=True,
        fit_cate_intercept=True,
        discrete_outcome=True,
        discrete_treatment=False,
        cv=cv,
    )
    model.fit(Y=Y.astype("category"), T=T, W=W, groups=groups)
    effect_econml = float(np.ravel(model.const_marginal_ate())[0])

    # Check if the point estimates are similar
    assert (
        abs(dml_clustered["effect"][0] - effect_econml) < 1e-3
    ), "Clustered OLS effect and econML diverge more than expected. Check implementation."

    # Compute model prediction to check the validity of linear probability model
    y_hat = g_hat + dml_clustered["effect"][0] * (SSPs - m_hat)
    module_results = dml_clustered.assign(
        **{
            "modules": module_features.modules_str,
            "alpha": 0.05,
            "effect_econml": effect_econml,
            **check_lpm_predictions(y_hat),
        }
    )

    module_features.write_to_disc(module_results)
    linear_effects.append(module_results)

linear_effects = pd.concat(linear_effects, ignore_index=True)
