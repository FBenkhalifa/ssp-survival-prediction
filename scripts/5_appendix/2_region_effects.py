import pandas as pd

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import GroupKFold

from ssp.utils import ModuleFeaturesIterator
from ssp.models import (
    generate_crossfitted_nuisance_predictions,
    estimate_cluster_robust_final_stage,
)
from ssp.data import load_share, split_Y_T_W_groups, country_to_region


# Prepare data for estimation ------------------------------------------------------------------------------------------
data = load_share()
data["country"] = (
    data["country"].map(country_to_region).fillna("Other")
)  # Concert country to region, with missing mapped to "Other"
module_features = ModuleFeaturesIterator(
    data=data, out_dir="region_effects"
).all_modules()
subset = module_features.subset.copy()
X = pd.get_dummies(subset.pop("country"), drop_first=False)
Y, T, W, groups = split_Y_T_W_groups(data=subset)

# Run estimation ------------------------------------------------------------------------------------------------------
cv = GroupKFold(n_splits=3, random_state=13, shuffle=True)
model_y = LGBMClassifier(objective="binary", max_bin=63, n_jobs=-1, verbose=-1)
model_t = LGBMRegressor(n_jobs=-1, max_bin=63, verbose=-1)

# Cross-fit first-stage nuisance predictions models
g_hat, m_hat, SSPs = generate_crossfitted_nuisance_predictions(
    model_y=model_y,
    model_t=model_t,
    W=pd.concat([X, W], axis=1),
    Y=Y,
    T=T,
    groups=groups,
    cv=cv,
)

# Compute final stage residual-on-residual regression with cluster-robust standard errors
region_effects = estimate_cluster_robust_final_stage(
    Y=Y,
    T=SSPs,
    g_hat=g_hat,
    m_hat=m_hat,
    X=X,
    groups=groups,
)

module_features.write_to_disc(
    region_effects.assign(modules=module_features.modules_str)
)
