from typing import Union

import tqdm
import numpy as np
import pandas as pd
import numpy.typing as npt

from econml import dml

from ssp.data import load_share, split_Y_T_W_groups, country_to_region
from ssp.models import fit_polynomial_dml
from ssp.utils import ModuleFeaturesIterator
from ssp.resampling import IndividualClusterBootstrap


def group_marginal_effect_curve(
    model: dml.DML,
    ssp_grid: npt.ArrayLike,  # (m,)
    groups: npt.NDArray,  # (n,) group per row (e.g., region)
) -> pd.DataFrame:
    """
    Compute marginal effect curve for each group in `groups` across the SSP values in `ssp_grid`.
    """
    ssp_grid = np.asarray(ssp_grid, dtype=float).reshape(-1)
    unique_groups = pd.unique(groups)
    out = []

    for g in unique_groups:
        Xg = pd.Series(unique_groups, index=unique_groups).eq(g).to_frame().T
        for t in ssp_grid:
            effect = model.marginal_effect(T=t, X=Xg).reshape(-1)[0]
            out.append({"group": g, "ssp": t, "effect": effect})
    return pd.DataFrame(out)


# Setup data -----------------------------------------------------------------------------------------------------------
data = load_share()
data["country"] = (
    data["country"].map(country_to_region).fillna("Other")
)  # Convert country to regions
module_features = ModuleFeaturesIterator(
    data=data, out_dir="region_non_linear_effects"
).all_modules()
subset = module_features.subset.copy()
region = subset.pop("country")
X = pd.get_dummies(region, drop_first=False)
Y, T, W, groups = split_Y_T_W_groups(subset)

# Define and fit non-linear DML model --------------------------------------------------------------------------------
cluster_boot = IndividualClusterBootstrap(individual_ids=groups, n_draws=100, seed=13)
ssp_grid = np.linspace(T.min(), T.max(), 100)

boot_runs = []
for draw in tqdm.tqdm(cluster_boot, desc="Bootstrapping non-linear regional curves"):
    idx = draw.row_indices

    model, featurizer, theta = fit_polynomial_dml(
        Y=Y.iloc[idx],
        T=T.iloc[idx],
        W=W.iloc[idx],
        X=X.iloc[idx],
        groups=np.asarray(groups)[idx],
        degree=5,
    )

    curve = group_marginal_effect_curve(
        model=model,
        ssp_grid=ssp_grid,
        groups=region.unique(),
    )
    boot_runs.append(curve)

boot_runs = pd.concat(boot_runs)

# Get marginal effects and empirical CIs of bootstrapped estimates --------------------------------------------------------------------------------
alpha = 0.05
marginal_effects = (
    boot_runs.groupby(["group", "ssp"])["effect"]
    .agg(
        effect="mean",
        lower_ci=lambda x: x.quantile(alpha / 2),
        upper_ci=lambda x: x.quantile(1 - alpha / 2),
    )
    .reset_index()
)


module_features.write_to_disc(marginal_effects)
