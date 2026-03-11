import tqdm
import numpy as np
import pandas as pd

from ssp.data import load_share, split_Y_T_W_groups
from ssp.models import fit_polynomial_dml
from ssp.utils import ModuleFeaturesIterator
from ssp.resampling import IndividualClusterBootstrap


# Setup data -----------------------------------------------------------------------------------------------------------
data = load_share().query("ex009_ != 0.0 and ex009_ != 0.5 and ex009_ != 1.0")
module_features = ModuleFeaturesIterator(
    data=data, out_dir="focal_points"
).all_modules()
Y, T, W, groups = split_Y_T_W_groups(module_features.subset)

# Define and fit non-linear DML model --------------------------------------------------------------------------------
cluster_boot = IndividualClusterBootstrap(individual_ids=groups, n_draws=100, seed=13)
ssp_grid = np.linspace(T.min(), T.max(), 100)

boot_runs = []
for draw in tqdm.tqdm(
    cluster_boot, desc="Bootstrapping non-linear effect curve without focal points"
):
    # Fit polynomial DML on bootstrap sample
    idx = draw.row_indices
    model, feat, theta = fit_polynomial_dml(
        Y=Y.iloc[idx],
        T=T.iloc[idx],
        W=W.iloc[idx],
        groups=np.asarray(groups)[idx],
        degree=5,
        seed=13,
    )

    # Compute marginal effect curve for this bootstrap draw
    curve = model.marginal_effect(T=ssp_grid.reshape(-1, 1)).reshape(-1)
    boot_run = pd.DataFrame(
        {
            "draw": draw.iteration,
            "ssp": ssp_grid,
            "effect": curve,
        }
    )
    boot_runs.append(boot_run)

non_linear_effects = pd.concat(boot_runs)
# Get marginal effects and empirical CIs of bootstrapped estimates --------------------------------------------------------------------------------
alpha = 0.05
marginal_effects = (
    non_linear_effects.groupby(["ssp"])["effect"]
    .agg(
        effect="mean",
        lower_ci=lambda x: x.quantile(alpha / 2),
        upper_ci=lambda x: x.quantile(1 - alpha / 2),
    )
    .reset_index()
)


module_features.write_to_disc(marginal_effects)
