from typing import Dict

import tqdm
import econml
import numpy as np
import pandas as pd
import numpy.typing as npt

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures

from ssp.models import fit_polynomial_dml
from ssp.data import load_share, split_Y_T_W_groups
from ssp.resampling import IndividualClusterBootstrap
from ssp.utils import ModuleFeaturesIterator, check_lpm_predictions


def check_linear_probability_model(
    fitted_dml: econml.dml.DML,
    featurizer: PolynomialFeatures,
    theta: npt.NDArray[np.float64],
    W: pd.DataFrame,
    Y: pd.Series,
    T: pd.Series,
    groups: npt.NDArray,
    seed: int = 13,
) -> Dict[str, float]:
    """
    Check whether the DML linear probability model produces predictions
    outside [0, 1].

    Returns:
        Summary of LPM predictions.
    """

    n = len(Y)
    cv = GroupKFold(n_splits=3, shuffle=True, random_state=seed)

    m_hat = np.zeros(n)
    g_hat = np.zeros((n, len(theta)))

    # cross-fitted nuisance predictions
    for k, (_, test_idx) in enumerate(cv.split(W, Y, groups)):
        m_model = fitted_dml.models_y[0][k]
        g_model = fitted_dml.models_t[0][k]

        m_hat[test_idx] = m_model.predict_proba(W.iloc[test_idx])[:, 1]
        g_hat[test_idx] = g_model.predict(W.iloc[test_idx])

    # build phi(T)
    phi_T = featurizer.transform(np.asarray(T).reshape(-1, 1))
    theta = np.asarray(theta).reshape(-1)

    # DML linear prediction
    y_hat = m_hat + (phi_T - g_hat).dot(theta)

    return check_lpm_predictions(y_hat)


# Setup data -----------------------------------------------------------------------------------------------------------
data = load_share()
module_features = ModuleFeaturesIterator(
    data=data, out_dir="non_linear_effects"
).all_modules()
Y, T, W, groups = split_Y_T_W_groups(module_features.subset)

# Define and fit non-linear DML model --------------------------------------------------------------------------------
cluster_boot = IndividualClusterBootstrap(individual_ids=groups, n_draws=100, seed=13)
ssp_grid = np.linspace(T.min(), T.max(), 100)

boot_runs = []
lpm_summaries = []
for draw in tqdm.tqdm(cluster_boot, desc="Bootstrapping non-linear effect curve"):
    # Fit polynomial DML on bootstrap sample
    idx = draw.row_indices
    model, polynomial_featurizer, theta = fit_polynomial_dml(
        Y=Y.iloc[idx],
        T=T.iloc[idx],
        W=W.iloc[idx],
        groups=np.asarray(groups)[idx],
        degree=5,
        seed=13,
    )

    # Compute marginal effect curve for this bootstrap draw
    curve = model.marginal_effect(T=ssp_grid.reshape(-1, 1)).reshape(-1)

    # Check linear probability model assumptions on the bootstrap sample.
    # We want to make sure that the predicted probabilities are in [0,1]
    # and not too many are outside of this range.
    lpm_summary = check_linear_probability_model(
        fitted_dml=model,
        featurizer=polynomial_featurizer,
        theta=theta,
        Y=Y.iloc[idx],
        T=T.iloc[idx],
        W=W.iloc[idx],
        groups=np.asarray(groups)[idx],
        seed=13,
    )
    boot_run = pd.DataFrame(
        {
            "draw": draw.iteration,
            "ssp": ssp_grid,
            "effect": curve,
        }
    )
    boot_runs.append(boot_run)
    lpm_summaries.append(pd.DataFrame.from_records([lpm_summary]))


# Get marginal effects and empirical CIs of bootstrapped estimates --------------------------------------------------------------------------------
alpha = 0.05
boot_df = pd.concat(boot_runs, ignore_index=True)
marginal_effects = (
    boot_df.groupby("ssp")["effect"]
    .agg(
        effect="mean",
        lower_ci=lambda x: x.quantile(alpha / 2),
        upper_ci=lambda x: x.quantile(1 - alpha / 2),
    )
    .reset_index()
)

lpm_diagnostics = pd.concat(lpm_summaries).agg(
    {
        "y_hat_min": "mean",
        "y_hat_max": "mean",
        "(y<0)%": "mean",
        "(y>1)%": "mean",
    }
)

# Broadcast these scalars onto every ssp row
marginal_effects = marginal_effects.assign(**lpm_diagnostics.to_dict())
module_features.write_to_disc(marginal_effects)
