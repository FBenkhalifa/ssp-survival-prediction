from typing import Union, Tuple

import pandas as pd
import numpy as np
import numpy.typing as npt

from econml import dml
import statsmodels.api as sm
from lightgbm import LGBMClassifier, LGBMRegressor

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.base import clone, BaseEstimator, ClassifierMixin

from ssp.data import compute_ssp_delta


def fit_polynomial_dml(
    Y: pd.Series,  # shape: (n, 1), binary outcome
    T: pd.Series,  # shape: (n,)
    W: pd.DataFrame,  # shape: (n, d_w)
    groups: Union[pd.Index, npt.NDArray],  # shape: (n,)
    X: pd.DataFrame = None,
    degree: int = 5,
    seed: int = 13,
) -> Tuple[dml.DML, PolynomialFeatures, npt.NDArray[np.float64]]:
    """
    Fit a polynomial DML model with a continuous treatment and binary outcome.

    Args:
        Y: Binary outcome (mortality status).
        T: Continuous treatment (SSP).
        W: Controls.
        groups: Cluster labels.
        X: Optional heterogeneity features.
        degree: Polynomial degree.
        seed: Random seed.

    Returns:
        (model, featurizer, theta):
            model: Fitted DML model.
            featurizer: PolynomialFeatures object.
            theta: Estimated treatment coefficients.
    """
    cv = GroupKFold(n_splits=3, random_state=seed, shuffle=True)
    featurizer = PolynomialFeatures(degree=degree, include_bias=False)

    model = dml.DML(
        model_y=LGBMClassifier(objective="binary", max_bin=63, n_jobs=-1, verbose=-1),
        model_t=MultiOutputRegressor(LGBMRegressor(n_jobs=-1, max_bin=63, verbose=-1)),
        model_final=LinearRegression(n_jobs=-1, fit_intercept=False),
        treatment_featurizer=featurizer,
        allow_missing=True,
        fit_cate_intercept=True,
        discrete_outcome=True,
        discrete_treatment=False,
        cv=cv,
    )

    model.fit(
        Y=Y.astype("category"),
        T=T.to_numpy().reshape(-1, 1),
        W=W,
        X=X,
        groups=groups,
    )

    theta: npt.NDArray[np.float64] = np.asarray(model.intercept_).reshape(-1)
    return model, featurizer, theta


def generate_crossfitted_nuisance_predictions(
    model_y,
    model_t,
    W: pd.DataFrame,
    Y: pd.Series,
    T: pd.Series,
    groups: Union[pd.Index, npt.NDArray],
    cv: GroupKFold,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cross-fit nuisance models to obtain:
      - g(W): Predictions for E(Y | W) = P(Mortality=1 | W) on held-out folds
      - m(W) : Predictions for E[T | W] = E[SSP | W] on held-out folds
      - SSPs  : Domain of SSP values

    Returns:
        g(W), m(w), SSPs
    """
    n = len(Y)
    g_hat = np.zeros(n, dtype=float)
    m_hat = np.zeros(n, dtype=float)
    SSPs = np.asarray(T).reshape(-1)

    for tr, te in cv.split(W, Y, groups):
        my = clone(model_y)
        mt = clone(model_t)

        my.fit(W.iloc[tr], Y.iloc[tr].astype("category"))
        mt.fit(W.iloc[tr], T.iloc[tr])

        g_hat[te] = my.predict_proba(W.iloc[te])[:, 1]
        m_hat[te] = mt.predict(W.iloc[te])

    return g_hat, m_hat, SSPs


def estimate_cluster_robust_final_stage(
    Y: pd.Series,
    T: pd.Series,
    g_hat: pd.Series,
    m_hat: pd.Series,
    groups: Union[pd.Index, npt.NDArray],
    X: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Fit residual-on-residual final stage with cluster-robust SEs.
    Args:
        Y: Binary outcome (mortality status).
        T: Continuous treatment (SSP).
        g_hat: Predictions for E(Y | W) = P(Mortality=1 | W) on held-out folds
        m_hat : Predictions for E[T | W] = E[SSP | W] on held-out folds
        groups: Cluster labels.
        X: Optional heterogeneity features.

    Returns:
        Dataframe with estimation results.
    """

    # residualization
    y_res = np.asarray(Y) - np.asarray(g_hat)
    t_res = np.asarray(T) - np.asarray(m_hat)

    # design matrix
    if X is None:
        Z = t_res.reshape(-1, 1)
        colnames = ["effect"]
    else:
        Z = t_res.reshape(-1, 1) * X.to_numpy()
        colnames = list(X.columns)

    # cluster-robust regression
    res = sm.OLS(y_res, Z).fit(
        cov_type="cluster",
        cov_kwds={"groups": np.asarray(groups)},
    )

    out = pd.DataFrame(
        {
            "term": colnames,
            "effect": res.params,
            "se": res.bse,
            "ci_lower": res.conf_int()[:, 0],
            "ci_upper": res.conf_int()[:, 1],
            "p_value": res.pvalues,
        }
    )

    return out


# Define classifiers for addecd value analysis -------------------------------------------------
SSP_COL = "ex009_"


class _BaseLGBM(ClassifierMixin, BaseEstimator):
    def __init__(self, **lgbm_kwargs):
        self.lgbm_kwargs = {
            **dict(verbose=0, objective="binary", max_bin=63, n_jobs=-1),
            **lgbm_kwargs,
        }

    def _transform_X(self, X: pd.DataFrame) -> pd.DataFrame:
        return X

    def fit(self, X: pd.DataFrame, y):
        X2 = self._transform_X(X)
        self.model_ = LGBMClassifier(**self.lgbm_kwargs).fit(X2, y)

        # sklearn expected attrs
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X2.shape[1]
        if isinstance(X2, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X2.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(self._transform_X(X))

    def predict_proba(self, X: pd.DataFrame):
        return self.model_.predict_proba(self._transform_X(X))


class LGBMClassifierWithSSP(_BaseLGBM):
    """Uses SSP column(s) and adds SSP delta feature `ex009_delta`."""

    def _transform_X(self, X: pd.DataFrame) -> pd.DataFrame:
        X2 = X.copy()
        X2[f"{SSP_COL}delta".replace("__", "_")] = compute_ssp_delta(
            X2, treatment=SSP_COL
        )
        # above resolves to "ex009_delta" for SSP_COL="ex009_"
        return X2


class LGBMClassifierWithoutSSP(_BaseLGBM):
    """Drops SSP column `ex009_` (baseline without SSP information)."""

    def _transform_X(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[SSP_COL], errors="ignore")
