import pandas as pd
from typing import Tuple, Union


# Feature management ---------------------------------------------------------------------------------------------------
def load_share() -> pd.DataFrame:
    path = "data/processed/share.parquet"
    data = pd.read_parquet(path).sort_values(["mergeid"]).set_index(["mergeid", "wave"])

    # Compute mortality indicator
    survival_horizon = data.ex009age - data.age
    data["target"] = compute_mortality_indicator(
        data.deceased_age, data.max_observed_age, data.age, survival_horizon
    )
    data.dropna(subset=["target"], inplace=True)

    # Remove unwanted features
    data = remove_features(data)

    # Convert to categorical
    for cat_feature in data.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist():
        data[cat_feature] = data[cat_feature].astype("category")

    return data


def remove_features(data: pd.DataFrame) -> pd.DataFrame:
    UNUSED_FEATURES = [
        "ex026_",
    ]

    NOISE_FEATURES = [
        "dn002_",
        "dn003_",
    ]

    POST_TREATMENT_FEATURES = [
        "max_observed_age",
        "deceased_age",
        "language",
        "hhid",
        "coupleid",
        "mergeidp",
        # "ex009age",
    ]

    drop_cols = NOISE_FEATURES + UNUSED_FEATURES + POST_TREATMENT_FEATURES
    return data.drop(columns=data.columns.intersection(drop_cols), inplace=False)


def split_Y_T_W_groups(
    data: pd.DataFrame, D_col: str = "ex009_", dtype=int
) -> Tuple[pd.Series, pd.Series, pd.DataFrame, pd.Index]:
    """
    This function prepares the data for causal analysis by creating subsets of the data.

    Parameters:
    data (pd.DataFrame): The original dataset.
    D_col (str): The name of the treatment column. Default is "ex009_".
    dtype (int): The data type to use when creating dummy variables. Default is int.

    Returns:
    Y (pd.Series): The target variable.
    T (pd.Series): The treatment variable.
    W (pd.DataFrame): The remaining variables after extracting Y, T, and X.
    groups (pd.Index): The index of the data.
    """
    W = data.copy()
    Y = W.pop("target")
    T = W.pop(D_col)
    W = pd.get_dummies(W, dummy_na=True, drop_first=True, dtype=dtype)
    W.drop(columns=W.columns[W.nunique(dropna=False) <= 1], inplace=True)
    groups = W.index.get_level_values(0)

    return Y, T, W, groups


# Feature engineering ---------------------------------------------------------------------------------------------------
def compute_mortality_indicator(
    deceased_age: pd.Series,
    max_observed_age: pd.Series,
    current_age: pd.Series,
    survival_horizon: Union[int, pd.Series] = 2,
) -> pd.Series:
    survival_age = current_age + survival_horizon
    # We know when a person dies and it is within the survival horizon -> died
    died = deceased_age < survival_age

    # We don't know when a person dies but we know that they have survived the survival horizon -> survived
    survived = max_observed_age >= survival_age

    # We don't know when a person dies and the person was lastly observed before the survival horizon -> NA
    death_vec = pd.Series(index=deceased_age.index)
    death_vec[survived] = 0
    death_vec[died] = 1

    return death_vec


def compute_ssp_delta(data: pd.DataFrame, treatment="ex009_"):
    return data.sort_values(["mergeid", "age"]).groupby(["mergeid"])[treatment].diff()


country_to_region = {
    **{
        c: "Northern Europe"
        for c in [
            "Denmark",
            "Sweden",
            "Finland",
            "Estonia",
            "Latvia",
            "Lithuania",
        ]
    },
    **{
        c: "Western/Central Europe"
        for c in [
            "Austria",
            "Germany",
            "Switzerland",
            "Belgium",
            "Netherlands",
            "France",
            "Luxembourg",
            "Ireland",
        ]
    },
    **{
        c: "Southern Europe"
        for c in ["Spain", "Italy", "Portugal", "Greece", "Malta", "Cyprus", "Israel"]
    },
    **{
        c: "Eastern Europe"
        for c in [
            "Poland",
            "Czech Republic",
            "Slovakia",
            "Hungary",
            "Romania",
            "Bulgaria",
            "Slovenia",
            "Croatia",
        ]
    },
}
