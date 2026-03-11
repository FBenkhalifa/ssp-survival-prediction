import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm

from ssp.data import compute_mortality_indicator, load_share
from ssp.utils import write_to_disc


# Helpers -----------------------------------------------------------------------------------------------------
MISSING_CODES = {
    "Don't know",
    "Refusal",
    "Implausible value/suspected wrong",
    "Implausible/suspected wrong",
    "Not codable",
    "Not answered",
    "Not yet coded",
    "Not applicable",
}

# Special string values that should become numeric values
SPECIAL_CODES = {
    "Never went to school": 0,
    "Still in school": np.nan,
    "Not depressed": 0,
    "Very depressed": 12,
    "Completely satisfied": 10,
    "Completely dissatisfied": 0,
    "10 or more": 10,
    "98 or more": 98,
}

GLOBAL_VARS = ["country", "language", "hhid", "mergeidp", "coupleid"]
KEYS = ["mergeid", "wave"]


def share_files():
    """List all SHARE .sav files in data/raw."""
    files = []
    for root, _, names in os.walk("data/raw"):
        for name in names:
            if name.endswith(".sav"):
                files.append(os.path.join(root, name))
    return files


def normalize_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize missing and special coded values.

    - categorical columns are converted to object first, so replacements are safe
    - textual missing codes are converted to np.nan
    - textual special codes are converted to numeric values
    - string versions of missing values are also turned into np.nan
    """
    df = df.copy()

    for col in df.select_dtypes(include="category").columns:
        df[col] = df[col].astype(object)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        s = df[col]
        s = s.mask(s.isin(MISSING_CODES), np.nan)
        s = s.map(lambda x: SPECIAL_CODES.get(x, x))
        s = s.mask(s.isin(["nan", "NaN", "NAN"]), np.nan)
        df[col] = s

    return df


def read_module(paths, label):
    """
    Read one SHARE module across all waves.

    For each file:
    - read the SPSS file
    - drop flag columns ending in _f
    - recover the wave number from the filename
    - harmonize hhid / mergeidp / coupleid names across waves
    - remove the SHARE LIFE prefix sl_
    - drop duplicate rows
    - drop columns that are entirely missing in that file
    - normalize missing and special values

    Returns:
    - concatenated module data
    - columns that are common across all waves
    """
    parts = []

    for path in tqdm.tqdm(paths, desc=f"Loading SHARE {label} module"):
        df = pd.read_spss(path)
        df = df.loc[:, ~df.columns.str.endswith("_f")].copy()

        wave = int(re.search(r"sharew(\d)", path).group(1))

        # Some identifiers are wave-specific in the raw data and need harmonizing
        for name in ["hhid", "mergeidp", "coupleid"]:
            old = f"{name}{wave}"
            if old in df.columns:
                df[name] = df.pop(old)

        df["wave"] = wave
        df.columns = [c.replace("sl_", "") for c in df.columns]
        df = df.drop_duplicates()
        df = df.dropna(axis=1, how="all")
        df = normalize_values(df)

        parts.append(df)

    common = set(parts[0].columns)
    for df in parts[1:]:
        common &= set(df.columns)

    out = pd.concat(parts, ignore_index=True, sort=False)
    out = out.sort_values("wave").reset_index(drop=True)

    return out, sorted(common)


def load_coverscreen():
    """
    Load coverscreen data and derive age-related variables.

    This creates one row per respondent-wave with:
    - age at interview
    - maximum observed age across all available age information
    - country, gender, deceased_age
    """
    df = pd.read_spss("data/raw/sharewX_rel8-0-0_gv_allwaves_cv_r.sav").set_index("mergeid")
    df = normalize_values(df)

    # Reshape interview age variables from wide to long
    ages = df.filter(regex=r"age_int_w[1-8]$").copy()
    ages.columns = [int(c[-1]) for c in ages.columns]
    ages = ages.stack().reset_index()
    ages.columns = ["mergeid", "wave", "age"]

    # Keep only valid numeric ages
    ages = ages[ages["age"].astype(str).str[:2].str.isnumeric()].copy()
    ages["age"] = ages["age"].astype(int)

    # Use all observed age information to derive max observed age
    observed = df.filter(regex=r"age(?:\d{4}|_int_w\d)|deceased_age").copy()
    observed = observed.apply(pd.to_numeric, errors="coerce")
    max_age = observed.max(axis=1).rename("max_observed_age").reset_index()

    # Static respondent information
    static = df[["country", "gender", "deceased_age"]].reset_index()

    return ages.merge(max_age, on="mergeid", how="left").merge(
        static,
        on="mergeid",
        how="left",
        validate="m:1",
    )


def load_physical():
    """
    Load and harmonize the physical health module.

    Main adjustments:
    - map wave-specific physical conditions into ph006dot
    - map wave-specific cancer organs into ph008dot
    - if no cancer is reported, set cancer specification to 'No Cancer'
    - forward-fill diagnosis and cancer history within person
    - forward-fill body height
    """
    files = [f for f in share_files() if "_ph" in f]
    df, common = read_module(files, "Physical Health")

    # Harmonize physical conditions
    condition_cols = df.filter(like="ph006").columns
    df["ph006dot"] = df["ph006dot"].astype(object)
    for col in condition_cols:
        if col not in common:
            df.loc[df[col] == "Selected", "ph006dot"] = "Selected"

    # Harmonize organ cancer specification
    cancer_cols = df.filter(like="ph008").columns
    df["ph008dot"] = df["ph008dot"].astype(object)
    for col in cancer_cols:
        if col not in common:
            df.loc[df[col] == "Selected", "ph008dot"] = "Selected"

    # Make missing cancer specification explicit
    df.loc[df["ph006d10"] != "Selected", cancer_cols] = "No Cancer"

    # Fill within-person history
    diagnosed_cols = df.filter(regex=r"ph009_").columns
    df[diagnosed_cols] = df.groupby("mergeid")[diagnosed_cols].ffill()
    df[cancer_cols] = df.groupby("mergeid")[cancer_cols].ffill()
    df["ph013_"] = df.groupby("mergeid")["ph013_"].ffill()

    # If you do not have a hearing aid, you cannot use it
    df.loc[df["ph745_"] == "No", "ph045_"] = "No"

    # Diagnosis age variables are not kept
    df = df.drop(columns=diagnosed_cols)
    return df[[c for c in df.columns if c in common]]


def load_behaviour():
    """
    Load and harmonize the behavioural module.

    Main adjustments:
    - forward-fill whether the respondent ever smoked
    - if never smoked, then currently smoking must be 'No'
    - if never smoked, years smoked must be 0
    - forward-fill years smoked within person
    """
    files = [f for f in share_files() if "_br" in f]
    df, common = read_module(files, "Behavioural")

    df["br001_"] = df.groupby("mergeid")["br001_"].ffill()
    df.loc[df["br001_"] == "No", "br002_"] = "No"
    df.loc[df["br001_"] == "No", "br003_"] = 0
    df["br003_"] = df.groupby("mergeid")["br003_"].ffill()

    return df[common]


def load_mental():
    """
    Load the mental health module and drop variables with too much missingness.
    """
    files = [f for f in share_files() if "_mh" in f]
    df, common = read_module(files, "Mental Health")
    keep = df[common].columns[df[common].isna().mean() < 0.2]
    return df[keep]


def load_grip():
    """
    Load the grip strength module.

    Main adjustment:
    - forward-fill dominant hand within person
    """
    files = [f for f in share_files() if "_gs" in f]
    df, common = read_module(files, "Grip Strength")
    df["gs004_"] = df.groupby("mergeid")["gs004_"].ffill()
    return df[common]


def load_expectations():
    """
    Load the expectations module.

    Main adjustments:
    - forward-fill variables assumed to be constant
    - keep only the variables used later
    """
    files = [f for f in share_files() if "_ex.sav" in f]
    df, _ = read_module(files, "Expectations")

    for col in ["ex110_", "ex026_"]:
        df[col] = df.groupby("mergeid")[col].ffill()

    keep = ["ex110_", "ex026_", "ex009_", "ex009age"] + GLOBAL_VARS + KEYS
    return df[keep]


def load_cognitive():
    """
    Load the cognitive module.

    Main adjustments:
    - combine equivalent word-remembering variables into cf104tot
    - drop the original alternatives afterwards
    - drop variables with too much missingness
    - drop cf018* variables
    """
    files = [f for f in share_files() if "_cf.sav" in f]
    df, common = read_module(files, "Cognitive")

    fill_cols = [
        "cf105tot",
        "cf106tot",
        "cf107tot",
        "cf008tot",
        "cf113tot",
        "cf114tot",
        "cf115tot",
        "cf116tot",
    ]

    # These variables are different versions of essentially the same task
    for col in fill_cols:
        df["cf104tot"] = df["cf104tot"].fillna(df[col])

    df = df.drop(columns=fill_cols)
    keep = list(dict.fromkeys(list(common) + ["cf104tot"]))
    keep = df[keep].columns[df[keep].isna().mean() < 0.2]
    keep = [c for c in keep if not c.startswith("cf018")]

    return df[keep]


def load_demographics():
    """
    Load and harmonize the demographics module.

    Main adjustments:
    - drop explicitly excluded variables
    - forward-fill variables assumed to be constant
    - treat missing parent health as parent being dead
    - impute parent age at death using the maximum of reported expectation and a floor
    - drop variables with too much missingness
    """
    files = [f for f in share_files() if "_dn.sav" in f]
    df, common = read_module(files, "Demographics")

    exclude = {
        "dn042_",
        "dn005c",
        "dn502_",
        "dn009_",
        "dn019_",
        "dn006_",
        "dn026_1",
        "dn026_2",
    }

    edu_cols = df.filter(like="dn012d").columns.tolist()
    constant_cols = [
        "dn027_1",
        "dn027_2",
        "dn041_",
        "dn004_",
        "dn503_",
        "dn007_",
        "dn010_",
        "dn036_",
        "dn037_",
        "dn034_",
    ] + edu_cols

    for col in constant_cols:
        df[col] = df.groupby("mergeid")[col].ffill()

    # Missing parent health means parent is dead
    for col in ["dn033_1", "dn033_2"]:
        df[col] = df[col].astype(object)
        df.loc[df[col].isna(), col] = "Dead"

    # Set age of death to max of either reported expectation or a fixed lower bound
    df["dn027_1"] = df["dn027_1"].fillna(df["dn028_1"].map(lambda x: max(x, 77.5)))
    df["dn027_2"] = df["dn027_2"].fillna(df["dn028_2"].map(lambda x: max(x, 83.2)))

    keep = [c for c in common if c not in exclude]
    keep = df[keep].columns[df[keep].isna().mean() < 0.2]

    return df[keep]


def merge_all(frames):
    """
    Merge all module-level datasets on mergeid and wave.

    Global variables are dropped from later modules before merging,
    because they are already available elsewhere.
    """
    out = frames[0]
    for df in frames[1:]:
        out = out.merge(
            df.drop(columns=GLOBAL_VARS, errors="ignore"),
            on=KEYS,
            how="outer",
            validate="1:1",
        )
    return out


# Load modules ------------------------------------------------------------------------------------
physical = load_physical()
behaviour = load_behaviour()
mental = load_mental()
grip = load_grip()
expectations = load_expectations()
cognitive = load_cognitive()
demographics = load_demographics()
coverscreen = load_coverscreen()

# Merge modules ---------------------------------------------------------------------------------
share = merge_all([
    physical,
    behaviour,
    mental,
    grip,
    expectations,
    cognitive,
    demographics,
])

# Merge in coverscreen variables
share = share.drop(columns=["country"], errors="ignore").merge(
    coverscreen,
    on=KEYS,
    how="left",
    validate="1:1",
)

# Forward-fill basic respondent characteristics within person
for col in ["language", "country", "gender"]:
    share[col] = share.groupby("mergeid")[col].ffill()


# Feature engineering ------------------------------------------------------------------
share["deceased_age"] = share["deceased_age"].astype(float)
share["target"] = compute_mortality_indicator(
    deceased_age=share["deceased_age"],
    max_observed_age=share["max_observed_age"],
    current_age=share["age"],
)  # Compute mortality indicator based on observed age and deceased age
share = share[(share["ex009age"] - share["age"]) > 0].copy()
share = share[~(share["max_observed_age"] > share["deceased_age"])].copy()
share["dist"] = share["ex009age"] - share["age"]
share["ex009_"] = share["ex009_"] / 100
share = share.dropna(subset=["target", "ex009_"]).copy()
share = share.loc[:, ~share.columns.duplicated()].copy()

# Save data --------------------------------------------------------------------------------
out_path = Path("data/processed/share.parquet")
out_path.parent.mkdir(parents=True, exist_ok=True)
share.to_parquet(out_path, engine="fastparquet", index=False)
# Male sure the data can be loaded also from R (load_share is inly defined in python scripts, not in R scripts)
write_to_disc(load_share(), "", "share")