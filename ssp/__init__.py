__version__ = "0.1.0"
import warnings

warnings.filterwarnings(
    "ignore",
    message=r"X does not have valid feature names, but LGBM.* was fitted with feature names",
    category=UserWarning,
)

warnings.filterwarnings(
    "ignore",
    message=r"Input contains NaN\. Causal identification strategy can be erroneous",
    category=UserWarning,
)  # This is not relevant, as we handle missingness and also exlicitely allow for it
