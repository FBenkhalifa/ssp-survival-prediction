import os
from dataclasses import dataclass
from itertools import combinations
from typing import List, Literal, Iterator, Optional, Dict

import pandas as pd


# Save to disc ------------------------------------------------------------------------------------------------
OutDir = Literal[
    "default",
    "linear_effects",
    "non_linear_effects",
    "added_value",
    "information_substitution",
    "ssp_predictions",
    "osp_predictions",
    "focal_points",
    "region_effects",
    "region_non_linear_effects",
]


def write_to_disc(df: pd.DataFrame, out_dir: str, module_str: str = None) -> None:
    """
    Writes the results of the analysis to a parquet file.
    """
    out_file = f"{module_str}" + ".parquet"
    path = os.path.join("artifacts", out_dir, out_file)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    df.to_parquet(path, index=False)


@dataclass
class ModuleFeatures:
    subset: pd.DataFrame
    modules: List[str]
    out_dir: OutDir

    def write_to_disc(self, df: pd.DataFrame) -> None:
        write_to_disc(df=df, out_dir=self.out_dir, module_str=self.modules_str)

    @property
    def modules_str(self):
        return ", ".join(self.modules)


class ModuleFeaturesIterator:
    def __init__(
        self,
        data: pd.DataFrame,
        out_dir: OutDir,
        module_combination_depth: Optional[int] = None,
        include_all_modules: bool = True,
    ):
        self.data = data
        self.modules = ["^dn", "^ph", "^br", "^mh", "^gs", "^cf"]
        self.baseline_features = [
            "^country",
            "^age",
            "gender",
            "target",
            "ex009_",
            "ex009age",
        ]

        self.module_combination_depth = module_combination_depth or len(self.modules)
        self.include_all_modules = include_all_modules
        self.module_combinations = self._build_module_combinations()

        self.out_dir = out_dir

    def _build_module_combinations(self) -> List[List[str]]:
        module_combinations = [["^$"]]

        max_len = min(self.module_combination_depth, len(self.modules))
        for length in range(1, max_len + 1):
            for combo in combinations(range(len(self.modules)), length):
                module_combinations.append([self.modules[i] for i in combo])

        full = list(self.modules)
        if self.include_all_modules and full not in module_combinations:
            module_combinations.append(full)

        return module_combinations

    def all_modules(self) -> ModuleFeatures:
        """Return the ModuleFeatures instance using all modules."""
        module = list(self.modules)

        module_subset = self.data.filter(
            regex="|".join(module + self.baseline_features)
        )

        return ModuleFeatures(
            subset=module_subset,
            modules=module,
            out_dir=self.out_dir,
        )

    def __len__(self) -> int:
        return len(self.module_combinations)

    def __iter__(self) -> Iterator[ModuleFeatures]:
        for module in self.module_combinations:
            module_subset = self.data.filter(
                regex="|".join(module + self.baseline_features)
            )
            yield ModuleFeatures(
                subset=module_subset,
                modules=module,
                out_dir=self.out_dir,
            )


def check_lpm_predictions(y_hat: pd.Series) -> Dict[str, float]:
    summary = {
        "y_hat_min": float(y_hat.min()),
        "y_hat_max": float(y_hat.max()),
        "(y<0)%": float((y_hat < 0).mean() * 100),
        "(y>1)%": float((y_hat > 1).mean() * 100),
    }
    return summary
