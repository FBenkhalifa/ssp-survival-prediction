from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterator

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.utils import check_random_state


def cv_results_to_df(cv_results, **kwargs):
    """
    Convert sklearn cross_validate output to a tidy DataFrame.

    Parameters
    ----------
    cv_results : dict
        Output of sklearn.model_selection.cross_validate.
    tags : dict, optional
        Constant columns to add (e.g. modules='All', with_treatment=True).

    Returns
    -------
    pd.DataFrame
        One row per CV run with metric columns.
    """
    tags = kwargs or {}

    df = pd.DataFrame(
        {
            k.replace("test_", ""): v
            for k, v in cv_results.items()
            if k.startswith("test_")
        }
    )

    df["run"] = range(len(df))

    for k, v in tags.items():
        df[k] = v

    return df


class RepeatedGroupKFold:
    def __init__(self, n_splits=3, n_repeats=1, random_state=None):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def split(self, X, y, groups=None, return_repeat_id: bool = False):
        """
        If return_repeat_id=False (default): yields (train_idx, test_idx) -> sklearn-compatible
        If return_repeat_id=True: yields (train_idx, test_idx, repeat_id, fold_id) -> for custom scripts
        """
        if groups is None:
            raise ValueError("groups must be provided")

        rng = check_random_state(self.random_state)

        for repeat_id in range(self.n_repeats):
            group_k_fold = GroupKFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=rng.randint(np.iinfo(np.int32).max),
            )
            for fold_id, (train_idx, test_idx) in enumerate(
                group_k_fold.split(X, y, groups)
            ):
                if return_repeat_id:
                    yield train_idx, test_idx, repeat_id, fold_id
                else:
                    yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats


GroupedCv5x2 = RepeatedGroupKFold(
    n_repeats=5,
    n_splits=2,
    random_state=13,
)


@dataclass(frozen=True)
class ClusterBootstrapDraw:
    """
    One bootstrap resample.

    Attributes
    ----------
    iteration:
        Bootstrap draw index (0..n_draws-1).
    row_indices:
        Row indices (into the original arrays/dataframes) forming the bootstrap sample.
        These indices are constructed by sampling clusters (individuals) with replacement
        and then taking all rows belonging to each sampled cluster.
    sampled_individual_ids:
        The sampled cluster IDs for this draw (in this application: individual IDs).
        Length equals the number of unique individuals in the original sample.
    """

    iteration: int
    row_indices: np.ndarray
    sampled_individual_ids: np.ndarray


class IndividualClusterBootstrap:
    """
    Cluster bootstrap iterator where clusters correspond to individuals.

    In this SHARE-style setup, the "cluster" is the individual (e.g., mergeid).
    Individuals can contribute multiple rows (e.g., repeated interviews / waves),
    and we must preserve within-individual dependence.

    What this iterator does on each draw:
      1) Sample individuals WITH replacement (same count as unique individuals).
      2) For each sampled individual, include ALL rows belonging to that individual.
      3) Concatenate those row indices and yield them.

    This is a standard *cluster bootstrap* (resampling units = individuals).
    """

    def __init__(self, individual_ids, n_draws: int = 200, seed: int = 13):
        self.individual_ids = np.asarray(individual_ids)
        self.n_draws = int(n_draws)
        self.rng = np.random.default_rng(seed)

        # Unique individuals and mapping: individual_id -> row indices
        self.unique_individuals = np.unique(self.individual_ids)
        self.rows_by_individual: Dict[object, np.ndarray] = {
            ind: np.flatnonzero(self.individual_ids == ind)
            for ind in self.unique_individuals
        }

    def __len__(self) -> int:
        return self.n_draws

    def __iter__(self) -> Iterator[ClusterBootstrapDraw]:
        n_individuals = len(self.unique_individuals)

        for b in range(self.n_draws):
            sampled_inds = self.rng.choice(
                self.unique_individuals, size=n_individuals, replace=True
            )
            sampled_rows = np.concatenate(
                [self.rows_by_individual[ind] for ind in sampled_inds]
            )

            yield ClusterBootstrapDraw(
                iteration=b,
                row_indices=sampled_rows,
                sampled_individual_ids=sampled_inds,
            )
