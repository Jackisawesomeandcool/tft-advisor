"""Feature encoding: board state -> fixed-length vector.

Layout: [augment multi-hot | item counts | comp one-hot | n_augments | n_items].
An all-zero comp block means "comp not decided yet", which is what makes early-game advice work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Vocab:
    augments: list[str]
    items: list[str]
    comps: list[str]
    _aug_idx: dict[str, int] = field(init=False, repr=False)
    _item_idx: dict[str, int] = field(init=False, repr=False)
    _comp_idx: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._aug_idx = {a: i for i, a in enumerate(self.augments)}
        self._item_idx = {a: i for i, a in enumerate(self.items)}
        self._comp_idx = {a: i for i, a in enumerate(self.comps)}

    @classmethod
    def fit(cls, df: pd.DataFrame, min_count: int = 1) -> "Vocab":
        def vocab(series: pd.Series) -> list[str]:
            counts: dict[str, int] = {}
            for entry in series:
                for x in (entry if isinstance(entry, (list, tuple)) else [entry]):
                    counts[x] = counts.get(x, 0) + 1
            return sorted(k for k, v in counts.items() if v >= min_count)

        return cls(vocab(df["augments"]), vocab(df["items"]), vocab(df["comp"]))

    # Feature-name helpers (used for explanations).
    @property
    def n_features(self) -> int:
        return len(self.augments) + len(self.items) + len(self.comps) + 2

    def validate(self, augments=(), items=(), comp: str | None = None) -> None:
        bad_a = [a for a in augments if a not in self._aug_idx]
        bad_i = [i for i in items if i not in self._item_idx]
        bad_c = [comp] if comp is not None and comp not in self._comp_idx else []
        if bad_a or bad_i or bad_c:
            raise ValueError(f"Unknown values: augments={bad_a}, items={bad_i}, comp={bad_c}")

    def encode_one(self, augments, items, comp: str | None = None) -> np.ndarray:
        na, ni, nc = len(self.augments), len(self.items), len(self.comps)
        x = np.zeros(self.n_features, dtype=np.float32)
        n_aug = 0
        for a in augments:
            j = self._aug_idx.get(a)
            if j is not None:
                x[j] = 1.0
                n_aug += 1
        n_items = 0
        for it in items:
            j = self._item_idx.get(it)
            if j is not None:
                x[na + j] += 1.0
                n_items += 1
        if comp is not None and comp in self._comp_idx:
            x[na + ni + self._comp_idx[comp]] = 1.0
        x[na + ni + nc] = n_aug
        x[na + ni + nc + 1] = n_items
        return x

    def encode_many(self, states: list[tuple]) -> np.ndarray:
        return np.stack([self.encode_one(*s) for s in states]) if states else np.zeros((0, self.n_features), np.float32)
