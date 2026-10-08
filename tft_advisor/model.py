"""Train and evaluate the placement model.

Two gradient-boosted models share one feature space:
  * a regressor for expected placement (1 = best, 8 = worst)
  * a classifier for P(top 4), the "did I gain LP" outcome

Training uses *masking augmentation*: besides each fully observed end-of-game board, we add
partial views (fewer augments, fewer items, comp hidden). That teaches the model to give sensible
predictions at stage 2-1 when you only hold one augment and haven't committed to a comp.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from .features import Vocab


@dataclass
class Bundle:
    vocab: Vocab
    reg: HistGradientBoostingRegressor
    clf: HistGradientBoostingClassifier
    comp_profiles: dict[str, list[str]]   # comp -> items most common among its top-4 finishes
    metrics: dict

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Bundle":
        return joblib.load(path)


def _masked_views(df: pd.DataFrame, vocab: Vocab, rng: np.random.Generator, copies: int):
    """Yield (state, placement) tuples: the full board plus ``copies`` random partial views."""
    states, ys = [], []
    for aug, items, comp, place in zip(df["augments"], df["items"], df["comp"], df["placement"]):
        states.append((aug, items, comp)); ys.append(place)
        for _ in range(copies):
            k = int(rng.integers(0, len(aug) + 1))
            aug_sub = list(rng.permutation(aug)[:k])
            frac = rng.uniform(0.2, 1.0)
            m = max(0, int(round(len(items) * frac)))
            items_sub = list(rng.permutation(items)[:m]) if m else []
            comp_sub = comp if rng.random() < 0.5 else None
            states.append((aug_sub, items_sub, comp_sub)); ys.append(place)
    return states, np.asarray(ys, dtype=np.float32)


def _comp_profiles(df: pd.DataFrame, top_n: int = 5) -> dict[str, list[str]]:
    winners = df[df["placement"] <= 4]
    out: dict[str, list[str]] = {}
    for comp, grp in winners.groupby("comp"):
        counts: dict[str, int] = {}
        for items in grp["items"]:
            for it in items:
                counts[it] = counts.get(it, 0) + 1
        out[comp] = [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]]
    return out


def split_by_game(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0):
    """Split on game_id so no lobby leaks between train and test."""
    rng = np.random.default_rng(seed)
    games = df["game_id"].unique()
    test_games = set(rng.choice(games, size=int(len(games) * test_frac), replace=False))
    mask = df["game_id"].isin(test_games)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def evaluate(reg, clf, vocab: Vocab, test_df: pd.DataFrame, train_mean: float, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    out: dict = {}
    full_states = list(zip(test_df["augments"], test_df["items"], test_df["comp"]))
    # Partial view: one augment, no comp, half the items (an early-game snapshot).
    early_states = [
        (a[:1], it[: len(it) // 2], None)
        for a, it in zip(test_df["augments"], test_df["items"])
    ]
    y = test_df["placement"].to_numpy()
    for name, states in (("full_board", full_states), ("early_game", early_states)):
        X = vocab.encode_many(states)
        pred = reg.predict(X)
        proba = clf.predict_proba(X)[:, 1]
        out[name] = {
            "mae": float(np.mean(np.abs(pred - y))),
            "baseline_mae": float(np.mean(np.abs(train_mean - y))),
            "spearman": float(spearmanr(pred, y).statistic),
            "top4_auc": float(roc_auc_score(y <= 4, proba)),
        }
    return out


def train(df: pd.DataFrame, copies: int = 3, seed: int = 0, max_iter: int = 300) -> Bundle:
    train_df, test_df = split_by_game(df, seed=seed)
    vocab = Vocab.fit(train_df)
    rng = np.random.default_rng(seed)
    states, y = _masked_views(train_df, vocab, rng, copies)
    X = vocab.encode_many(states)

    reg = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.06, max_depth=7,
                                        l2_regularization=1.0, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.06, max_depth=7,
                                         l2_regularization=1.0, random_state=seed)
    reg.fit(X, y)
    clf.fit(X, y <= 4)

    metrics = evaluate(reg, clf, vocab, test_df, float(y.mean()))
    metrics["n_train_rows"] = int(len(train_df)); metrics["n_test_rows"] = int(len(test_df))
    return Bundle(vocab, reg, clf, _comp_profiles(train_df), metrics)
