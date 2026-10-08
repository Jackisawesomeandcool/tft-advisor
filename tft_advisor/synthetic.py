"""Generate synthetic TFT lobbies (8 players per game) from the hidden world in ``catalog``.

Row schema (shared with the Riot ingestion path):
    game_id: int, placement: int (1-8), comp: str, augments: list[str], items: list[str]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import catalog


def _player(rng: np.random.Generator) -> dict:
    comp_names = list(catalog.COMPS)
    comp = comp_names[rng.integers(len(comp_names))]
    spec = catalog.COMPS[comp]

    augments: list[str] = []
    while len(augments) < 3:
        pool = spec["augments"] if rng.random() < 0.35 else catalog.ALL_AUGMENTS
        pick = pool[rng.integers(len(pool))]
        if pick not in augments:
            augments.append(pick)

    n_items = int(rng.integers(4, 10))
    items: list[str] = []
    for _ in range(n_items):
        pool = spec["items"] if rng.random() < 0.5 else catalog.ALL_ITEMS
        items.append(pool[rng.integers(len(pool))])

    power = spec["strength"]
    power += sum(catalog.AUGMENT_POWER[a] for a in augments)
    power += sum(catalog.SYNERGY_BONUS for a in augments if a in spec["augments"])
    power += sum(catalog.ITEM_FIT_BONUS for i in items if i in spec["items"])
    power += catalog.ITEM_BASE_BONUS * len(items)
    power += rng.normal(0, 1.6)  # luck, positioning, opponents, etc.
    return {"comp": comp, "augments": augments, "items": items, "power": power}


def generate(n_games: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Simulate ``n_games`` lobbies; placement is the rank of each player's noisy power."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for game_id in range(n_games):
        players = [_player(rng) for _ in range(8)]
        order = sorted(range(8), key=lambda i: -players[i]["power"])
        for place, idx in enumerate(order, start=1):
            p = players[idx]
            rows.append(
                {
                    "game_id": game_id,
                    "placement": place,
                    "comp": p["comp"],
                    "augments": p["augments"],
                    "items": p["items"],
                }
            )
    return pd.DataFrame(rows)
