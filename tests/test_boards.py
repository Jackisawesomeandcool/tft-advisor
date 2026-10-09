import numpy as np
import pandas as pd
import pytest

from tft_advisor import boards


def _planted_boards(seed=0):
    """Four planted archetypes with distinct champions and different average placements."""
    rng = np.random.default_rng(seed)
    cores = [[f"u{a * 7 + i}" for i in range(7)] for a in range(4)]
    means = [3.0, 4.6, 5.2, 4.2]
    noise_units = [f"x{i}" for i in range(10)]
    rows = []
    for a, core in enumerate(cores):
        for _ in range(300):
            chosen = list(rng.choice(core, 6, replace=False)) + list(rng.choice(noise_units, 2, replace=False))
            units = [{"id": u, "tier": int(rng.integers(1, 4)), "rarity": 1, "items": []} for u in chosen]
            place = int(np.clip(round(rng.normal(means[a], 1.8)), 1, 8))
            rows.append({"units": units, "placement": place, "items": [f"I{a}"] * (1 if place <= 4 else 0),
                         "traits": [{"name": f"DA_18_Trait{a}"}], "true": a})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def planted():
    return _planted_boards()


@pytest.fixture(scope="module")
def arch(planted):
    return boards.fit_archetypes(planted, k=None, k_range=range(3, 8))


def test_clean_name():
    assert boards.clean_name("DA_18_Greenfather") == "Greenfather"
    assert boards.clean_name("DA_FloraFatalis18") == "FloraFatalis"
    assert boards.clean_name("TFT9_Irelia") == "Irelia"
    assert boards.clean_name("TFT_Item_InfinityEdge") == "InfinityEdge"


def test_clustering_recovers_planted_archetypes(planted, arch):
    purity = np.mean([
        pd.Series(planted["true"][arch.labels == c]).value_counts(normalize=True).iloc[0]
        for c in np.unique(arch.labels)
    ])
    assert purity > 0.9


def test_profiles_are_sensible(arch):
    best = min(arch.profiles, key=lambda p: p["avg_placement"])
    assert best["avg_placement"] < 3.5 and best["n"] > 100
    assert best["name"] == "Trait0"            # trait names are cleaned for display
    assert {"u0", "u1"} <= {u for u, _ in best["core_units"]}


def test_recommend_prefers_reachable_strong_archetype(arch):
    top = boards.recommend(arch, ["u0", "u1", "u2"], top_n=2)[0]
    assert "u0" in top["you_have"] and top["coverage"] > 0.3
    assert top["still_need"], "should say which champions are still missing"


def test_recommend_with_nothing_owned_returns_best_overall(arch):
    top = boards.recommend(arch, [], top_n=1)[0]
    assert {"u0", "u1"} <= set(top["still_need"])      # the planted strongest archetype


def test_recommend_ignores_archetypes_you_cannot_reach(arch):
    out = boards.recommend(arch, ["u14", "u15", "u16"], top_n=3, min_cover=0.25)
    assert all(o["coverage"] >= 0.25 for o in out)


def test_assign_maps_a_board_to_its_archetype(planted, arch):
    row = planted.iloc[0]
    j, sim = arch.assign(row["units"])
    assert j == arch.labels[0] and sim > 0.5