import numpy as np
import pytest

from tft_advisor import riot
from tft_advisor.features import Vocab


def test_each_lobby_has_unique_placements_1_to_8(games):
    for _, grp in games.groupby("game_id"):
        assert sorted(grp["placement"]) == list(range(1, 9))


def test_encoding_layout(games):
    v = Vocab.fit(games)
    x = v.encode_one(["Carry Focus"], ["Infinity Edge", "Infinity Edge"], "Hyper Carry")
    na, ni = len(v.augments), len(v.items)
    assert x[v.augments.index("Carry Focus")] == 1
    assert x[na + v.items.index("Infinity Edge")] == 2          # item counts, not just presence
    assert x[na + ni + v.comps.index("Hyper Carry")] == 1
    assert x[na + ni + len(v.comps)] == 1 and x[-1] == 2         # n_augments, n_items
    assert v.encode_one([], [], None).sum() == 0                 # empty state = zeros


def test_validate_rejects_unknown(games):
    v = Vocab.fit(games)
    with pytest.raises(ValueError):
        v.validate(["Not An Augment"], [])


def test_model_beats_baseline_on_held_out_games(bundle):
    for view in ("full_board", "early_game"):
        m = bundle.metrics[view]
        assert m["mae"] < m["baseline_mae"]
        assert m["top4_auc"] > 0.55
    assert bundle.metrics["full_board"]["top4_auc"] > bundle.metrics["early_game"]["top4_auc"]


def test_strong_augment_beats_trap_augment(advisor):
    ranked = advisor.rank_augments([], ["Infinity Edge"], ["Carry Focus", "Glass Cannon"])
    assert ranked[0]["augment"] == "Carry Focus"
    assert ranked[0]["delta"] < 0 < ranked[-1]["delta"]


def test_builds_prefer_comp_matching_augments_and_items(advisor):
    out = advisor.recommend_builds(["Critical Focus", "Carry Focus"], ["Infinity Edge", "Bloodthirster", "Giant Slayer"])
    assert out[0]["comp"] in {"Hyper Carry", "Sniper Carry", "Assassin Dive"}
    assert all(r["expected_placement"] <= out[-1]["expected_placement"] for r in out[:1])
    assert out[0]["reasons"], "explanations should be present"


def test_riot_match_parsing():
    match = {"info": {"queue_id": 1100, "participants": [
        {"placement": 2, "augments": ["A", "B", "C"],
         "traits": [{"name": "Sniper", "style": 2, "num_units": 4}, {"name": "Brawler", "style": 1, "num_units": 2}],
         "units": [{"itemNames": ["X", "Y"]}, {"itemNames": ["Z"]}]},
        {"placement": 5, "augments": [], "traits": [], "units": []},  # unusable -> skipped
    ]}}
    rows = riot.match_to_rows(match, game_id=7)
    assert rows == [{"game_id": 7, "placement": 2, "comp": "Sniper", "augments": ["A", "B", "C"], "items": ["X", "Y", "Z"]}]
    match["info"]["queue_id"] = 1090  # normal game is ignored by default
    assert riot.match_to_rows(match, 7) == []
