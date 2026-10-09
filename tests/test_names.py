from tft_advisor.names import Names


def _names():
    return Names({
        "champion": {"DA_18_Diana": "Diana", "TFT9_Irelia": "Irelia"},
        "item": {"TFT_Item_InfinityEdge": "Infinity Edge"},
        "trait": {"DA_18_Coven": "Coven"},
    }, version="test")


def test_lookup_by_kind():
    n = _names()
    assert n.get("DA_18_Diana", "champion") == "Diana"
    assert n.get("TFT_Item_InfinityEdge", "item") == "Infinity Edge"


def test_lookup_is_case_insensitive():
    assert _names().get("da_18_diana", "champion") == "Diana"


def test_lookup_without_kind_searches_all_tables():
    assert _names().get("DA_18_Coven") == "Coven"


def test_unknown_ids_fall_back_to_a_cleaned_name():
    n = _names()
    assert n.get("DA_18_Greenfather", "champion") == "Greenfather"
    assert n.get("DA_Juggernaut18") == "Juggernaut"


def test_kind_does_not_leak_across_tables():
    n = _names()
    assert n.has("DA_18_Diana", "champion") and not n.has("DA_18_Diana", "item")