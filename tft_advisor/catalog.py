"""Synthetic game world used to generate training data when no Riot API key is available.

Everything here is invented for demonstration: the names are generic and the effect sizes are
hidden "ground truth" values the model has to rediscover from data. Swap in real data via
``tft_advisor.riot`` and none of this module is needed.
"""

from __future__ import annotations

# Hidden base strength added to a board's power for each comp.
COMPS: dict[str, dict] = {
    "Bruiser Frontline": {
        "strength": 0.6,
        "items": ["Warmog's Armor", "Sunfire Cape", "Bramble Vest", "Gargoyle Stoneplate"],
        "augments": ["Titanic Strength", "Stand United", "Iron Resolve"],
    },
    "Sniper Carry": {
        "strength": 0.3,
        "items": ["Last Whisper", "Giant Slayer", "Infinity Edge", "Rapid Firecannon"],
        "augments": ["Eagle Eye", "Critical Focus", "Long Shot"],
    },
    "Arcane Mage": {
        "strength": 0.4,
        "items": ["Rabadon's Deathcap", "Jeweled Gauntlet", "Blue Buff", "Archangel's Staff"],
        "augments": ["Mana Surge", "Spell Weaver", "Arcane Studies"],
    },
    "Assassin Dive": {
        "strength": 0.1,
        "items": ["Bloodthirster", "Edge of Night", "Hextech Gunblade", "Quicksilver"],
        "augments": ["Shadow Step", "Critical Focus", "Blood Pact"],
    },
    "Guardian Fortress": {
        "strength": -0.1,
        "items": ["Redemption", "Zeke's Herald", "Locket of the Iron Solari", "Banshee's Veil"],
        "augments": ["Iron Resolve", "Stand United", "Shared Burden"],
    },
    "Reroll Cheap": {
        "strength": 0.2,
        "items": ["Spear of Shojin", "Guinsoo's Rageblade", "Statikk Shiv", "Titan's Resolve"],
        "augments": ["Pocket Change", "Lucky Roll", "Cheap Shots"],
    },
    "Hyper Carry": {
        "strength": 0.5,
        "items": ["Infinity Edge", "Bloodthirster", "Giant Slayer", "Hand of Justice"],
        "augments": ["Carry Focus", "Critical Focus", "Golden Touch"],
    },
    "Summoner Swarm": {
        "strength": -0.3,
        "items": ["Morellonomicon", "Ionic Spark", "Dragon's Claw", "Spirit Visage"],
        "augments": ["Swarm Tactics", "Spell Weaver", "Shared Burden"],
    },
    "Ranger Volley": {
        "strength": 0.0,
        "items": ["Rapid Firecannon", "Statikk Shiv", "Last Whisper", "Guinsoo's Rageblade"],
        "augments": ["Long Shot", "Eagle Eye", "Combat Training"],
    },
    "Economy Flex": {
        "strength": -0.2,
        "items": ["Hand of Justice", "Quicksilver", "Titan's Resolve", "Zeke's Herald"],
        "augments": ["Golden Touch", "Pocket Change", "Lucky Roll"],
    },
}

# Hidden stand-alone value of each augment (negative placement shift = better). Positive "power"
# here means a stronger board. A few are deliberate traps with negative power.
AUGMENT_POWER: dict[str, float] = {
    "Titanic Strength": 0.9,
    "Stand United": 0.6,
    "Iron Resolve": 0.5,
    "Eagle Eye": 0.5,
    "Critical Focus": 0.8,
    "Long Shot": 0.4,
    "Mana Surge": 0.7,
    "Spell Weaver": 0.6,
    "Arcane Studies": 0.3,
    "Shadow Step": 0.4,
    "Blood Pact": 0.2,
    "Shared Burden": 0.1,
    "Pocket Change": 0.3,
    "Lucky Roll": 0.2,
    "Cheap Shots": -0.1,
    "Carry Focus": 1.0,
    "Golden Touch": 0.5,
    "Swarm Tactics": 0.0,
    "Combat Training": 0.4,
    # Trap augments: look flashy, hurt win rate.
    "Glass Cannon": -0.8,
    "Overconfidence": -0.9,
    "Risky Gamble": -0.5,
    "Empty Promise": -0.6,
    "Late Bloomer": -0.3,
}

# Extra power when an augment is in the played comp's synergy list.
SYNERGY_BONUS = 1.3
# Extra power for every held item that matches the played comp's preferred items.
ITEM_FIT_BONUS = 0.45
# Power contributed by every item held, regardless of fit.
ITEM_BASE_BONUS = 0.08

ALL_ITEMS: list[str] = sorted({i for c in COMPS.values() for i in c["items"]} | {"Tear of the Goddess", "Chain Vest"})
ALL_AUGMENTS: list[str] = sorted(AUGMENT_POWER)
