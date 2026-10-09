"""Translate Riot IDs (DA_18_Diana, TFT_Item_InfinityEdge, ...) into display names via Data Dragon.

    python -m tft_advisor.names data/riot.jsonl     # download names, report how many of your IDs match

In code:
    names = Names.load()
    names.get("DA_18_Diana", "champion")   # -> the real display name, or a cleaned-up ID if not found
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from .boards import clean_name

BASE = "https://ddragon.leagueoflegends.com"
FILES = {"champion": "tft-champion", "item": "tft-item", "trait": "tft-trait", "augment": "tft-augments"}


def _download(version: str) -> dict[str, dict[str, str]]:
    tables: dict[str, dict[str, str]] = {}
    for kind, fname in FILES.items():
        r = httpx.get(f"{BASE}/cdn/{version}/data/en_US/{fname}.json", timeout=30)
        r.raise_for_status()
        data = r.json().get("data", {})
        tables[kind] = {k: v.get("name", k) for k, v in data.items()}
    return tables


class Names:
    """ID -> display name, case-insensitive, falling back to a cleaned-up ID."""

    def __init__(self, tables: dict[str, dict[str, str]], version: str | None = None):
        self.version = version
        self._t = {kind: {k.lower(): v for k, v in m.items()} for kind, m in tables.items()}

    def get(self, raw: str, kind: str | None = None) -> str:
        for k in ([kind] if kind else list(self._t)):
            hit = self._t.get(k, {}).get(raw.lower())
            if hit:
                return hit
        return clean_name(raw)

    def has(self, raw: str, kind: str) -> bool:
        return raw.lower() in self._t.get(kind, {})

    @classmethod
    def load(cls, cache_dir: str = "data/ddragon", refresh: bool = False) -> "Names":
        """Use the newest Data Dragon version; cache it on disk so we only download once per patch."""
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        version = None
        try:
            version = httpx.get(f"{BASE}/api/versions.json", timeout=15).json()[0]
        except httpx.HTTPError:
            pass                                    # offline: fall back to whatever is cached
        if version is None:
            cached = sorted(cache.glob("*.json"))
            if not cached:
                raise RuntimeError("Can't reach Data Dragon and nothing is cached yet.")
            path = cached[-1]
            return cls(json.loads(path.read_text()), path.stem)
        path = cache / f"{version}.json"
        if refresh or not path.exists():
            path.write_text(json.dumps(_download(version)))
        return cls(json.loads(path.read_text()), version)


def _coverage(names: Names, kind: str, ids: set[str]) -> None:
    found = {i for i in ids if names.has(i, kind)}
    missing = sorted(ids - found)
    print(f"{kind:<9} {len(found)}/{len(ids)} matched")
    if missing:
        print("          unmatched examples:", ", ".join(missing[:8]))


def main(argv: list[str] | None = None) -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(prog="tft_advisor.names")
    ap.add_argument("data", help="jsonl from the ingest command")
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    args = ap.parse_args(argv)

    names = Names.load(refresh=args.refresh)
    df = pd.read_json(args.data, lines=True)
    print(f"Data Dragon version {names.version}, checking {len(df)} boards\n")
    _coverage(names, "champion", {u["id"] for units in df["units"] for u in units})
    _coverage(names, "item", {i for items in df["items"] for i in items})
    if "traits" in df:
        _coverage(names, "trait", {t["name"] for ts in df["traits"] if isinstance(ts, list) for t in ts})
    sample = sorted({u["id"] for units in df["units"] for u in units})[:5]
    print("\nsample:", {s: names.get(s, "champion") for s in sample})


if __name__ == "__main__":
    main()