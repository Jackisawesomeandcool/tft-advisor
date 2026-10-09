"""Riot Games API ingestion for real TFT match data.

Produces the same row schema as ``synthetic.generate`` so the rest of the pipeline is unchanged.
You need a developer API key from https://developer.riotgames.com (free; the dev key expires
every 24h). Keep to Riot's API terms and rate limits (dev key: 20 req/s, 100 req/2 min).

Usage:
    python -m tft_advisor.cli ingest --api-key RGAPI-... --platform na1 --region americas \
        --players 50 --matches-per-player 20 --out data/riot.jsonl
"""

from __future__ import annotations

import time
from collections import deque
from typing import Iterator

import httpx
import pandas as pd

RANKED_QUEUE_ID = 1100


class RiotClient:
    """Tiny rate-limited client for the TFT endpoints we need."""

    def __init__(self, api_key: str, platform: str = "na1", region: str = "americas",
                 per_2min: int = 95, timeout: float = 15.0):
        self._headers = {"X-Riot-Token": api_key}
        self._platform_url = f"https://{platform}.api.riotgames.com"
        self._region_url = f"https://{region}.api.riotgames.com"
        self._http = httpx.Client(timeout=timeout)
        self._stamps: deque[float] = deque()
        self._per_2min = per_2min

    def _throttle(self) -> None:
        now = time.monotonic()
        while self._stamps and now - self._stamps[0] > 120:
            self._stamps.popleft()
        if len(self._stamps) >= self._per_2min:
            time.sleep(max(0.0, 120 - (now - self._stamps[0])) + 0.1)
        self._stamps.append(time.monotonic())

    def _get(self, url: str, params: dict | None = None):
        for _ in range(5):
            self._throttle()
            r = self._http.get(url, headers=self._headers, params=params)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", "5")))
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"Rate limited repeatedly for {url}")

    def challenger_puuids(self) -> list[str]:
        data = self._get(f"{self._platform_url}/tft/league/v1/challenger") or {}
        return [e["puuid"] for e in data.get("entries", []) if e.get("puuid")]

    def match_ids(self, puuid: str, count: int = 20) -> list[str]:
        url = f"{self._region_url}/tft/match/v1/matches/by-puuid/{puuid}/ids"
        return self._get(url, {"count": count}) or []

    def match(self, match_id: str) -> dict | None:
        return self._get(f"{self._region_url}/tft/match/v1/matches/{match_id}")


def dominant_trait(participant: dict) -> str | None:
    """Label a board by its most developed trait (highest style tier, then unit count)."""
    traits = [t for t in participant.get("traits", []) if t.get("style", 0) > 0]
    if not traits:
        return None
    best = max(traits, key=lambda t: (t["style"], t.get("num_units", 0)))
    return best["name"]


def _unit_record(u: dict) -> dict:
    return {
        "id": u.get("character_id"),
        "tier": int(u.get("tier", 1)),          # star level
        "rarity": u.get("rarity"),
        "items": list(u.get("itemNames", [])),
    }


def match_to_rows(match: dict, game_id: int, ranked_only: bool = True) -> list[dict]:
    """One row per player. Augments are optional: Set 18 matches no longer include them."""
    info = match.get("info", {})
    if ranked_only and info.get("queue_id") != RANKED_QUEUE_ID:
        return []
    match_id = match.get("metadata", {}).get("match_id")
    rows = []
    for p in info.get("participants", []):
        comp = dominant_trait(p)
        units = [_unit_record(u) for u in p.get("units", []) if u.get("character_id")]
        if comp is None or not units:
            continue
        rows.append(
            {
                "game_id": game_id,
                "match_id": match_id,
                "set_number": info.get("tft_set_number"),
                "game_version": info.get("game_version"),
                "placement": int(p["placement"]),
                "level": p.get("level"),
                "comp": comp,
                "augments": list(p.get("augments") or []),
                "items": [i for u in units for i in u["items"]],
                "units": units,
                "traits": [
                    {k: t.get(k) for k in ("name", "num_units", "style", "tier_current")}
                    for t in p.get("traits", [])
                    if t.get("style", 0) > 0          # keep only active traits
                ],
            }
        )
    return rows


def collect(client: RiotClient, players: int = 50, matches_per_player: int = 20,
            verbose: bool = True) -> pd.DataFrame:
    """Crawl top-ladder players' recent ranked games into a DataFrame (deduplicated by match)."""
    puuids = client.challenger_puuids()[:players]
    if verbose:
        print(f"ladder: {len(puuids)} players")
    seen: set[str] = set()
    rows: list[dict] = []
    fetched = usable = 0
    for puuid in puuids:
        for mid in client.match_ids(puuid, matches_per_player):
            if mid in seen:
                continue
            seen.add(mid)
            m = client.match(mid)
            if not m:
                continue
            fetched += 1
            new = match_to_rows(m, game_id=len(seen))
            usable += bool(new)
            rows.extend(new)
            if verbose and fetched % 25 == 0:
                print(f"  {fetched} matches fetched, {usable} ranked, {len(rows)} rows so far")
    if verbose:
        print(f"done: {len(seen)} unique match ids, {fetched} fetched, {usable} ranked, {len(rows)} rows")
    return pd.DataFrame(rows)
