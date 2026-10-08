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


def match_to_rows(match: dict, game_id: int, ranked_only: bool = True) -> list[dict]:
    info = match.get("info", {})
    if ranked_only and info.get("queue_id") != RANKED_QUEUE_ID:
        return []
    rows = []
    for p in info.get("participants", []):
        comp = dominant_trait(p)
        augments = p.get("augments", [])
        if comp is None or not augments:
            continue
        items = [i for u in p.get("units", []) for i in u.get("itemNames", [])]
        rows.append(
            {"game_id": game_id, "placement": int(p["placement"]), "comp": comp,
             "augments": list(augments), "items": items}
        )
    return rows


def collect(client: RiotClient, players: int = 50, matches_per_player: int = 20) -> pd.DataFrame:
    """Crawl top-ladder players' recent ranked games into a DataFrame (deduplicated by match)."""
    seen: set[str] = set()
    rows: list[dict] = []

    def _ids() -> Iterator[str]:
        for puuid in client.challenger_puuids()[:players]:
            for mid in client.match_ids(puuid, matches_per_player):
                if mid not in seen:
                    seen.add(mid)
                    yield mid

    for game_id, mid in enumerate(_ids()):
        m = client.match(mid)
        if m:
            rows.extend(match_to_rows(m, game_id))
    return pd.DataFrame(rows)
