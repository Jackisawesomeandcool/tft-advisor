"""Discover board archetypes from real boards, and recommend ones reachable from what you hold.

Pipeline: each board becomes a vector over champions (weighted by star level), boards are clustered
with k-means on the L2-normalised vectors, and every cluster gets a profile: how often it appears,
how it places, its core champions, and the items its top-4 finishers carry.

Run on a crawl:
    python -m tft_advisor.boards data/riot.jsonl            # k chosen by silhouette score
    python -m tft_advisor.boards data/riot.jsonl --k 12     # or fix k yourself
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

GLOBAL_MEAN_PLACEMENT = 4.5


def clean_name(raw: str) -> str:
    """'DA_18_Greenfather' / 'DA_FloraFatalis18' / 'TFT_Item_InfinityEdge' -> readable names."""
    s = re.sub(r"^(DA_|TFT_Item_|TFT\d*_)", "", raw)
    s = re.sub(r"(?<!\d)18(?!\d)", "", s)
    return s.strip("_") or raw


def _vectorize(units: list[dict], index: dict[str, int]) -> np.ndarray:
    x = np.zeros(len(index), dtype=np.float32)
    for u in units:
        j = index.get(u["id"])
        if j is not None:
            x[j] = max(x[j], float(u.get("tier") or 1))     # star level as weight
    n = np.linalg.norm(x)
    return x / n if n else x


@dataclass
class Archetypes:
    unit_vocab: list[str]
    centers: np.ndarray            # (k, n_units), rows L2-normalised
    profiles: list[dict]
    labels: np.ndarray             # cluster of each training board
    silhouette: float | None

    def assign(self, units: list[dict]) -> tuple[int, float]:
        """Closest archetype to a board, with cosine similarity."""
        index = {u: i for i, u in enumerate(self.unit_vocab)}
        sims = self.centers @ _vectorize(units, index)
        j = int(np.argmax(sims))
        return j, float(sims[j])


def _profile(c: int, sub: pd.DataFrame, total: int) -> dict:
    n = len(sub)
    freq = Counter(uid for units in sub["units"] for uid in {u["id"] for u in units})
    core = [(uid, cnt / n) for uid, cnt in freq.most_common(8) if cnt / n >= 0.4]
    if not core:
        core = [(uid, cnt / n) for uid, cnt in freq.most_common(5)]

    traits = Counter()
    if "traits" in sub:
        for ts in sub["traits"]:
            if isinstance(ts, list):
                traits.update({t["name"] for t in ts})
    top_traits = [clean_name(t) for t, _ in traits.most_common(2)]
    name = " / ".join(top_traits) if top_traits else " / ".join(clean_name(u) for u, _ in core[:2])

    winners = sub[sub["placement"] <= 4]
    items = Counter(i for its in winners["items"] for i in its)
    return {
        "id": c,
        "name": name,
        "n": n,
        "share": n / total,
        "avg_placement": float(sub["placement"].mean()),
        "top4_rate": float((sub["placement"] <= 4).mean()),
        "core_units": core,
        "items": [i for i, _ in items.most_common(5)],
    }


def fit_archetypes(df: pd.DataFrame, k: int | None = None, k_range=range(6, 21),
                   min_unit_count: int = 5, seed: int = 0) -> Archetypes:
    """Cluster boards. With k=None, pick the k in ``k_range`` with the best silhouette score."""
    df = df.reset_index(drop=True)
    counts = Counter(u["id"] for units in df["units"] for u in units)
    vocab = sorted(u for u, c in counts.items() if c >= min_unit_count)
    index = {u: i for i, u in enumerate(vocab)}
    X = np.stack([_vectorize(units, index) for units in df["units"]])

    sil = None
    if k is None:
        best = None
        for kk in k_range:
            if kk >= len(df) // 10:
                break
            km = KMeans(kk, n_init=5, random_state=seed).fit(X)
            s = silhouette_score(X, km.labels_, sample_size=min(2000, len(X)), random_state=seed)
            if best is None or s > best[0]:
                best = (s, km)
        if best is None:
            km = KMeans(min(3, len(df)), n_init=5, random_state=seed).fit(X)
        else:
            sil, km = best
    else:
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        if k > 1:
            sil = float(silhouette_score(X, km.labels_, sample_size=min(2000, len(X)), random_state=seed))

    centers = km.cluster_centers_ / np.maximum(np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True), 1e-9)
    profiles = [_profile(c, df[km.labels_ == c], len(df)) for c in range(km.n_clusters)]
    return Archetypes(vocab, centers, profiles, km.labels_, None if sil is None else float(sil))


def recommend(arch: Archetypes, owned: list[str], top_n: int = 3,
              min_cover: float = 0.25, prior: int = 20) -> list[dict]:
    """Rank archetypes you could plausibly reach from the champions you hold.

    coverage       share of the archetype's core champions (weighted by how often they appear) you own
    expected_placement   the archetype's average placement, shrunk toward 4.5 when it has few boards
    Only archetypes with coverage >= min_cover are considered (all of them if you hold nothing).
    """
    owned_set = set(owned)
    out = []
    for p in arch.profiles:
        total = sum(f for _, f in p["core_units"]) or 1.0
        have = [u for u, _ in p["core_units"] if u in owned_set]
        missing = [u for u, _ in p["core_units"] if u not in owned_set]
        coverage = sum(f for u, f in p["core_units"] if u in owned_set) / total
        shrunk = (p["n"] * p["avg_placement"] + prior * GLOBAL_MEAN_PLACEMENT) / (p["n"] + prior)
        out.append({
            "archetype": p["name"], "id": p["id"], "boards": p["n"],
            "expected_placement": float(shrunk), "top4_rate": p["top4_rate"],
            "coverage": float(coverage), "you_have": have, "still_need": missing,
            "items": p["items"],
        })
    eligible = [o for o in out if o["coverage"] >= min_cover] or out
    eligible.sort(key=lambda o: o["expected_placement"])
    return eligible[:top_n]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tft_advisor.boards", description="Cluster crawled boards into archetypes")
    ap.add_argument("data", help="jsonl from the ingest command")
    ap.add_argument("--k", type=int, default=0, help="number of archetypes (0 = choose automatically)")
    ap.add_argument("--out", default="models/archetypes.joblib")
    args = ap.parse_args(argv)

    df = pd.read_json(args.data, lines=True)
    arch = fit_archetypes(df, k=args.k or None)
    print(f"{len(df)} boards -> {len(arch.profiles)} archetypes"
          + (f" (silhouette {arch.silhouette:.2f})" if arch.silhouette is not None else ""))
    for p in sorted(arch.profiles, key=lambda p: p["avg_placement"]):
        core = ", ".join(clean_name(u) for u, _ in p["core_units"][:6])
        print(f"{p['name'][:30]:<30} n={p['n']:<4} avg={p['avg_placement']:.2f} top4={p['top4_rate']:.0%}  core: {core}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(arch, args.out)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()