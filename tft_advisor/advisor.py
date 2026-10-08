"""Turn model predictions into decisions: which augment to pick, which build to go for, and why."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Bundle


@dataclass
class Advisor:
    bundle: Bundle

    # ---- low level -------------------------------------------------------------------------
    def _predict(self, states: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
        X = self.bundle.vocab.encode_many(states)
        return self.bundle.reg.predict(X), self.bundle.clf.predict_proba(X)[:, 1]

    def _validate(self, augments, items, comp=None) -> None:
        self.bundle.vocab.validate(augments, items, comp)

    # ---- augment choice --------------------------------------------------------------------
    def rank_augments(self, held_augments: list[str], items: list[str], offered: list[str],
                      comp: str | None = None) -> list[dict]:
        """Rank offered augments by predicted placement if taken now.

        ``delta`` is the change in expected placement vs. not taking any of them (negative = better).
        ``best_comp`` is the comp this augment pairs best with, given your current items.
        """
        self._validate(held_augments + offered, items, comp)
        comps = self.bundle.vocab.comps
        base_p, base_t = self._predict([(held_augments, items, comp)])

        results = []
        for a in offered:
            aug = held_augments + [a]
            place, top4 = self._predict([(aug, items, comp)])
            # Which comp gains the most from this augment? (gain = with minus without, so the
            # comp that is simply strongest overall doesn't win by default)
            with_a, _ = self._predict([(aug, items, c) for c in comps])
            without_a, _ = self._predict([(held_augments, items, c) for c in comps])
            comp_place = with_a
            j = int(np.argmin(with_a - without_a))
            results.append({
                "augment": a,
                "expected_placement": float(place[0]),
                "top4_prob": float(top4[0]),
                "delta": float(place[0] - base_p[0]),
                "best_comp": comps[j],
                "best_comp_placement": float(comp_place[j]),
            })
        return sorted(results, key=lambda r: r["expected_placement"])

    # ---- build choice ----------------------------------------------------------------------
    def recommend_builds(self, augments: list[str], items: list[str], top_n: int = 3) -> list[dict]:
        """Score every comp given your augments and items; explain the top ones."""
        self._validate(augments, items)
        comps = self.bundle.vocab.comps
        place, top4 = self._predict([(augments, items, c) for c in comps])
        order = np.argsort(place)[:top_n]

        out = []
        for j in order:
            comp = comps[int(j)]
            profile = self.bundle.comp_profiles.get(comp, [])
            held = set(items)
            out.append({
                "comp": comp,
                "expected_placement": float(place[j]),
                "top4_prob": float(top4[j]),
                "items_you_have": [i for i in profile if i in held],
                "items_to_look_for": [i for i in profile if i not in held],
                "reasons": self.explain(augments, items, comp),
            })
        return out

    # ---- explanations ----------------------------------------------------------------------
    def explain(self, augments: list[str], items: list[str], comp: str, top_k: int = 4) -> list[dict]:
        """Leave-one-out attribution: how much worse does the board get if we remove each piece?

        Positive ``impact`` means that augment/item is helping the predicted placement.
        """
        base, _ = self._predict([(augments, items, comp)])
        base = float(base[0])
        variants: list[tuple[str, str, tuple]] = []
        for a in augments:
            variants.append(("augment", a, ([x for x in augments if x != a], items, comp)))
        for it in sorted(set(items)):
            removed = list(items)
            removed.remove(it)
            variants.append(("item", it, (augments, removed, comp)))
        if not variants:
            return []
        preds, _ = self._predict([v[2] for v in variants])
        rows = [{"kind": k, "name": n, "impact": float(p - base)} for (k, n, _), p in zip(variants, preds)]
        rows.sort(key=lambda r: -abs(r["impact"]))
        return rows[:top_k]
