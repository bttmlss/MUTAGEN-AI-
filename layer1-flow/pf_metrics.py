#!/usr/bin/env python3
"""pf_metrics: chance-corrected scoring for the cross-domain tournaments.
NEW FILE.

Why: the shipped accuracy is scored only among gate-passing ('eligible')
candidates. A tournament with 1 eligible candidate is auto-correct (any
rule scores 1.0) and one with 2 eligible has chance 0.5, so the real
chance level is NOT 1/3 for math (measured: math micro ~0.69-0.79, math
macro ~0.50, code 0.333, overall ~0.47-0.48). 'skill' removes that:
for every tournament with k >= 2 eligible candidates, skill_i =
(correct_i - 1/k_i); the mean of skill_i is the accuracy ABOVE the
tournament's own chance level (0 = chance, >0 = real, <0 = anti-correlated).
Tournaments with k == 1 carry no information and are excluded.
"""
import math


def tournament_skill_rows(recs, domain=None, which=None, combined_key="accuracy"):
    """Yield (domain, which, correct, k) for informative tournaments.
    combined_key: 'accuracy' (combined, shipped), 'accuracy_micro' or
    'accuracy_macro' (per-net head pick)."""
    for r in recs:
        if domain and r["domain"] != domain:
            continue
        for w in ("micro", "macro"):
            if which and w != which:
                continue
            t = r.get(w)
            if not t or not t.get("eligible") or len(t["eligible"]) < 2:
                continue
            a = t.get(combined_key)
            if a is None:
                continue
            yield (r["domain"], w, float(a), len(t["eligible"]))


def skill(recs, domain=None, which=None, combined_key="accuracy"):
    """Return dict(skill, acc, chance, n, se) over informative tournaments."""
    rows = list(tournament_skill_rows(recs, domain, which, combined_key))
    if not rows:
        return {"skill": None, "acc": None, "chance": None, "n": 0, "se": None}
    n = len(rows)
    acc = sum(c for _, _, c, _ in rows) / n
    ch = sum(1.0 / k for _, _, _, k in rows) / n
    # variance of (correct - 1/k) under H0 (uniform pick): p=1/k each
    var = sum((1.0 / k) * (1 - 1.0 / k) for _, _, _, k in rows) / (n * n)
    return {"skill": round(acc - ch, 4), "acc": round(acc, 4), "chance": round(ch, 4),
            "n": n, "se": round(math.sqrt(var), 4)}


def skill_z(recs, **kw):
    s = skill(recs, **kw)
    if not s["n"] or not s["se"]:
        return None
    return round(s["skill"] / s["se"], 2)


def all_skill(recs):
    out = {"all": skill(recs)}
    for d in ("math", "code"):
        out[d] = skill(recs, domain=d)
        for w in ("micro", "macro"):
            out[f"{d}_{w}"] = skill(recs, domain=d, which=w)
    return out
