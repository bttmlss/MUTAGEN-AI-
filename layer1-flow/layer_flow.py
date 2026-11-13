#!/usr/bin/env python3
"""Three-layer flow, tested on the strip scorecard.

New file. Does not modify the shipped loops.

Layer 1 changes an equation. A variant is a product only if it fits
back into its own system. The champion that fits back is what layer
2 is allowed to use.

Layer 2 changes the code. It uses the layer 1 champions that fit
back as its engines. A code variant that was not built from one of
those engines is not a product.

Layer 3 changes the net. The net is scored on the strip: fat cells
are layer 1, lean cells are layer 2, each cell a source to a target.
The floor is chance on that strip. A net that does not clear it can
win the round, but its weights are not written into the model that
picks the next mutations.
"""
import numpy as np

DOMAINS = ("math", "code", "calculus", "physics")
N_FEATURES = 4
N_CANDIDATES = 3


class Net:
    def __init__(self, w):
        self.w = np.asarray(w, dtype=float).copy()

    def score(self, x):
        return float(self.w @ np.asarray(x, dtype=float))

    def copy(self):
        return Net(self.w)


def build_exam(n_per_cell=6, seed=11):
    """One strip-shaped exam.

    Each cell is a source to a target. Fat cells are layer 1
    (equation). Lean cells are layer 2 (code). Feature 0 is a real
    signal, weaker when the target is calculus, matching the dim
    cells on the recorded scorecard. A candidate fits back with
    probability 0.7. Layer 2 candidates also name the layer 1
    engine they were built from; that engine fits back or it does
    not.
    """
    rng = np.random.default_rng(seed)
    cells = {}
    for source in DOMAINS:
        for target in DOMAINS:
            for layer, kind in (("fat", "equation"), ("lean", "code")):
                items = []
                for _ in range(n_per_cell):
                    cands = []
                    for _c in range(N_CANDIDATES):
                        x = rng.normal(size=N_FEATURES)
                        # Calculus targets carry a weaker signal.
                        signal = x[0] * (0.4 if target == "calculus" else 1.0)
                        noise = 0.3 * rng.normal()
                        quality = signal + noise
                        fits = bool(rng.random() < 0.7)
                        engine_fits = True
                        if kind == "code":
                            engine_fits = bool(rng.random() < 0.7)
                        cands.append({
                            "x": x, "quality": quality,
                            "fits_back": fits,
                            "engine_fits": engine_fits,
                        })
                    items.append(cands)
                cells[(source, target, layer)] = items
    return cells


def _eligible(cand, layer):
    if not cand["fits_back"]:
        return False
    if layer == "lean" and not cand["engine_fits"]:
        return False
    return True


def cell_score(net, items, layer):
    """Accuracy on one cell, among the candidates that fit back.

    The gate runs first. A variant that does not fit back is not in
    the tournament, so the net never gets credit for it and never
    gets blamed for it. Ties credit 1/|tie|.
    """
    credit = 0.0
    n = 0
    for cands in items:
        eligible = [i for i, c in enumerate(cands) if _eligible(c, layer)]
        if not eligible:
            continue
        n += 1
        best = max(eligible, key=lambda i: cands[i]["quality"])
        scores = [(net.score(cands[i]["x"]), i) for i in eligible]
        top = max(s for s, _ in scores)
        tied = [i for s, i in scores if s == top]
        if best in tied:
            credit += 1.0 / len(tied)
    if n == 0:
        return None
    return credit / n


def strip(net, exam):
    """The scorecard: fat cells (layer 1) and lean cells (layer 2)."""
    fat, lean = {}, {}
    for (source, target, layer), items in exam.items():
        s = cell_score(net, items, layer)
        key = f"{source}->{target}"
        if layer == "fat":
            fat[key] = s
        else:
            lean[key] = s
    return {"fat": fat, "lean": lean}


def _mean(d):
    vals = [v for v in d.values() if v is not None]
    return sum(vals) / len(vals) if vals else None


def _all(card):
    vals = [v for v in list(card["fat"].values()) + list(card["lean"].values())
            if v is not None]
    return sum(vals) / len(vals) if vals else None


def chance_of(exam):
    """What a net with no opinion scores: 1/|eligible| per item."""
    zero = Net(np.zeros(N_FEATURES))
    card = strip(zero, exam)
    return {"fat": _mean(card["fat"]), "lean": _mean(card["lean"]),
            "all": _all(card)}


def lifts_off(score, floor):
    return score is not None and score > floor + 1e-9


def mutate(parent, selector, rng, scale=0.2):
    direction = np.asarray(selector.w, dtype=float)
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction = direction / norm
    noise = rng.normal(size=parent.w.shape)
    noise = noise / (np.linalg.norm(noise) + 1e-8)
    return Net(parent.w + scale * (0.5 * direction + 0.5 * noise))


def population(parent, selector, rng, n, scale=0.2):
    out = [parent.copy()]
    for _ in range(n - 1):
        out.append(mutate(parent, selector, rng, scale=scale))
    return out


def run_generation(base, selector, exam, floor, rng, pop=6, scale=0.2):
    nets = population(base, selector, rng, pop, scale=scale)
    scored = []
    for net in nets:
        card = strip(net, exam)
        fat = _mean(card["fat"])
        lean = _mean(card["lean"])
        overall = _all(card)
        scored.append({"net": net, "fat": fat, "lean": lean,
                       "overall": overall, "card": card})
    scored.sort(key=lambda r: (-(r["overall"] or -1), ))
    champ = scored[0]
    committed = lifts_off(champ["overall"], floor)
    if committed:
        selector.w = champ["net"].w.copy()
    rec = {
        "fat": round(champ["fat"], 4),
        "lean": round(champ["lean"], 4),
        "overall": round(champ["overall"], 4),
        "floor": round(floor, 4),
        "lifted": committed,
        "committed": committed,
        "fat_cells": {k: round(v, 4) for k, v in champ["card"]["fat"].items()},
        "lean_cells": {k: round(v, 4) for k, v in champ["card"]["lean"].items()},
    }
    return rec, champ["net"]


def run(gens=5, pop=6, seed=11):
    rng = np.random.default_rng(seed)
    exam = build_exam(seed=seed)
    floors = chance_of(exam)
    floor = floors["all"]
    base = Net(np.zeros(N_FEATURES))
    selector = Net(np.zeros(N_FEATURES))
    history = []
    for g in range(1, gens + 1):
        rec, base = run_generation(base, selector, exam, floor, rng,
                                   pop=pop)
        rec["gen"] = g
        rec["selector"] = [round(float(x), 4) for x in selector.w]
        history.append(rec)
    return {"floor": floors, "history": history,
            "final_selector": [round(float(x), 4) for x in selector.w]}
