#!/usr/bin/env python3
"""Part 1 — hostile probe (the wall) search.

Goal: an equation where OLD moves kill and NEW moves keep it alive.
Kill = detectors.py (depth >20 / nodes >200 / bare constant /
exception). A stall is NOT a kill.

Candidates tested across seeds (apply_sequence picks sites by seeded
rng, so kill/survival is seed-dependent; we report rates, not single
runs). RUN, not a build: no code is modified.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import test_variant
from expr import Add, Const, Mul, Pow, Var, depth, node_count, normalize, render
from moves import apply_sequence, enumerate_legal_actions
from mutation import Clone, MutationFunction

RESULTS = os.path.join(HERE, "hostile_probe_results.json")

NEW_MOVES = {'DIFF_SQUARES', 'SUM_CUBES', 'DIFF_CUBES', 'FACTOR_QUADRATIC'}
N_SEEDS = 10

SEQS = {
    "M0": ["EXPAND_POW", "DISTRIBUTE", "COLLECT"],
    "L0": ["SUM_CUBES", "EXPAND_POW", "DISTRIBUTE"],
    "FQ_first": ["FACTOR_QUADRATIC", "EXPAND_POW", "DISTRIBUTE"],
    "NEW3": ["SUM_CUBES", "FACTOR_QUADRATIC", "DIFF_SQUARES"],
    "NEW3_FQ": ["FACTOR_QUADRATIC", "SUM_CUBES", "DIFF_SQUARES"],
    "OLDGROW": ["EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE"],
    "COLLECT_first": ["COLLECT", "EXPAND_POW", "DISTRIBUTE"],
    "FQ_only": ["FACTOR_QUADRATIC", "FACTOR_QUADRATIC", "FACTOR_QUADRATIC"],
}


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def filler(n_terms, vars_per=6):
    """Inert filler terms: products of distinct variables (no Pow, no
    Add inside, no factorable pattern) — they add nodes without
    creating EXPAND_POW / DISTRIBUTE / new-move sites. Names f0, f1,
    ... never collide with pattern variables."""
    terms = []
    idx = 0
    for _ in range(n_terms):
        vs = []
        for _ in range(vars_per):
            vs.append(Var(f"f{idx}"))
            idx += 1
        terms.append(Mul(tuple(vs)) if len(vs) > 1 else vs[0])
    return terms


def quad(u, b, c):
    return Add((Pow(u, 2), Mul((Const(b), u)), Const(c)))


def candidate_C1():
    """(u^2+5u+6)^3 as the explosive term + inert filler to N~160 +
    bare-Const cubes (8, 27) for SUM_CUBES (no Pow site)."""
    u = Var("u")
    q = quad(u, 5, 6)
    t = Pow(q, 3)
    terms = [t, Const(8), Const(27)] + filler(20, 6)
    return normalize(Add(tuple(terms)))


def candidate_C2():
    """Same as C1 but SUM_CUBES via x^3+y^3 (Pow sites compete)."""
    u, x, y = Var("u"), Var("x"), Var("y")
    q = quad(u, 5, 6)
    t = Pow(q, 3)
    terms = [t, Pow(x, 3), Pow(y, 3)] + filler(20, 6)
    return normalize(Add(tuple(terms)))


def candidate_C3():
    """(u^2+5u+6)^2 (lower power) + filler to N~170 + Const cubes."""
    u = Var("u")
    q = quad(u, 5, 6)
    t = Pow(q, 2)
    terms = [t, Const(8), Const(27)] + filler(22, 6)
    return normalize(Add(tuple(terms)))


def candidate_C4():
    """BigSum/BigProd explosion: Mul((10-term Add, 50-node product))."""
    vs = [Var(n) for n in "abcdefghij"]
    big_add = Add(tuple(vs))
    # big product: 5 binomials
    bp = Mul(tuple(Add((Var(n), Var(n + "2"))) for n in "klmno"))
    # factorable quadratic inside the big sum's terms is NOT present;
    # this candidate tests raw DISTRIBUTE growth only.
    terms = [Mul((big_add, bp)), Const(8), Const(27)]
    return normalize(Add(tuple(terms)))


def candidate_C5():
    """Constant-collapse wall, ONLY cancelling pairs (no surviving term).
    (a^2-b^2) + (-a^2+b^2): COLLECT collapses to 0 unless DIFF_SQUARES
    converts a pair first."""
    a, b = Var("a"), Var("b")
    return normalize(Add((
        Pow(a, 2), Mul((Const(-1), Pow(b, 2))),
        Mul((Const(-1), Pow(a, 2))), Pow(b, 2),
    )))


CANDIDATES = {
    "C1_quad3_constcubes": candidate_C1,
    "C2_quad3_powcubes": candidate_C2,
    "C3_quad2_constcubes": candidate_C3,
    "C4_bigsum_bigprod": candidate_C4,
    "C5_collapse_only": candidate_C5,
}


def run_seq_rates(eq, seq):
    """Kill/forward rates over N_SEEDS; also max nodes reached."""
    kills = fwds = 0
    maxn = 0
    maxd = 0
    kill_reasons = {}
    for s in range(N_SEEDS):
        seed = 1000 + s
        mf = MutationFunction(seq=tuple(seq), label="T")
        t = test_variant(mf, Clone(eq, "P"), seed)
        if t["kill"]:
            kills += 1
            kill_reasons[t["kill_reason"]] = kill_reasons.get(t["kill_reason"], 0) + 1
        if t["forward"]:
            fwds += 1
        rng = random.Random(seed)
        tr = apply_sequence(eq, list(seq), rng)
        for st in tr["states"]:
            maxn = max(maxn, node_count(st))
            maxd = max(maxd, depth(st))
    return {"kill_rate": f"{kills}/{N_SEEDS}", "forward_rate": f"{fwds}/{N_SEEDS}",
            "max_nodes": maxn, "max_depth": maxd,
            "kill_reasons": kill_reasons}


def main():
    out = {"candidates": {}, "verdict": None}
    for cname, cfn in CANDIDATES.items():
        eq = cfn()
        acts = enumerate_legal_actions(eq)
        per = {}
        for m in sorted(set(a[0] for a in acts)):
            per[m] = sum(1 for a in acts if a[0] == m)
        rec = {
            "rendered": render(eq),
            "nodes": node_count(eq),
            "depth": depth(eq),
            "legal_actions": per,
            "seqs": {},
        }
        print(f"=== {cname}: nodes={rec['nodes']} depth={rec['depth']} ===")
        print(f"  render: {rec['rendered'][:160]}")
        print(f"  legal: {per}")
        for sname, seq in SEQS.items():
            r = run_seq_rates(eq, seq)
            rec["seqs"][sname] = {"seq": seq, **r}
            print(f"  {sname:14s} {seq}: kill={r['kill_rate']} "
                  f"forward={r['forward_rate']} maxnodes={r['max_nodes']} "
                  f"maxdepth={r['max_depth']} reasons={r['kill_reasons']}")
        out["candidates"][cname] = rec
    # clean-hostile test: M0 kills on >=8/10 AND some new-leading seq is
    # forward+alive on >=8/10 (kill 0/10).
    clean = []
    for cname, rec in out["candidates"].items():
        m0 = rec["seqs"]["M0"]
        m0k = int(m0["kill_rate"].split("/")[0])
        for sname in ["FQ_first", "NEW3", "NEW3_FQ", "L0"]:
            s = rec["seqs"][sname]
            sk = int(s["kill_rate"].split("/")[0])
            sf = int(s["forward_rate"].split("/")[0])
            if m0k >= 8 and sk == 0 and sf >= 8:
                clean.append((cname, sname))
    out["verdict"] = {
        "clean_hostile": clean,
        "note": ("clean = M0 kills >=8/10 AND a new-leading seq is "
                 "forward >=8/10 with 0 kills"),
    }
    print("=== VERDICT ===")
    print("clean hostile (candidate, new seq):", clean if clean else "NONE")
    atomic_json(RESULTS, out)
    print("wrote", RESULTS)


if __name__ == "__main__":
    main()
