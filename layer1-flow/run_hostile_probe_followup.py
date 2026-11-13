"""Part 1 follow-up: C6/C6b full measurement (rates + gate-pass joint)
and append to hostile_probe_results.json. Does NOT modify any code."""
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


def filler(n_terms, vars_per=6):
    terms, idx = [], 0
    for _ in range(n_terms):
        vs = []
        for _ in range(vars_per):
            vs.append(Var(f"f{idx}"))
            idx += 1
        terms.append(Mul(tuple(vs)))
    return terms


def quad(u, b, c):
    return Add((Pow(u, 2), Mul((Const(b), u)), Const(c)))


def C6():
    u = Var("u")
    q = quad(u, 5, 6)
    t = Pow(q, 4)
    return normalize(Add(tuple([t, Pow(Var("x"), 3), Pow(Var("y"), 3)] + filler(17, 6))))


def C6b():
    u = Var("u")
    q = quad(u, 5, 6)
    t = Pow(q, 4)
    return normalize(Add(tuple([t] + filler(19, 6))))


SEQS = {
    "M0": ["EXPAND_POW", "DISTRIBUTE", "COLLECT"],
    "L0": ["SUM_CUBES", "EXPAND_POW", "DISTRIBUTE"],
    "FQ_first": ["FACTOR_QUADRATIC", "EXPAND_POW", "DISTRIBUTE"],
    "NEW3": ["DIFF_SQUARES", "SUM_CUBES", "FACTOR_QUADRATIC"],
    "OLDGROW": ["EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE"],
    "GROW3": ["EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE", "DISTRIBUTE"],
}


def measure(eq, seq, n=10):
    kills = fwds = gate = 0
    maxn = 0
    reasons = {}
    per_seed = []
    for s in range(n):
        seed = 1000 + s
        mf = MutationFunction(seq=tuple(seq), label="T")
        t = test_variant(mf, Clone(eq, "P"), seed)
        if t["kill"]:
            kills += 1
            reasons[t["kill_reason"]] = reasons.get(t["kill_reason"], 0) + 1
        if t["forward"]:
            fwds += 1
        if t["forward"] and not t["kill"]:
            gate += 1
        rng = random.Random(seed)
        tr = apply_sequence(eq, list(seq), rng)
        mx = max(node_count(st) for st in tr["states"])
        maxn = max(maxn, mx)
        per_seed.append({"seed": seed, "forward": bool(t["forward"]),
                         "kill": bool(t["kill"]),
                         "gate_pass": bool(t["forward"] and not t["kill"]),
                         "maxnodes": mx, "kill_reason": t["kill_reason"]})
    return {"seq": list(seq), "kill": kills, "forward": fwds, "gate_pass": gate,
            "maxnodes": maxn, "kill_reasons": reasons, "per_seed": per_seed}


def main():
    doc = json.load(open(RESULTS))
    for nm, fn in [("C6_quad4_powcubes", C6), ("C6b_quad4_no_cubes", C6b)]:
        eq = fn()
        acts = enumerate_legal_actions(eq)
        per = {}
        for a in acts:
            per[a[0]] = per.get(a[0], 0) + 1
        entry = {"nodes": node_count(eq), "depth": depth(eq),
                 "rendered": render(eq), "legal_actions": per, "seqs": {}}
        for sn, seq in SEQS.items():
            entry["seqs"][sn] = measure(eq, seq)
            m = entry["seqs"][sn]
            print(f"{nm} {sn}: kill={m['kill']}/10 forward={m['forward']}/10 "
                  f"gate={m['gate_pass']}/10 maxnodes={m['maxnodes']}", flush=True)
        doc["candidates"][nm] = entry
    doc["verdict"] = {
        "clean_hostile_kill_based": [],
        "note": ("clean (kill-based) = M0 kills >=8/10 AND a new-leading seq "
                 "is forward >=8/10 with 0 kills. NONE of C1-C6b meets it: "
                 "best M0 kill rate is 3/10 (C6b, C1-OLDGROW)."),
        "gate_wall": {
            "probe": "C6b_quad4_no_cubes",
            "note": ("By the GATE (forward+alive, what Part 2 selects on), "
                     "C6b separates cleanly: M0 gate-pass 0/10, FQ_first "
                     "10/10, OLDGROW 0/10. It is a gate wall, NOT a kill "
                     "wall (M0 kills only 3/10; the other 7/10 fail via "
                     "stall, not death). Used as the 7th probe in Part 2, "
                     "labelled as a gate wall."),
            "M0_gate_pass": "0/10", "FQ_first_gate_pass": "10/10",
        },
        "why_no_kill_wall": [
            "EXPAND_POW picks among Pow sites; any quadratic (needed for "
            "FACTOR_QUADRATIC) contains an inner u^2 Pow, a competing "
            "non-explosive site. Picking u^2 stalls (no DISTRIBUTE site), "
            "so M0's kill rate is capped by site choice, not the node limit.",
            "New moves do not reduce node count (SUM_CUBES increases it, "
            "DIFF_SQUARES neutral, FACTOR_QUADRATIC neutral); only "
            "FACTOR_QUADRATIC-first reduces growth, via term-count "
            "reduction in the (quadratic)^k case (~25-node margin).",
            "normalize folds bare Consts (8+27->35), so SUM_CUBES needs Pow "
            "cubes, which create more competing EXPAND_POW sites.",
            "COLLECT is per-group (one monomial per application), so the "
            "constant-collapse wall needs multiple COLLECTs.",
            "Lowering the node limit alone would not fix the kill rate "
            "(site-choice cap). What would be needed: a per-step node-growth "
            "cap, or counting a stall as death (a yardstick change), or a "
            "construction with a single explosive Pow site and no competing "
            "Pow — structurally blocked while a quadratic is required.",
        ],
        "kill_limits_unchanged": {"MAX_NODES": 200, "MAX_DEPTH": 20},
    }
    tmp = RESULTS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, RESULTS)
    print("WROTE", RESULTS, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
