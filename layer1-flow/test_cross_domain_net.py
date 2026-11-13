#!/usr/bin/env python3
"""test_cross_domain_net: independent tests for the cross-domain net
(cross_domain_net.py). Run: python3 test_cross_domain_net.py"""
import math
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_net import (CHANCE_ACC, CrossDomainPolicy,
                              CrossDomainPredictor, CrossDomainStubPredictor,
                              CrossDomainTournament, FEATURE_NAMES,
                              N_FEATURES, code_measured_best,
                              math_measured_best, shared_features)
from code_abc_tournament import evaluate_code_candidate
from code_complexity import complexity_vector
from expr import Add, Const, Mul, Var
from run_design_b import build_probes

FAILS = []
N_CHECKS = [0]


def check(name, cond, detail=""):
    N_CHECKS[0] += 1
    print(("PASS " if cond else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def _params_equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _snap_params(pol):
    return pol.snapshot()


# ---------------------------------------------------------------- 1. features


def t1_features_same_length():
    base_m = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    f_m = shared_features(base_m, base_m, "math")
    prog = Mul((Add((Var("x"), Const(2))), Const(3)))
    f_c = shared_features(prog, prog, "code")
    check("t1_same_length", len(f_m) == N_FEATURES == len(f_c),
          f"math {len(f_m)} code {len(f_c)}")
    check("t1_names", len(FEATURE_NAMES) == N_FEATURES)


def t1_math_values():
    # M0 vs M0, hand-computed: size 3, complexity 3 distinct, depth 3,
    # branch 0 (no macros), bind 3 (all restructuring singles).
    base = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    f = shared_features(base, base, "math")
    exp = [math.log1p(3), math.log1p(3), 1.0, math.log1p(3), 1.0,
           math.log1p(3), 0.0, math.log1p(3), 0.0, 0.0]
    check("t1_math_values", all(abs(a - b) < 1e-9 for a, b in zip(f, exp)),
          f"got {[round(v, 3) for v in f]}")
    # Longer sequence vs M0: size 4, ratio 4/3, expansion 1.
    f2 = shared_features(("EXPAND_POW", "DISTRIBUTE", "COLLECT", "EXPAND_POW"),
                         base, "math")
    check("t1_math_expansion",
          abs(f2[2] - 4.0 / 3.0) < 1e-9 and f2[9] == 1.0 and f2[8] == 0.0,
          f"ratio {f2[2]:.3f} expansion {f2[9]}")
    # A macro in the sequence counts as branch.
    f3 = shared_features(("MACRO2",), base, "math")
    check("t1_math_branch", abs(f3[6] - math.log1p(1)) < 1e-9
          and abs(f3[7] - 0.0) < 1e-9,
          f"branch {f3[6]:.3f} bind {f3[7]:.3f}")


def t1_code_values():
    # (x+2)*3: N=5, L=0, B=0, D=3. vs itself: all ratios 1, domain 1.
    prog = Mul((Add((Var("x"), Const(2))), Const(3)))
    assert complexity_vector(prog) == (5, 0, 0, 3)
    f = shared_features(prog, prog, "code")
    exp = [math.log1p(5), math.log1p(5), 1.0, math.log1p(0), 0.0,
           math.log1p(3), 0.0, 0.0, 1.0, 0.0]
    check("t1_code_values", all(abs(a - b) < 1e-9 for a, b in zip(f, exp)),
          f"got {[round(v, 3) for v in f]}")
    # A Let program: Let u0 = 2+x in u0*3 — has L=1, N>5.
    from expr import Let
    prog2 = Let("u0", Add((Const(2), Var("x"))),
                Mul((Var("u0"), Const(3))))
    n, l, b, d = complexity_vector(prog2)
    f2 = shared_features(prog2, prog, "code")
    check("t1_code_let",
          abs(f2[7] - math.log1p(1)) < 1e-9 and f2[8] == 1.0
          and abs(f2[0] - math.log1p(n)) < 1e-9,
          f"vec {(n, l, b, d)} bind {f2[7]:.3f}")


# ---------------------------------------------------------------- 2. independence


def t2_net_independence():
    pol_micro = CrossDomainPolicy(seed=11)
    pol_macro = CrossDomainPolicy(seed=22)
    check("t2_separate_objects", pol_micro is not pol_macro)
    before_micro = _snap_params(pol_micro)
    before_macro = _snap_params(pol_macro)
    base = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    recs = [{"features": [shared_features(base, base, "math")] * 3,
             "measured_best_fat": 0, "measured_best_lean": 0,
             "yardstick": 0} for _ in range(5)]
    pol_micro.train(recs)
    check("t2_train_micro_leaves_macro",
          _params_equal(before_macro, _snap_params(pol_macro)),
          "macro params bit-identical after micro trained")
    check("t2_train_micro_changes_micro",
          not _params_equal(before_micro, _snap_params(pol_micro)),
          "micro params change on its own training")


# ---------------------------------------------------------------- 3. synergy


def _stub_tourney():
    # Math domain, stub predictors with fixed scores; evaluator returns
    # gate_pass True for all, size = index (so measured-best fat = 2).
    pm = CrossDomainStubPredictor([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    pa = CrossDomainStubPredictor([3.0, 2.0, 1.0], [1.0, 2.0, 3.0])

    def ev(c, base, yardstick, label=""):
        return {"gate_pass": True, "size": int(c[0]) if c else 0,
                "profit": 0.0, "seq": c}

    def mb(evals, eligible, yardstick):
        return max(eligible, key=lambda i: (evals[i]["size"], -i))

    t = CrossDomainTournament(pm, pa, ev, mb, "math")
    return t


def t3_combined_is_average():
    t = _stub_tourney()
    base = ("A", "B")
    cands = [(0,), (1,), (2,)]
    res = t.run(base, cands, "fat", label="t3")
    # micro pred_fat [1,2,3], macro pred_fat [3,2,1] -> combined [2,2,2]
    check("t3_combined_average",
          all(abs(v - 2.0) < 1e-9 for v in res["combined"]),
          f"combined {res['combined']}")
    check("t3_no_agreement_no_bonus",
          res["agreement"] is False and res["synergy_bonus_applied"] is False
          and res["combined_scored"] == res["combined"],
          f"agreement {res['agreement']}")


def t3_synergy_on_agreement():
    pm = CrossDomainStubPredictor([1.0, 2.0, 3.0])
    pa = CrossDomainStubPredictor([1.0, 2.0, 3.0])

    def ev(c, base, yardstick, label=""):
        return {"gate_pass": True, "size": int(c[0]), "profit": 0.0, "seq": c}

    def mb(evals, eligible, yardstick):
        return max(eligible, key=lambda i: (evals[i]["size"], -i))

    t = CrossDomainTournament(pm, pa, ev, mb, "math")
    res = t.run(("A", "B"), [(0,), (1,), (2,)], "fat", label="t3b")
    check("t3_agreement_bonus",
          res["agreement"] is True and res["synergy_bonus_applied"] is True
          and abs(res["combined_scored"][2] - (3.0 + 0.10)) < 1e-9,
          f"scored {res['combined_scored']}")
    check("t3_agreement_winner",
          res["winner_idx"] == 2 and res["accuracy"] == 1.0,
          f"winner {res['winner_idx']} acc {res['accuracy']}")


# ---------------------------------------------------------------- 4. gradient


def t4_gradient():
    pol = CrossDomainPolicy(seed=0)
    base = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    rec = {"features": [shared_features(base, base, "math"),
                        shared_features(("EXPAND_POW", "DISTRIBUTE",
                                         "COLLECT", "EXPAND_POW"),
                                        base, "math"),
                        shared_features(("FACTOR",), base, "math")],
           "measured_best": 1, "yardstick": 0}

    def loss_fn():
        x = np.asarray([list(f) + [0.0] for f in rec["features"]])
        s, _ = pol._forward(x, 0)
        p = np.exp(s - s.max())
        p /= p.sum()
        a = int(np.argmax(s))
        r = 1.0 if a == rec["measured_best"] else 0.0
        return -(r - pol.baseline[0]) * np.log(p[a])

    def analytic():
        x = np.asarray([list(f) + [0.0] for f in rec["features"]])
        s, h = pol._forward(x, 0)
        p = np.exp(s - s.max())
        p /= p.sum()
        a = int(np.argmax(s))
        r = 1.0 if a == rec["measured_best"] else 0.0
        adv = r - pol.baseline[0]
        ds = adv * p.copy()
        ds[a] -= adv
        return (h.T @ ds, x.T @ (np.outer(ds, pol.W2_fat) * (1.0 - h * h)))

    eps = 1e-6
    worst = 0.0
    for (i, j) in [(0, 0), (5, 3), (10, 15)]:
        old = pol.W1[i, j]
        pol.W1[i, j] = old + eps
        l1 = loss_fn()
        pol.W1[i, j] = old - eps
        l2 = loss_fn()
        pol.W1[i, j] = old
        num = (l1 - l2) / (2 * eps)
        _, dW1 = analytic()
        worst = max(worst, abs(num - dW1[i, j]))
    for k in [0, 7]:
        old = pol.W2_fat[k]
        pol.W2_fat[k] = old + eps
        l1 = loss_fn()
        pol.W2_fat[k] = old - eps
        l2 = loss_fn()
        pol.W2_fat[k] = old
        num = (l1 - l2) / (2 * eps)
        dW2, _ = analytic()
        worst = max(worst, abs(num - dW2[k]))
    # Lean head: same check with yardstick bit 1 and the lean target.
    def loss_fn_lean():
        x = np.asarray([list(f) + [1.0] for f in rec["features"]])
        s, _ = pol._forward(x, 1)
        p = np.exp(s - s.max())
        p /= p.sum()
        a = int(np.argmax(s))
        r = 1.0 if a == 0 else 0.0  # lean target: smallest (index 0)
        return -(r - pol.baseline[1]) * np.log(p[a])

    old = pol.W2_lean[3]
    pol.W2_lean[3] = old + eps
    l1 = loss_fn_lean()
    pol.W2_lean[3] = old - eps
    l2 = loss_fn_lean()
    pol.W2_lean[3] = old
    num = (l1 - l2) / (2 * eps)
    x = np.asarray([list(f) + [1.0] for f in rec["features"]])
    s, h = pol._forward(x, 1)
    p = np.exp(s - s.max())
    p /= p.sum()
    a = int(np.argmax(s))
    r = 1.0 if a == 0 else 0.0
    adv = r - pol.baseline[1]
    ds = adv * p.copy()
    ds[a] -= adv
    ana = float((h.T @ ds)[3])
    worst = max(worst, abs(num - ana))
    check("t4_gradient", worst < 1e-5, f"worst finite-diff err {worst:.2e}")


def t4_learning():
    pol = CrossDomainPolicy(seed=1)
    base = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    rng = random.Random(0)
    recs = []
    for _ in range(30):
        n = rng.randint(1, 6)
        seqs = [tuple(["EXPAND_POW"] * k) for k in (n, n + 1, n + 2)]
        recs.append({"features": [shared_features(s, base, "math")
                                  for s in seqs],
                     "measured_best_fat": 2, "measured_best_lean": 0,
                     "yardstick": 0})

    def acc(rs):
        ok = 0
        for r in rs:
            s = pol.scores(r["features"], r["yardstick"])
            if int(np.argmax(s)) == r["measured_best_fat"]:
                ok += 1
        return ok / len(rs)

    before = acc(recs[:10])
    for _ in range(3):
        pol.train(recs)
    after = acc(recs[:10])
    check("t4_learning", after == 1.0 and pol.n_updates == 180,
          f"acc {before:.2f} -> {after:.2f}, n_updates {pol.n_updates}")


# ---------------------------------------------------------------- 5. cycle


def t4_both_heads_train():
    """The training fix: a net trained ONLY on micro records must
    improve its LEAN head too (the record carries both measured-bests).
    Before the fix, the lean head never got signal and its predictions
    were out-of-distribution noise."""
    pol = CrossDomainPolicy(seed=3)
    base = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    rng = random.Random(1)
    recs = []
    for _ in range(30):
        n = rng.randint(1, 6)
        seqs = [tuple(["EXPAND_POW"] * k) for k in (n, n + 1, n + 2)]
        recs.append({"features": [shared_features(s, base, "math")
                                  for s in seqs],
                     "measured_best_fat": 2, "measured_best_lean": 0,
                     "yardstick": 0})

    def acc_fat(rs):
        ok = sum(1 for r in rs
                 if int(np.argmax(pol.scores(r["features"], 0)))
                 == r["measured_best_fat"])
        return ok / len(rs)

    def acc_lean(rs):
        ok = sum(1 for r in rs
                 if int(np.argmax(pol.scores(r["features"], 1)))
                 == r["measured_best_lean"])
        return ok / len(rs)

    fat_before, lean_before = acc_fat(recs[:10]), acc_lean(recs[:10])
    for _ in range(3):
        pol.train(recs)
    fat_after, lean_after = acc_fat(recs[:10]), acc_lean(recs[:10])
    check("t4_both_heads_train",
          fat_after == 1.0 and lean_after == 1.0,
          f"fat {fat_before:.2f}->{fat_after:.2f}, "
          f"lean {lean_before:.2f}->{lean_after:.2f} (micro records only)")


def t5_cycle_runs():
    from cross_domain_net import run_cross_domain_cycle
    probes = build_probes()
    pol_micro = CrossDomainPolicy(seed=11)
    pol_macro = CrossDomainPolicy(seed=22)
    recs = run_cross_domain_cycle(
        pol_micro, pol_macro, probes,
        random.Random(11), random.Random(11),
        rounds=4, label="t5", seed=11, train=True)
    check("t5_cycle_len", len(recs) == 8, f"{len(recs)} records")
    math_recs = [r for r in recs if r["domain"] == "math"]
    code_recs = [r for r in recs if r["domain"] == "code"]
    lean_gate = all(r["lean_eval"]["gate_pass"] for r in recs)
    check("t5_lean_gate_all", lean_gate, "lean passes gate every round, both domains")
    check("t5_domains", len(math_recs) == 4 and len(code_recs) == 4)
    check("t5_trained", pol_micro.n_updates > 0 and pol_macro.n_updates > 0,
          f"micro n_updates {pol_micro.n_updates}, macro {pol_macro.n_updates}")
    check("t5_code_lean_smaller",
          all(r["lean_eval"]["size"] <= r["fat_eval"]["size"] for r in code_recs),
          "code lean <= fat every round")


def t5_zero_shot_runs():
    from cross_domain_net import run_cross_domain_cycle
    probes = build_probes()
    pol_micro = CrossDomainPolicy(seed=11)
    pol_macro = CrossDomainPolicy(seed=22)
    recs = run_cross_domain_cycle(
        pol_micro, pol_macro, probes,
        random.Random(11), random.Random(11),
        rounds=4, label="t5z", seed=11, train=False)
    check("t5_zero_shot_no_train",
          pol_micro.n_updates == 0 and pol_macro.n_updates == 0)
    check("t5_zero_shot_len", len(recs) == 8)


def t5_gate_rejects_breaking():
    # Code measured-best + gate: a behavior-breaking candidate is
    # ineligible; the tournament's measured-best ignores it.
    base = Mul((Add((Var("x"), Const(2))), Const(3)))
    breaking = Mul((Add((Var("x"), Const(3))), Const(3)))  # (x+3)*3
    ev = evaluate_code_candidate(breaking, base)
    check("t5_gate_rejects_breaking", ev["gate_pass"] is False,
          f"gate_reason {ev['gate_reason']}")
    ok_ev = evaluate_code_candidate(base, base)
    check("t5_gate_accepts_same", ok_ev["gate_pass"] is True)


def main():
    tests = [t1_features_same_length, t1_math_values, t1_code_values,
             t2_net_independence, t3_combined_is_average,
             t3_synergy_on_agreement, t4_gradient, t4_learning,
             t4_both_heads_train,
             t5_cycle_runs, t5_zero_shot_runs, t5_gate_rejects_breaking]
    for t in tests:
        t()
    total = N_CHECKS[0]
    print(f"TEST_CROSS_DOMAIN_NET {total - len(FAILS)}/{total} passed")
    if FAILS:
        print("FAILURES:", FAILS)
        sys.exit(1)


if __name__ == "__main__":
    main()
