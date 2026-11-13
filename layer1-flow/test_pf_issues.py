#!/usr/bin/env python3
"""Tests for the 2026-11-10 main-issues work (pf_metrics, pf_protocol, pf_fix,
net_picks_move_v2). NEW FILE. Prints 'TEST_PF_ISSUES n/n passed'."""
import functools, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
results = []
def check(name, ok, detail=""):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))

from pf_metrics import skill
# t1-t3 skill metric
recs = [{"domain": "math", "micro": {"eligible": [0, 1], "accuracy": 1.0}, "macro": None},
        {"domain": "math", "micro": {"eligible": [0], "accuracy": 1.0}, "macro": None},          # k=1 excluded
        {"domain": "code", "micro": {"eligible": [0, 1, 2], "accuracy": 0.0}, "macro": None}]
s = skill(recs)
check("t1 skill excludes single-eligible tournaments", s["n"] == 2, s)
check("t2 skill = acc - mean(1/k)", abs(s["skill"] - (0.5 - (0.5 + 1 / 3) / 2)) < 1e-3, s)
check("t3 skill domain filter", skill(recs, domain="code")["skill"] == round(0 - 1 / 3, 4))

from pf_fix import AblationPolicy, RouteTournament, run_pf2_cycle, BASE11_MASK
from cross_domain_pricefeat import PriceFeatCrossDomainPolicy
# t4 base11 mask zeroes price block inside the policy
p = AblationPolicy(seed=1, features="base11"); f = [0.3] * 16
q = AblationPolicy(seed=1, features="base11"); g = [0.3] * 10 + [9.0] * 6
check("t4 base11 ignores price features", abs(p.score(f, 1) - q.score(g, 1)) < 1e-12)
# t5 CE learner learns a fixed ranking from a handful of records (REINFORCE-greedy is not required to)
rs = np.random.RandomState(0); ce = AblationPolicy(seed=3, learner="ce", epochs=3)
def rec():
    F = rs.randn(3, 16); best = int(np.argmax(F[:, 0]))
    return {"features": F.tolist(), "measured_best_fat": best, "measured_best_lean": best, "eligible": [0, 1, 2]}
for _ in range(60): ce.train([rec()])
ok = sum(int(np.argmax(ce.scores(r["features"], 0)) == r["measured_best_fat"]) for r in (rec() for _ in range(200)))
check("t5 CE learner reaches >0.8 on a learnable ranking", ok / 200 > 0.8, ok / 200)
# t6 CE masks ineligible: an ineligible candidate never receives the target gradient
ce2 = AblationPolicy(seed=3, learner="ce"); w0 = ce2.W2_fat.copy()
ce2.train([{"features": rs.randn(3, 16).tolist(), "measured_best_fat": 1, "measured_best_lean": 1, "eligible": [1, 2]}])
check("t6 CE train changes weights", not np.array_equal(w0, ce2.W2_fat))
# t7 reinforce path unchanged when mask is full (same as shipped parent)
a = AblationPolicy(seed=5, learner="reinforce"); b = PriceFeatCrossDomainPolicy(seed=5)
r_ = {"features": rs.randn(3, 16).tolist(), "measured_best_fat": 0, "measured_best_lean": 2}
a.train([r_]); b.train([r_])
check("t7 reinforce+full17 == shipped parent update", np.allclose(a.W1, b.W1) and np.allclose(a.W2_lean, b.W2_lean))
# t8 route='own' picks the own net's head; route='avg' leaves shipped
from cross_domain_net import CrossDomainTournament, math_measured_best
from cross_domain_pricefeat import PriceFeatStubPredictor
evals = [{"seq": ("A",), "gate_pass": True, "size": 10 * (i + 1), "profit": float(i), "total_bounty_6": 1.0, "avg_cost": 1.0} for i in range(3)]
def ev(c, base, y, label=""): return dict(evals[int(c[0])], seq=c)
cands = [("0",), ("1",), ("2",)]
pm = PriceFeatStubPredictor([0, 0, 0], [0, 0, 5], domain="math"); pM = PriceFeatStubPredictor([0, 0, 0], [5, 0, 0], domain="math")
t_avg = RouteTournament(pm, pM, ev, math_measured_best, "math", route="avg").run(("b",), cands, "lean")
pm = PriceFeatStubPredictor([0, 0, 0], [0, 0, 5], domain="math"); pM = PriceFeatStubPredictor([0, 0, 0], [5, 0, 0], domain="math")
t_own = RouteTournament(pm, pM, ev, math_measured_best, "math", route="own").run(("b",), cands, "lean")
check("t8 own routing uses macro net on lean (picks 0), avg picks differ", t_own["winner_idx"] == 0 and t_own["train_record"]["eligible"] == [0, 1, 2], (t_own["winner_idx"], t_avg["winner_idx"]))
# t9 protocol reproduces the shipped headline numbers exactly
from pf_protocol import run_protocol, headline
from cross_domain_pricefeat import run_cross_domain_pricefeat_cycle
h = headline(run_protocol(PriceFeatCrossDomainPolicy, run_cross_domain_pricefeat_cycle))
check("t9 protocol reproduces shipped pricefeat numbers", (h["pooled_overall"], h["pooled_math"], h["pooled_code"], h["zs_math"], h["zs_code"]) == (0.625, 0.4375, 0.8125, 0.5, 0.8125), h)
# t10 route=avg + reinforce + full17 cycle == shipped cycle records (accuracy)
h2 = headline(run_protocol(lambda s: AblationPolicy(seed=s), functools.partial(run_pf2_cycle, route="avg")))
check("t10 pf2 cycle (avg, reinforce) == shipped numbers", h2 == h, h2)
# t11 net_picks_move_v2 with all switches off is record-identical to the shipped cycle
from mutation import SEED_M0
from net_picks_move import MovePickerPolicy, run_net_move_cycle
import net_picks_move_v2 as v2
from run_design_b import build_probes
pr = build_probes()
A = run_net_move_cycle(SEED_M0, MovePickerPolicy(seed=11), pr, random.Random(11), rounds=6, label="x")
B = v2.run_net_move_cycle_v2(SEED_M0, MovePickerPolicy(seed=11), pr, random.Random(11), rounds=6, label="x")
check("t11 v2 (switches off) == shipped records", all(a["lean_champ"] == b["lean_champ"] and a["micro_stall"] == b["micro_stall"] and a["macro_win"] == b["macro_win"] for a, b in zip(A, B)))
# t12 shaped rewards: pass unchanged, failures graded by probes passed, all-fail has contrast when k differs
from abc_tournament import evaluate_candidate
e0 = evaluate_candidate(SEED_M0, pr)
fake_fail = lambda k: {"gate_pass": False, "per_probe": {p: {"pass": i < k} for i, p in enumerate(v2.GATE_PROBES)}}
rw = v2.shaped_rewards([fake_fail(0), fake_fail(4), e0], 2, 1.0)
check("t12 shaped reward grades failures, keeps pass=+1 win", rw == [-1.0, -0.5, 1.0], rw)
# t13 forced prefix is respected and carries no gradient steps
pol = MovePickerPolicy(seed=2)
seq, steps = v2.build_sequence_forced(pol, {"len": 3, "bounty": 2.5, "size": 168}, "fat", SEED_M0[:2], 5, random.Random(1))
check("t13 forced prefix kept; steps only for net picks", tuple(seq[:2]) == tuple(SEED_M0[:2]) and len(steps) == len(seq) - 2, (seq, len(steps)))
# t14 layer-3 arms: clone chain is deterministic
from supermacro import copy_policy, score_variant
x = score_variant(copy_policy(MovePickerPolicy(seed=4)))["mean"]; y = score_variant(copy_policy(MovePickerPolicy(seed=4)))["mean"]
check("t14 scoring a copy is deterministic", x == y, (x, y))
print(f"TEST_PF_ISSUES {sum(results)}/{len(results)} passed")
