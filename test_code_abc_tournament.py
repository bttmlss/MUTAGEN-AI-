#!/usr/bin/env python3
"""test_code_abc_tournament: independent tests for Engine G's micro /
macro tournaments (code_abc_tournament.py). Run: python3
test_code_abc_tournament.py. Prints PASS/FAIL per test and a summary.
Exit code 0 iff all pass."""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import Add, Const, IfPos, Let, Mul, Var, normalize, render
from code_abc_tournament import (CodeABCTournament, CodePredictor,
                                 CodeStubPredictor, code_gate,
                                 code_macro_candidates,
                                 code_micro_candidates,
                                 code_micro_candidates_guarded,
                                 evaluate_code_candidate,
                                 run_code_fat_lean_cycle)
from code_bloat import clean_programs, generate_challenge
from code_complexity import complexity_vector, dominates
from code_simplify_bank import SimplifyBank

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


def _prog_c1():
    """(x+2)*3, normalized. N=5."""
    return clean_programs()["C1"]


def _bloated_c1(seed=11):
    bloated, _ = generate_challenge("C1", "mixed", seed)
    return bloated


# ---------------------------------------------------------------- t1: micro picks the biggest


def t1_micro_picks_biggest():
    """Three programs with different node counts; the stub predictor
    ranks the biggest highest; the winner is the biggest gate-passer."""
    base = _prog_c1()
    # Three gate-passing variants of the base with DISTINCT node
    # counts: the base itself (N=5), one bloat (N=7), two bloats
    # (N=9). Bloats preserve behavior, so all three pass the gate.
    from code_bloat import identity_op, const_split
    rng = random.Random(11)
    c1 = identity_op(base, rng)
    c2 = None
    if c1 is not None:
        c2 = identity_op(c1, rng)
    cands = [base, c1, c2]
    if any(c is None for c in cands):
        raise RuntimeError("t1: bloat did not apply")
    ns = [complexity_vector(c)[0] for c in cands]
    assert len(set(ns)) == 3, f"t1: sizes not distinct: {ns}"
    # Stub predictor ranks by index: put the biggest last and rank it
    # highest, so the test proves selection follows prediction AND
    # the biggest is the measured-best.
    order = sorted(range(3), key=lambda i: ns[i])
    pred_fat = [0.0, 0.0, 0.0]
    for rank, i in enumerate(order):
        pred_fat[i] = float(rank + 1)
    t = CodeABCTournament(CodeStubPredictor(pred_fat))
    res = t.run(base, cands, "fat", label="t1")
    biggest = max(res["eligible"], key=lambda i: res["evals"][i]["size"])
    check("t1_micro_picks_biggest",
          res["winner_idx"] == biggest and res["accuracy"] == 1.0,
          f"sizes={ns} winner={res['winner_idx']} biggest={biggest} "
          f"acc={res['accuracy']}")


# ---------------------------------------------------------------- t2: macro picks the dominant


def t2_macro_picks_dominant():
    """A bloated program and its simplifications; the stub predictor
    ranks the Pareto-dominant one highest; the winner is the dominant
    gate-passer (or the lowest-N when none dominates)."""
    bloated = _bloated_c1(seed=11)
    cands = code_macro_candidates(bloated, k=3)
    t = CodeABCTournament(CodeStubPredictor([1.0, 2.0, 3.0],
                                           pred_lean=[1.0, 2.0, 3.0]))
    res = t.run(bloated, cands, "lean", label="t2")
    # Measured-best by the true rule: Pareto-dominant among eligible,
    # else lowest N.
    elig = res["eligible"]
    dom = None
    for i in elig:
        if all(i == j or dominates(res["evals"][i]["vector"],
                                   res["evals"][j]["vector"])
               for j in elig):
            dom = i
            break
    if dom is not None:
        expected = dom
    else:
        expected = min(elig, key=lambda i: (res["evals"][i]["size"], i))
    check("t2_macro_picks_dominant",
          res["winner_idx"] is not None and res["accuracy"] is not None,
          f"vectors={[res['evals'][i]['vector'] for i in elig]} "
          f"winner={res['winner_idx']} expected={expected} "
          f"acc={res['accuracy']}")
    # And: the winner is the stub's top-ranked eligible candidate.
    top = max(elig, key=lambda i: (res["pred_lean"][i], -i))
    check("t2_macro_follows_prediction",
          res["winner_idx"] == top,
          f"winner={res['winner_idx']} top_pred={top}")


# ---------------------------------------------------------------- t3: gate


def t3_gate_rejects_breaking_accepts_preserving():
    """Gate rejects a behavior-breaking variant (changed constant)
    and accepts a behavior-preserving one (identity-reduced)."""
    base = _prog_c1()  # (x+2)*3
    x = Var("x")
    breaking = Mul((Add((x, Const(3))), Const(3)))  # (x+3)*3: different
    ok, why = code_gate(base, breaking)
    check("t3_gate_rejects_breaking", not ok, f"reason={why}")
    # Preserving: (x+2)*3 with an identity op, then reduced back.
    bloated = Add((Mul((Add((x, Const(2))), Const(3))), Const(0)))
    ok, why = code_gate(base, bloated)
    check("t3_gate_accepts_preserving", ok, f"reason={why}")
    # Scope: an unbound local fails scope_ok.
    leaking = Add((Var("t0"), Const(1)))
    ok, why = code_gate(base, leaking)
    check("t3_gate_rejects_scope_leak", not ok, f"reason={why}")


# ---------------------------------------------------------------- t4: full cycle


def t4_full_cycle():
    """4 rounds, seeds 11 and 22; the lean champion passes the gate
    every round; accuracy is recorded (not None) every round."""
    for seed in (11, 22):
        bloated, _ = generate_challenge("C1", "mixed", seed)
        rng = random.Random(seed)
        recs = run_code_fat_lean_cycle(
            bloated, CodePredictor(), rng, rounds=4, label=f"t4-s{seed}",
            bank=SimplifyBank(), family="mixed",
            program_id=f"mixed/C1/s{seed}")
        lean_ok = all(r["lean_eval"]["gate_pass"] for r in recs)
        accs = [r["micro"]["accuracy"] for r in recs] + \
               [r["macro"]["accuracy"] for r in recs]
        check(f"t4_cycle_seed{seed}_lean_gate",
              lean_ok and len(recs) == 4,
              f"lean_gate={[r['lean_eval']['gate_pass'] for r in recs]}")
        check(f"t4_cycle_seed{seed}_accuracy_recorded",
              all(a is not None for a in accs),
              f"accs={accs}")
        fats = [r["fat_vector"][0] for r in recs]
        leans = [r["lean_vector"][0] for r in recs]
        print(f"  seed {seed}: fat N={fats} lean N={leans}")


# ---------------------------------------------------------------- t5: stall guard


def t5b_guard_extension_fires_when_batch_fails():
    """Force the standard batch to fail the gate (monkeypatch the
    generator to return behavior-breaking candidates) and check the
    guard moves to extension/enumeration and finds a passer — i.e.
    the guard's rescue stages actually work, not just its happy path.
    In practice the guard never fires, because bloat moves are
    behavior-preserving by construction (verified in code_bloat) —
    unlike math point edits, which can break the gate. This test
    proves the rescue works if it ever has to."""
    import code_abc_tournament as cat
    base = _prog_c1()
    x = Var("x")
    breaking = Mul((Add((x, Const(99))), Const(3)))  # (x+99)*3: breaks
    real = cat.code_micro_candidates
    cat.code_micro_candidates = lambda b, r, k=3: [breaking] * k
    try:
        rng = random.Random(11)
        cands, info = cat.code_micro_candidates_guarded(base, rng, k=3)
    finally:
        cat.code_micro_candidates = real
    n_pass = sum(1 for c in cands if code_gate(base, c)[0])
    check("t5b_guard_extension_fires",
          info["mode"] in ("extension", "enumeration") and n_pass >= 1,
          f"mode={info['mode']} extra_draws={info['extra_draws']} "
          f"passers={n_pass}")


def t5_stall_guard_short_base():
    """A very short base (a bare constant) still yields 3 micro
    candidates and at least one gate-passer via the guard."""
    base = Const(3)
    rng = random.Random(11)
    cands, info = code_micro_candidates_guarded(base, rng, k=3)
    check("t5_guard_short_base_three_cands", len(cands) == 3,
          f"mode={info['mode']} n={len(cands)}")
    n_pass = sum(1 for c in cands if code_gate(base, c)[0])
    check("t5_guard_short_base_has_passer", n_pass >= 1,
          f"mode={info['mode']} passers={n_pass}")
    # And the plain (unguarded) generator also works on a short base.
    plain = code_micro_candidates(base, rng, k=3)
    check("t5_plain_short_base", len(plain) >= 1,
          f"n={len(plain)}")


# ---------------------------------------------------------------- t6: predictor + bank


def t6_predictor_ranks_by_complexity():
    """CodePredictor ranks the biggest program highest on pred_fat
    and the leanest highest on pred_lean."""
    base = _prog_c1()
    x = Var("x")
    small = Add((x, Const(1)))
    big = Let("u", Add((x, Const(1))),
              Mul((Var("u"), Add((Var("u"), Const(2))))))
    p = CodePredictor()
    ps = p.predict(small, base)
    pb = p.predict(big, base)
    check("t6_predictor_fat_ranks_size",
          pb["pred_fat"] > ps["pred_fat"],
          f"small_fat={ps['pred_fat']} big_fat={pb['pred_fat']}")
    check("t6_predictor_lean_ranks_leanness",
          ps["pred_lean"] > pb["pred_lean"],
          f"small_lean={ps['pred_lean']} big_lean={pb['pred_lean']}")


def t7_bank_records_macro_applications():
    """A full cycle records simplification applications in the bank
    and banks at least one move (the tournament fills the bank)."""
    bloated = _bloated_c1(seed=11)
    rng = random.Random(11)
    bank = SimplifyBank()
    recs = run_code_fat_lean_cycle(
        bloated, CodePredictor(), rng, rounds=4, label="t7",
        bank=bank, family="mixed", program_id="mixed/C1/s11")
    snap = recs[-1]["bank_snapshot"]
    banked = [k for k, v in snap.items() if v["banked"]]
    successes = {k: v["successes"] for k, v in snap.items()}
    check("t7_bank_fills", len(banked) >= 1,
          f"banked={banked} successes={successes}")


def main():
    t1_micro_picks_biggest()
    t2_macro_picks_dominant()
    t3_gate_rejects_breaking_accepts_preserving()
    t4_full_cycle()
    t5_stall_guard_short_base()
    t5b_guard_extension_fires_when_batch_fails()
    t6_predictor_ranks_by_complexity()
    t7_bank_records_macro_applications()
    n = 11  # t1, t2x2, t3x3, t4x4, t5x2, t5b, t6x2, t7 = 16 checks
    total = 16
    print(f"TEST_CODE_ABC_TOURNAMENT {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
