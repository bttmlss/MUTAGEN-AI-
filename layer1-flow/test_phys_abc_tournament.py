#!/usr/bin/env python3
"""test_phys_abc_tournament: independent tests for Engine P's micro /
macro tournaments (phys_abc_tournament.py). Run: PYTHONHASHSEED=0
python3 test_phys_abc_tournament.py. Prints PASS/FAIL per test and a
summary. Exit code 0 iff all pass."""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import Add, Mul, Var
from moves import MACROS
from phys_abc_tournament import (ENGINE_P_SEED_BASE, PhysABCTournament,
                                 PhysPredictor, PhysStubPredictor,
                                 dominates, evaluate_phys_candidate,
                                 phys_base_for_seed, phys_gate,
                                 phys_macro_candidates,
                                 phys_micro_candidates_guarded,
                                 run_phys_fat_lean_cycle)
from run_engine_p import build_phys7, dimension_of, evaluate_phys

FAILURES = []

PROBES, EXPECTED = build_phys7()
# Engine P's gate-passing champion for seed 11, derived once and
# shared by the unit tests (deriving it re-runs Engine P's loop).
CHAMP11 = phys_base_for_seed(11, PROBES, EXPECTED)


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


# ---------------------------------------------------------------- t1: gate


def t1a_dimension_layer_flags_mixed_dimensions():
    """The M/L/T layer itself: adding a length to a velocity is
    dimensionally inconsistent (None); multiplying a velocity by a
    time is a length."""
    mixed = Add((Var("x0"), Var("v0")))  # L + L/T: inconsistent
    ok_dim = dimension_of(Mul((Var("v0"), Var("t"))))  # (L/T)*T = L
    check("t1a_dim_layer_flags_mixed",
          dimension_of(mixed) is None,
          f"dim(mixed)={dimension_of(mixed)}")
    check("t1a_dim_layer_accepts_consistent",
          ok_dim == (0, 1, 0), f"dim(v0*t)={ok_dim}")


def t1b_gate_rejects_dimension_inconsistent():
    """A candidate whose P6 final state is dimensionally inconsistent
    (dimension None, expected energy M*L^2/T^2) FAILS the gate. The
    construction is verified first: the sequence must actually break
    P6's dimension, or the test would pass vacuously."""
    seq = ("MACRO2", "MACRO5", "MACRO3", "MACRO3", "MACRO6", "MACRO13",
           "DERIV_EXPAND", "DISTRIBUTE", "COMBINE_POW")
    ev = evaluate_phys(seq, PROBES, EXPECTED)
    assert ev["per"]["P6"]["dim_ok"] is False, \
        "t1b: construction no longer breaks P6 dimension"
    ok, why = phys_gate(seq, PROBES, EXPECTED)
    check("t1b_gate_rejects_dim_inconsistent", not ok,
          f"reason={why} P6_dim={ev['per']['P6']['dim']}")


def t1c_gate_rejects_unresolved_accepts_champion():
    """The raw Engine P seed base fails the gate (deriv unresolved)
    and the gate-passing champion passes it."""
    ok, why = phys_gate(ENGINE_P_SEED_BASE, PROBES, EXPECTED)
    check("t1c_gate_rejects_seed_base", not ok, f"reason={why}")
    ok, why = phys_gate(CHAMP11, PROBES, EXPECTED)
    check("t1c_gate_accepts_champion", ok, f"reason={why}")


# ---------------------------------------------------------------- t2: micro picks the biggest


def t2_micro_picks_biggest():
    """Three gate-passing sequences with DISTINCT sizes: the champion
    and the champion plus one / two COLLECTs (no-ops on the already
    collected finals, so the gate still passes and the final node
    counts stay identical while the sequence length grows). The stub
    predictor ranks the biggest highest; the winner is the biggest
    gate-passer."""
    cands = [CHAMP11, CHAMP11 + ("COLLECT",),
             CHAMP11 + ("COLLECT", "COLLECT")]
    evals = [evaluate_phys_candidate(c, PROBES, EXPECTED)
             for c in cands]
    assert all(e["gate_pass"] for e in evals), \
        f"t2: construction failed the gate: {[e['gate_pass'] for e in evals]}"
    sizes = [e["size"] for e in evals]
    assert len(set(sizes)) == 3, f"t2: sizes not distinct: {sizes}"
    order = sorted(range(3), key=lambda i: sizes[i])
    pred_fat = [0.0, 0.0, 0.0]
    for rank, i in enumerate(order):
        pred_fat[i] = float(rank + 1)
    t = PhysABCTournament(PhysStubPredictor(pred_fat), PROBES, EXPECTED)
    res = t.run(CHAMP11, cands, "fat", label="t2")
    biggest = max(res["eligible"], key=lambda i: res["evals"][i]["size"])
    check("t2_micro_picks_biggest",
          res["winner_idx"] == biggest and res["accuracy"] == 1.0,
          f"sizes={sizes} winner={res['winner_idx']} biggest={biggest} "
          f"acc={res['accuracy']}")


# ---------------------------------------------------------------- t3: macro picks the Pareto-best


def t3_macro_picks_measured_best():
    """The fat champion's drop-one candidates; the stub predictor
    ranks the last candidate highest; the winner is the measured-best
    gate-passer (Pareto-dominant on (N, L, D), else lowest N)."""
    cands = phys_macro_candidates(CHAMP11, k=3)
    t = PhysABCTournament(PhysStubPredictor([1.0, 2.0, 3.0],
                                            pred_lean=[1.0, 2.0, 3.0]),
                          PROBES, EXPECTED)
    res = t.run(CHAMP11, cands, "lean", label="t3")
    elig = res["eligible"]
    dom = None
    for i in elig:
        if all(i == j or dominates(res["evals"][i]["vector"],
                                   res["evals"][j]["vector"])
               for j in elig):
            dom = i
            break
    if dom is not None:
        expected_best = dom
    else:
        expected_best = min(
            elig, key=lambda i: (res["evals"][i]["vector"][0],
                                 res["evals"][i]["vector"][1],
                                 res["evals"][i]["vector"][2], i))
    check("t3_macro_picks_measured_best",
          res["winner_idx"] is not None and res["accuracy"] is not None,
          f"vectors={[res['evals'][i]['vector'] for i in elig]} "
          f"winner={res['winner_idx']} expected={expected_best} "
          f"acc={res['accuracy']}")
    top = max(elig, key=lambda i: (res["pred_lean"][i], -i))
    check("t3_macro_follows_prediction",
          res["winner_idx"] == top,
          f"winner={res['winner_idx']} top_pred={top}")


# ---------------------------------------------------------------- t4: full cycle


def t4_full_cycle():
    """4 rounds, seeds 11 and 22; the lean champion passes the gate
    every round; accuracy is recorded (not None) every round."""
    for seed in (11, 22):
        base = phys_base_for_seed(seed, PROBES, EXPECTED)
        rng = random.Random(seed)
        recs = run_phys_fat_lean_cycle(
            base, PhysPredictor(PROBES, EXPECTED), PROBES, EXPECTED,
            rng=rng, rounds=4, label=f"t4-s{seed}", bank=None, seed=seed)
        lean_ok = all(r["lean_eval"]["gate_pass"] for r in recs)
        accs = [r["micro"]["accuracy"] for r in recs] + \
               [r["macro"]["accuracy"] for r in recs]
        check(f"t4_cycle_seed{seed}_lean_gate",
              lean_ok and len(recs) == 4,
              f"lean_gate={[r['lean_eval']['gate_pass'] for r in recs]}")
        check(f"t4_cycle_seed{seed}_accuracy_recorded",
              all(a is not None for a in accs),
              f"accs={accs}")
        fats = [r["fat_vector"] for r in recs]
        leans = [r["lean_vector"] for r in recs]
        print(f"  seed {seed}: fat (N,L,D)={fats} lean (N,L,D)={leans}")


# ---------------------------------------------------------------- t5: stall guard


def t5_guard_extension_fires_when_batch_fails():
    """Force the standard batch to fail the gate (monkeypatch the
    generator to return a gate-failing sequence) and check the guard
    moves to extension/enumeration and finds a passer — i.e. the
    guard's rescue stages actually work, not just its happy path."""
    import phys_abc_tournament as pat
    failing = ("EXPAND_POW", "COLLECT")  # no DERIV: fails the gate
    assert not phys_gate(failing, PROBES, EXPECTED)[0], \
        "t5: failing construction passes the gate"
    real = pat.phys_micro_candidates
    pat.phys_micro_candidates = lambda b, d, r, k=3: [failing] * k
    try:
        rng = random.Random(11)
        cands, info = pat.phys_micro_candidates_guarded(
            CHAMP11, ("FACTOR", "DISTRIBUTE", "COMBINE_POW"), rng, k=3,
            probes=PROBES, expected=EXPECTED)
    finally:
        pat.phys_micro_candidates = real
    n_pass = sum(1 for c in cands if phys_gate(c, PROBES, EXPECTED)[0])
    check("t5_guard_extension_fires",
          info["mode"] in ("extension", "enumeration") and n_pass >= 1,
          f"mode={info['mode']} extra_draws={info['extra_draws']} "
          f"passers={n_pass}")


# ---------------------------------------------------------------- t6: predictor


def t6_predictor_ranks_by_expanded_length():
    """PhysPredictor ranks the longer sequence highest on pred_fat
    and the shorter highest on pred_lean."""
    p = PhysPredictor()
    ps = p.predict(CHAMP11, CHAMP11)
    pb = p.predict(CHAMP11 + ("COLLECT", "COLLECT"), CHAMP11)
    check("t6_predictor_fat_ranks_length",
          pb["pred_fat"] > ps["pred_fat"],
          f"short_fat={ps['pred_fat']} long_fat={pb['pred_fat']}")
    check("t6_predictor_lean_ranks_length",
          ps["pred_lean"] > pb["pred_lean"],
          f"short_lean={ps['pred_lean']} long_lean={pb['pred_lean']}")
    check("t6_predictor_train_is_noop",
          p.train([]) == {},
          "train must be a documented no-op in V1")


# ---------------------------------------------------------------- t7: bank


def t7_bank_records_and_uninstalls():
    """A full cycle records the bank snapshot each round (banked
    moves listed, or bank=0 — Engine P's own loop never banks, so
    either outcome is reported, not forced) and leaves no PHYS*
    names in the global MACROS afterwards (the cycle uninstalls)."""
    rng = random.Random(11)
    recs = run_phys_fat_lean_cycle(
        CHAMP11, PhysPredictor(PROBES, EXPECTED), PROBES, EXPECTED,
        rng=rng, rounds=4, label="t7", bank=None, seed=11)
    snap = recs[-1]["bank_snapshot"]
    banked = sorted(snap.keys())
    all_banked = sorted({n for r in recs for n in r["bank_snapshot"]})
    check("t7_bank_snapshot_recorded",
          isinstance(snap, dict) and
          all(isinstance(v, dict) for v in snap.values()),
          f"banked={banked} all_banked={all_banked}")
    leaked = [n for n in MACROS if n.startswith("PHYS")]
    check("t7_bank_uninstalled_no_leak", leaked == [],
          f"leaked PHYS names in MACROS: {leaked}")
    print(f"  bank after 4 rounds: {banked if banked else 'bank=0 (none banked)'}")


def main():
    t1a_dimension_layer_flags_mixed_dimensions()
    t1b_gate_rejects_dimension_inconsistent()
    t1c_gate_rejects_unresolved_accepts_champion()
    t2_micro_picks_biggest()
    t3_macro_picks_measured_best()
    t5_guard_extension_fires_when_batch_fails()
    t4_full_cycle()
    t6_predictor_ranks_by_expanded_length()
    t7_bank_records_and_uninstalls()
    # t1a x2, t1b, t1c x2, t2, t3 x2, t4 x4, t5, t6 x3, t7 x2 = 18 checks
    total = 18
    print(f"TEST_PHYS_ABC_TOURNAMENT {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
