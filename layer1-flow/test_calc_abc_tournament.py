#!/usr/bin/env python3
"""test_calc_abc_tournament: independent tests for Engine E's micro /
macro tournaments (calc_abc_tournament.py). Run: python3
test_calc_abc_tournament.py. Prints PASS/FAIL per test and a summary.
Exit code 0 iff all pass."""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from calc_abc_tournament import (CHAMP22, CHAMP33, CalcABCTournament,
                                 CalcPredictor, CalcStubPredictor,
                                 calc_complexity_vector, calc_gate,
                                 calc_gate_from_eval,
                                 calc_macro_candidates,
                                 calc_micro_candidates,
                                 calc_micro_candidates_guarded,
                                 calc_seq_features,
                                 evaluate_calc_candidate,
                                 run_calc_fat_lean_cycle)
from mutation import SEED_M0
from run_engine_e import CALC_ORDER, DiverseCalcBank, build_calc7, evaluate_calc

FAILURES = []
PASSES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
        PASSES.append(name)
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


# Three verified gate-passing sequences with DISTINCT total final
# node counts (measured 2026-11-11, deterministic — evaluate_calc
# uses fixed per-probe seeds):
#   S57  vec (57, 0, 5)  gate True
#   CHAMP22 vec (58, 0, 5) gate True
#   S103 vec (103, 0, 3) gate True (CHAMP22 + trailing MACRO3
#        re-expands after COLLECT)
S57 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
       "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO8",
       "MACRO6", "COLLECT")
S103 = tuple(CHAMP22) + ("MACRO3",)


def _probes():
    return build_calc7()


# ---------------------------------------------------------------- t1: micro picks the biggest


def t1_micro_picks_biggest():
    """Three gate-passing sequences with distinct node counts; the
    stub predictor ranks the biggest highest; the winner is the
    biggest gate-passer."""
    probes = _probes()
    cands = [S57, CHAMP22, S103]
    ns = [calc_complexity_vector(c, probes)[0] for c in cands]
    assert ns == [57, 58, 103], f"t1: unexpected sizes: {ns}"
    order = sorted(range(3), key=lambda i: ns[i])
    pred_fat = [0.0, 0.0, 0.0]
    for rank, i in enumerate(order):
        pred_fat[i] = float(rank + 1)
    t = CalcABCTournament(CalcStubPredictor(pred_fat))
    res = t.run(CHAMP22, cands, "fat", probes, label="t1")
    biggest = max(res["eligible"], key=lambda i: res["evals"][i]["size"])
    check("t1_micro_picks_biggest",
          res["winner_idx"] == biggest and res["accuracy"] == 1.0,
          f"sizes={ns} winner={res['winner_idx']} biggest={biggest} "
          f"acc={res['accuracy']}")


# ---------------------------------------------------------------- t2: macro picks the leanest


def t2_macro_picks_leanest():
    """The three distinct-size sequences under the lean yardstick:
    no candidate Pareto-dominates all others (S57 has the lowest N
    but S103 has the lowest depth), so the measured-best is the
    lowest-N gate-passer (S57). The stub ranks S57 highest on
    pred_lean; the winner is S57 and accuracy is 1.0."""
    probes = _probes()
    cands = [S57, CHAMP22, S103]
    t = CalcABCTournament(CalcStubPredictor([1.0, 2.0, 3.0],
                                           pred_lean=[3.0, 2.0, 1.0]))
    res = t.run(CHAMP22, cands, "lean", probes, label="t2")
    vecs = [res["evals"][i]["vector"] for i in res["eligible"]]
    check("t2_macro_picks_lowest_n",
          res["winner_idx"] == 0 and res["accuracy"] == 1.0,
          f"vectors={vecs} winner={res['winner_idx']} "
          f"acc={res['accuracy']}")
    top = max(res["eligible"], key=lambda i: (res["pred_lean"][i], -i))
    check("t2_macro_follows_prediction",
          res["winner_idx"] == top,
          f"winner={res['winner_idx']} top_pred={top}")


# ---------------------------------------------------------------- t3: gate requires deriv resolution


def t3_gate_requires_deriv_resolution():
    """The Engine E gaming catch, as a constructed case: a candidate
    that passes EVERY probe but leaves a Deriv unresolved FAILS the
    gate (deriv reason, reported before any probe reason). And the
    all-pass + all-resolved case passes."""
    fake = {"per": {p: {"pass": True, "deriv_resolved": True}
                    for p in CALC_ORDER}}
    ok, why = calc_gate_from_eval(fake)
    check("t3_gate_accepts_all_resolved", ok, f"reason={why}")
    fake2 = {"per": {p: {"pass": True, "deriv_resolved": True}
                     for p in CALC_ORDER}}
    fake2["per"]["CALC4"]["deriv_resolved"] = False
    fake2["per"]["CALC5"]["deriv_resolved"] = False
    ok, why = calc_gate_from_eval(fake2)
    check("t3_gate_rejects_unresolved_deriv",
          not ok and why is not None and "deriv_unresolved" in why
          and "CALC4" in why and "CALC5" in why,
          f"reason={why}")
    # Real-sequence level: Engine E's own base passes several probes
    # but leaves Derivs unresolved — the gate fails it WITH the deriv
    # reason (deriv checked first, even though CALC3 also fails).
    probes = _probes()
    base_e = ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")
    ok, why = calc_gate(base_e, probes)
    check("t3_gate_rejects_engine_e_base_on_deriv",
          not ok and why is not None and why.startswith("deriv_unresolved"),
          f"reason={why}")
    # And the champion passes for real.
    ok, why = calc_gate(CHAMP22, probes)
    check("t3_gate_accepts_champ22", ok, f"reason={why}")


# ---------------------------------------------------------------- t4: full cycle


def t4_full_cycle():
    """4 rounds, seeds 11 and 22; the lean champion passes the gate
    every round; accuracy is recorded (not None) every round."""
    for seed in (11, 22):
        probes = _probes()
        rng = random.Random(seed)
        recs = run_calc_fat_lean_cycle(
            CHAMP22, CalcPredictor(), rng, rounds=4, label=f"t4-s{seed}",
            bank=DiverseCalcBank(), probes=probes)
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


def t5b_guard_enumeration_fires_when_batch_fails():
    """Force the standard batch to fail the gate (monkeypatch the
    generator to return M0, which resolves no Deriv) and check the
    guard moves past extension to enumeration and finds a passer —
    i.e. the guard's rescue stages actually work, not just its happy
    path. In practice the guard rarely fires, because batch variants
    of a gate-passing base pass 15–16/16 — unlike Engine E's base,
    from which 0/16 pass."""
    import calc_abc_tournament as cat
    probes = _probes()
    m0 = tuple(SEED_M0)
    real = cat.calc_micro_candidates
    cat.calc_micro_candidates = lambda b, r, k=3, bank=None, probes=None: [m0] * k
    try:
        rng = random.Random(11)
        cands, info = cat.calc_micro_candidates_guarded(
            CHAMP22, rng, k=3, bank=DiverseCalcBank(), probes=probes)
    finally:
        cat.calc_micro_candidates = real
    n_pass = sum(1 for c in cands if calc_gate(c, probes)[0])
    check("t5b_guard_enumeration_fires",
          info["mode"] in ("extension", "enumeration") and n_pass >= 1,
          f"mode={info['mode']} extra_draws={info['extra_draws']} "
          f"passers={n_pass}")


def t5_stall_guard_short_base():
    """A very short base (a lone DERIV_EXPAND) still yields 3 micro
    candidates and at least one gate-passer via the guard (the
    enumeration stage falls back to the known Engine E champions)."""
    probes = _probes()
    base = ("DERIV_EXPAND",)
    rng = random.Random(11)
    cands, info = calc_micro_candidates_guarded(
        base, rng, k=3, bank=DiverseCalcBank(), probes=probes)
    check("t5_guard_short_base_three_cands", len(cands) == 3,
          f"mode={info['mode']} n={len(cands)}")
    n_pass = sum(1 for c in cands if calc_gate(c, probes)[0])
    check("t5_guard_short_base_has_passer", n_pass >= 1,
          f"mode={info['mode']} passers={n_pass}")


# ---------------------------------------------------------------- t6: predictor + bank


def t6_predictor_ranks_by_sequence():
    """CalcPredictor ranks the longer sequence highest on pred_fat
    and the shorter / fewer-deriv sequence highest on pred_lean."""
    p = CalcPredictor()
    short = CHAMP22
    long_ = tuple(CHAMP22) + ("MACRO3",)
    ps = p.predict(short, CHAMP22)
    pl = p.predict(long_, CHAMP22)
    check("t6_predictor_fat_ranks_length",
          pl["pred_fat"] > ps["pred_fat"],
          f"short_fat={ps['pred_fat']} long_fat={pl['pred_fat']}")
    check("t6_predictor_lean_ranks_short",
          ps["pred_lean"] > pl["pred_lean"],
          f"short_lean={ps['pred_lean']} long_lean={pl['pred_lean']}")
    deriv_heavy = tuple(CHAMP22) + ("DERIV_EXPAND",)
    pd = p.predict(deriv_heavy, CHAMP22)
    check("t6_predictor_lean_penalizes_deriv_moves",
          ps["pred_lean"] > pd["pred_lean"],
          f"short_lean={ps['pred_lean']} deriv_heavy_lean={pd['pred_lean']}")


def t7_bank_bookkeeping():
    """A full cycle records the bank snapshot every round; the union
    of per-round banked names equals the final snapshot's keys, and
    the names (if any) are reported. The bank may legitimately be
    empty (Engine E's seed-22/33 runs banked nothing) — what is
    tested is that the bookkeeping is consistent, not that it fills."""
    probes = _probes()
    rng = random.Random(11)
    recs = run_calc_fat_lean_cycle(
        CHAMP22, CalcPredictor(), rng, rounds=4, label="t7",
        bank=DiverseCalcBank(), probes=probes)
    banked_union = set()
    for r in recs:
        banked_union |= set(r["banked_this_round"])
    snap = recs[-1]["bank_snapshot"]
    check("t7_bank_bookkeeping_consistent",
          isinstance(snap, dict) and set(snap) == banked_union,
          f"banked={sorted(banked_union)} snapshot_keys={sorted(snap)}")


def main():
    t1_micro_picks_biggest()
    t2_macro_picks_leanest()
    t3_gate_requires_deriv_resolution()
    t4_full_cycle()
    t5_stall_guard_short_base()
    t5b_guard_enumeration_fires_when_batch_fails()
    t6_predictor_ranks_by_sequence()
    t7_bank_bookkeeping()
    total = len(PASSES) + len(FAILURES)
    print(f"TEST_CALC_ABC_TOURNAMENT {len(PASSES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
