#!/usr/bin/env python3
"""test_phys_loop_v2: tests for the physics shipped loop v2
(phys_loop_v2.py). Run: PYTHONHASHSEED=0 python3 test_phys_loop_v2.py.
Prints PASS/FAIL per test and a summary. Exit code 0 iff all pass.

What is proved here (acceptance a/b/c/d + the latitude fix):
  (a) crunch_v2 banks a short combo (constructed case: real round-1
      micro variants, seed 11 — the best verifying short combo is
      banked), AND the honest negative: v1's crunch on the real
      round-1 champion's long prefix still fails (fire_rate 0.0);
  (b) recordings/round counted and LOWER than v1 (counted: v2 makes
      2 record() calls per round max vs v1's ~25.7);
  (c) rescaled bounty exceeds avg_cost for a gate-passer
      (constructed case: champion-only recording; plus the real
      run's end-state market);
  (d) the GATE is unchanged (phys_score still exactly 1.0 for
      gate-passers; sequences that failed before still fail:
      ENGINE_P_SEED_BASE and a bankable short combo);
  (e) the latitude fix: macro_phase_v2 evaluates ABC lean
      candidates (drop-one variants), so a lean champ exists and
      is a real simplification, not the fat pad;
  plus a 2-round loop run per seed (bank fills, lean profits
  positive, bank uninstalled afterwards).
"""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from moves import MACROS
from phys_abc_tournament import (ENGINE_P_SEED_BASE, phys_base_for_seed,
                                 phys_complexity_vector)
from phys_loop import crunch_phys_micro_champ, micro_phase
from phys_loop_v2 import (CountingMarket, crunch_v2, evaluate_phys_mp_v2,
                          macro_phase_v2, micro_phase_v2, phys_bounty_v2,
                          restore_vocab, run_phys_loop_v2)
from phys_marketplace import PhysMarketplace
from run_engine_p import DiversePhysBank, build_phys7, evaluate_phys

FAILURES = []
N_CHECKS = [0]


def check(name, cond, detail=""):
    N_CHECKS[0] += 1
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


PROBES, EXPECTED = build_phys7()
CHAMP11 = phys_base_for_seed(11, PROBES, EXPECTED)
CHAMP22 = phys_base_for_seed(22, PROBES, EXPECTED)

# Brute-force bankable length-3 combos (standard bar). The round-1
# seed-11 crunch target is the highest-punch one among the windows
# its variants contain.
BANKABLE_3 = {
    ("FACTOR", "COLLECT", "ADD_CANCEL"),
    ("ADD_CANCEL", "EXPAND_POW", "FACTOR"),
    ("ADD_CANCEL", "FACTOR", "COLLECT"),
}


# ------------------------------------------------- t1: rescaled bounty + read-only eval


def t1_rescaled_bounty_and_read_only_eval():
    """evaluate_phys_mp_v2 prices the RESCALED bounty (per-probe
    1.75..3.5 + 0.5 improving, max 4.0), keeps the tournament bounty
    (1.0/1.5) alongside for comparison, profit == bounty - avg_cost,
    and does NOT record (market.usage stays empty — the Fix 2
    record=False path)."""
    m = CountingMarket()
    v = evaluate_phys_mp_v2(CHAMP11, PROBES, EXPECTED, m,
                            base_size=0, phase="micro")
    check("t1_rescaled_bounty_is_per_probe_plus_bonus",
          v["phys_bounty"] == 3.5 and v["bounty"] == 4.0
          and v["tournament_bounty"] == 1.5,
          f"phys_bounty={v['phys_bounty']} rescaled={v['bounty']} "
          f"tournament={v['tournament_bounty']}")
    check("t1_profit_is_bounty_minus_avg_cost",
          abs(v["profit"] - (v["bounty"] - v["avg_cost"])) < 1e-12,
          f"bounty={v['bounty']} avg_cost={v['avg_cost']:.2f} "
          f"profit={v['profit']:.2f}")
    check("t1_eval_does_not_record",
          m.record_calls == 0 and m.recorded_items == 0
          and dict(m.usage) == {},
          f"record_calls={m.record_calls} usage={dict(m.usage)}")
    # A non-improving gate-passer gets no +0.5: base_size huge.
    v2 = evaluate_phys_mp_v2(CHAMP11, PROBES, EXPECTED, m,
                             base_size=10 ** 9, phase="micro")
    check("t1_no_improves_no_bonus",
          v2["bounty"] == 3.5 and v2["tournament_bounty"] == 1.0,
          f"bounty={v2['bounty']} tournament={v2['tournament_bounty']}")
    # A gate-failer gets bounty 0.0 under both scales.
    v3 = evaluate_phys_mp_v2(ENGINE_P_SEED_BASE, PROBES, EXPECTED, m,
                             base_size=0, phase="micro")
    check("t1_gate_failer_bounty_zero",
          v3["bounty"] == 0.0 and v3["tournament_bounty"] == 0.0
          and not v3["gate"],
          f"gate={v3['gate']} bounty={v3['bounty']}")
    check("t1_bounty_v2_helper",
          phys_bounty_v2(False, True, 3.5) == 0.0
          and phys_bounty_v2(True, False, 3.25) == 3.25
          and phys_bounty_v2(True, True, 3.25) == 3.75,
          "helper matches the rule")


# ------------------------------------------------- t2: (a) crunch banks a short combo


def t2_crunch_banks_short_combo():
    """Constructed case: real round-1 micro variants (seed 11,
    same rng stream as the v1 loop). crunch_v2 banks the best
    verifying short combo — ('FACTOR','COLLECT','ADD_CANCEL'),
    punch 2.571 — and the bank grows 0 -> 1. A second crunch banks
    a DIFFERENT combo (it walks past the known one), never the same
    one twice. Negative control: v1's crunch on the real round-1
    champion's long prefix still fails (fire_rate 0.0) — the v1
    mechanism, not the verification bar, was the blocker."""
    m = CountingMarket()
    variants, champ = micro_phase_v2(CHAMP11, PROBES, EXPECTED,
                                     random.Random(11), 1, m)
    bank = DiversePhysBank(cap=8, prefix="PHYS")
    bank.probes = PROBES
    try:
        rec = crunch_v2(variants, champ, PROBES, bank, 1)
        check("t2_crunch_banks_short_combo",
              rec["name"] == "PHYS1" and len(bank.entries) == 1,
              f"crunch={rec} bank={sorted(bank.entries)}")
        check("t2_banked_combo_is_a_brute_force_winner",
              tuple(rec["expansion"]) in BANKABLE_3
              and tuple(rec["expansion"]) ==
              ("FACTOR", "COLLECT", "ADD_CANCEL"),
              f"PHYS1={bank.entries.get('PHYS1')}")
        check("t2_crunch_tried_short_combos",
              rec["tried"] > 100 and rec["verifying"] >= 1,
              f"tried={rec['tried']} verifying={rec['verifying']}")
        check("t2_champ_long_prefix_still_fails",
              rec["champ_long_prefix"]["fire_rate"] == 0.0,
              f"long prefix={rec['champ_long_prefix']}")
        rec2 = crunch_v2(variants, champ, PROBES, bank, 1)
        check("t2_second_crunch_banks_a_different_combo",
              rec2["name"] == "PHYS2" and len(bank.entries) == 2
              and bank.entries["PHYS2"]["combo"] !=
              bank.entries["PHYS1"]["combo"],
              f"second crunch={rec2} bank={sorted(bank.entries)}")
        # FIX 1b: with PHYS names banked, generate_batch must not
        # raise (the v1-latent VOCAB crash) — run several batches.
        import mutation as _mut
        from mutation import generate_batch as _gb
        ok = True
        try:
            for s in range(20):
                _gb(CHAMP11, ("FACTOR", "DISTRIBUTE", "COMBINE_POW"),
                    random.Random(5000 + s), 12, "base")
        except ValueError:
            ok = False
        check("t2_batches_work_with_banked_names_registered", ok,
              "20 generate_batch calls after banking PHYS1/PHYS2")
        check("t2_banked_names_registered_in_vocab",
              "PHYS1" in _mut.VOCAB and "PHYS2" in _mut.VOCAB,
              "mutation.VOCAB carries the banked names")
    finally:
        bank.uninstall()
        restore_vocab()
    import mutation as _mut2
    check("t2_vocab_restored_after_uninstall",
          "PHYS1" not in _mut2.VOCAB and "PHYS2" not in _mut2.VOCAB,
          "mutation.VOCAB back to import-time value")
    # Negative control, v1 crunch on the same real champion.
    m1 = PhysMarketplace()
    _, champ1 = micro_phase(CHAMP11, PROBES, EXPECTED,
                            random.Random(11), 1, m1)
    bank2 = DiversePhysBank(cap=8, prefix="PHYS")
    bank2.probes = PROBES
    try:
        rec3 = crunch_phys_micro_champ(champ1, PROBES, bank2, 1)
        check("t2_v1_crunch_on_real_champ_still_fails",
              rec3["name"] is None and rec3["fire_rate"] == 0.0
              and len(bank2.entries) == 0,
              f"v1 crunch={rec3}")
    finally:
        bank2.uninstall()


# ------------------------------------------------- t3: (b) recordings counted, lower than v1


def t3_recordings_counted_and_lower_than_v1():
    """2-round v2 runs (seeds 11, 22): exactly 2 record() calls per
    round max (micro champ + macro champ; fewer on fat-pad rounds),
    vs v1's 2-round count of 54 calls per seed (16+13 round 1,
    12+13 round 2). Item-uses likewise collapse (v1 ~700/2 rounds
    vs v2 ~25)."""
    # v1 2-round recording count, recomputed from its own phases:
    # round 1: 16 micro + 13 macro (stock only, empty bank);
    # round 2: 12 micro + 13 macro. No banked macros in v1.
    v1_calls_2rounds = (16 + 13) + (12 + 13)
    for seed, base in ((11, CHAMP11), (22, CHAMP22)):
        run = run_phys_loop_v2(seed, PROBES, EXPECTED, rounds=2)
        s = run["summary"]
        check(f"t3_seed{seed}_record_calls_le_4",
              s["record_calls_total"] <= 4,
              f"record_calls={s['record_calls_total']} "
              f"(v1 2-round={v1_calls_2rounds})")
        check(f"t3_seed{seed}_record_calls_lower_than_v1",
              s["record_calls_total"] < v1_calls_2rounds,
              f"v2={s['record_calls_total']} v1={v1_calls_2rounds}")
        check(f"t3_seed{seed}_recorded_items_collapse",
              s["recorded_items_total"] < 100,
              f"recorded_items={s['recorded_items_total']}")
        per_round = [r["record_calls_this_round"] for r in run["rounds"]]
        check(f"t3_seed{seed}_at_most_2_calls_per_round",
              all(c <= 2 for c in per_round),
              f"per-round calls={per_round}")
    leaked = [n for n in MACROS if n.startswith("PHYS")]
    check("t3_bank_uninstalled_no_leak", leaked == [],
          f"leaked PHYS names in MACROS: {leaked}")


# ------------------------------------------------- t4: (c) rescaled bounty exceeds avg_cost


def t4_rescaled_bounty_exceeds_avg_cost():
    """Constructed case: a market that has recorded ONLY champions
    (3x each seed champion — 6 champion-recordings, half a v2 run's
    worth of adoption) still prices a gate-passer's items cheap
    enough that the rescaled bounty (3.5) exceeds avg_cost and the
    profit is positive — while the OLD tournament bounty (1.5 max)
    would already be under water at that avg_cost. Plus the real
    check: after a full 6-round v2 run, the end-state market still
    leaves every round's champs with bounty > avg_cost."""
    m = CountingMarket()
    for _ in range(3):
        m.record(CHAMP11)
        m.record(CHAMP22)
    v = evaluate_phys_mp_v2(CHAMP11, PROBES, EXPECTED, m,
                            base_size=0, phase="micro")
    check("t4_rescaled_bounty_exceeds_avg_cost",
          v["bounty"] > v["avg_cost"] and v["profit"] > 0,
          f"rescaled bounty={v['bounty']} avg_cost={v['avg_cost']:.2f} "
          f"profit={v['profit']:.2f} after {m.record_calls} "
          f"champion-recordings")
    check("t4_old_bounty_would_be_under_water",
          v["tournament_bounty"] < v["avg_cost"],
          f"tournament bounty={v['tournament_bounty']} vs "
          f"avg_cost={v['avg_cost']:.2f} (why Fix 3 is needed even "
          f"with Fix 2)")
    # Real-run check: every round's micro champ in a full v2 run.
    for seed in (11, 22):
        run = run_phys_loop_v2(seed, PROBES, EXPECTED, rounds=6)
        bad = [(r["round"], r["micro"]["champ_bounty"],
                r["micro"]["champ_avg_cost"])
               for r in run["rounds"]
               if r["micro"]["champ"] is not None
               and not (r["micro"]["champ_bounty"] >
                        r["micro"]["champ_avg_cost"])]
        check(f"t4_seed{seed}_all_round_champs_bounty_gt_cost",
              bad == [],
              f"rounds where bounty<=avg_cost: {bad}")


# ------------------------------------------------- t5: (d) gate unchanged


def t5_gate_unchanged():
    """The gate is identical: every gate-passer still has phys_score
    exactly 1.0 (v2 eval, both seed champs and a full run's
    champs); ENGINE_P_SEED_BASE still fails; a bankable short combo
    still fails the gate (it banks by verification, not by gating);
    and v2's gate boolean matches evaluate_phys's gate on a sample
    of sequences (the same function — no second gate exists)."""
    m = CountingMarket()
    for base, name in ((CHAMP11, "CHAMP11"), (CHAMP22, "CHAMP22")):
        v = evaluate_phys_mp_v2(base, PROBES, EXPECTED, m,
                                base_size=0, phase="micro")
        check(f"t5_{name}_gate_passer_phys_score_is_1.0",
              v["gate"] and v["phys_score"] == 1.0,
              f"gate={v['gate']} phys_score={v['phys_score']}")
    v = evaluate_phys_mp_v2(ENGINE_P_SEED_BASE, PROBES, EXPECTED, m,
                            base_size=0, phase="micro")
    check("t5_engine_p_seed_base_still_fails_gate",
          not v["gate"] and v["phys_score"] < 1.0,
          f"gate={v['gate']} phys_score={v['phys_score']}")
    combo = ("FACTOR", "COLLECT", "ADD_CANCEL")
    v = evaluate_phys_mp_v2(combo, PROBES, EXPECTED, m,
                            base_size=0, phase="micro")
    check("t5_bankable_combo_still_fails_gate",
          not v["gate"] and abs(v["phys_score"] - 0.306) < 0.01,
          f"gate={v['gate']} phys_score={v['phys_score']} "
          f"(banks by verify_combo, not by the gate)")
    # Gate booleans agree with evaluate_phys on a sample.
    sample = [CHAMP11, CHAMP22, ENGINE_P_SEED_BASE, combo,
              ("EXPAND_POW", "FACTOR", "ADD_CANCEL"),
              ("MACRO6",), ("MACRO8", "MACRO7")]
    agree = all(
        evaluate_phys_mp_v2(s, PROBES, EXPECTED, m,
                            base_size=0, phase="micro")["gate"]
        == evaluate_phys(tuple(s), PROBES, EXPECTED)["gate"]
        for s in sample)
    check("t5_v2_gate_matches_evaluate_phys_gate", agree,
          f"sample={len(sample)} sequences")


# ------------------------------------------------- t6: (e) macro phase leans for real


def t6_macro_phase_leans():
    """macro_phase_v2 evaluates the ABC lean candidates (drop-one
    variants of the fat champ) plus the v1 single macros. With an
    empty bank the drop-one variants are present, at least one
    passes the gate, and the lean champ is a drop-one (a real
    simplification), not the fat pad and not a single macro (which
    never pass alone). With one banked entry the banked single is
    evaluated too."""
    fat_vec = phys_complexity_vector(CHAMP11, PROBES, EXPECTED)
    m = CountingMarket()
    bank = DiversePhysBank(cap=8, prefix="PHYS")
    bank.probes = PROBES
    try:
        variants, champ, pareto, kinds = macro_phase_v2(
            PROBES, EXPECTED, bank, m, CHAMP11, fat_vec)
        seqs = {tuple(v["seq"]) for v in variants}
        drops = {tuple(CHAMP11[:i] + CHAMP11[i + 1:])
                 for i in range(len(CHAMP11))}
        check("t6_drop_one_variants_evaluated",
              len(seqs & drops) >= 2,
              f"drop-one evaluated={len(seqs & drops)}")
        check("t6_lean_champ_exists_and_passes_gate",
              champ is not None and champ["gate"]
              and champ["phys_score"] == 1.0,
              f"champ={champ['seq'] if champ else None}")
        check("t6_lean_champ_is_a_real_simplification",
              champ is not None
              and kinds.get(tuple(champ["seq"])) == "abc-drop-one",
              f"kind={kinds.get(tuple(champ['seq'])) if champ else None}")
        check("t6_lean_champ_profit_positive",
              champ is not None and champ["profit"] > 0,
              f"profit={champ['profit']:.2f} "
              f"bounty={champ['bounty']} "
              f"avg_cost={champ['avg_cost']:.2f}")
        check("t6_stock_singles_still_evaluated",
              all((n,) in seqs for n in
                  ("MACRO2", "MACRO3", "MACRO14",)),
              "stock singles still in the macro set")
    finally:
        bank.uninstall()
    bank2 = DiversePhysBank(cap=8, prefix="PHYS")
    bank2.probes = PROBES
    try:
        name, why = bank2.add(("EXPAND_POW", "FACTOR", "ADD_CANCEL"),
                              1.71, 0.57, 0)
        assert name == "PHYS1", f"t6: bank.add -> {name} ({why})"
        m2 = CountingMarket()
        variants, champ, pareto, kinds = macro_phase_v2(
            PROBES, EXPECTED, bank2, m2, CHAMP11, fat_vec)
        seqs = {tuple(v["seq"]) for v in variants}
        check("t6_banked_single_is_evaluated",
              ("PHYS1",) in seqs,
              f"PHYS1 evaluated={('PHYS1',) in seqs}")
    finally:
        bank2.uninstall()


# ------------------------------------------------- t7: full loop run


def t7_loop_run_2_rounds():
    """2-round v2 runs (seeds 11, 22): the bank FILLS (was 0 in v1),
    every lean champ passes the gate with a positive profit, the
    market moved only via champion recordings, and the bank is
    uninstalled afterwards (no PHYS* names leak)."""
    for seed, base in ((11, CHAMP11), (22, CHAMP22)):
        run = run_phys_loop_v2(seed, PROBES, EXPECTED, rounds=2)
        s = run["summary"]
        check(f"t7_loop_seed{seed}_bank_fills",
              s["bank_size"] >= 1,
              f"bank={sorted(s['banked'])} size={s['bank_size']} "
              f"(v1: 0)")
        check(f"t7_loop_seed{seed}_lean_gate",
              s["lean_gate_pass"] == "2/2",
              f"lean_gate={s['lean_gate_pass']} (v1: 0/12)")
        check(f"t7_loop_seed{seed}_mean_lean_profit_positive",
              s["mean_lean_profit"] is not None
              and s["mean_lean_profit"] > 0,
              f"mean_lean_profit={s['mean_lean_profit']} "
              f"(v1: None)")
        check(f"t7_loop_seed{seed}_mean_micro_profit_positive",
              s["mean_micro_champ_profit"] is not None
              and s["mean_micro_champ_profit"] > 0,
              f"mean_micro_profit={s['mean_micro_champ_profit']} "
              f"(v1: -7.785)")
        champs_ok = all(
            (r["micro"]["champ"] is None
             or r["micro"]["champ_phys_score"] == 1.0)
            and (r["macro"]["champ"] is None
                 or r["macro"]["champ_phys_score"] == 1.0)
            for r in run["rounds"])
        check(f"t7_loop_seed{seed}_champs_pass_gate",
              champs_ok and len(run["rounds"]) == 2,
              f"rounds={len(run['rounds'])}")
        print(f"  seed {seed}: bank={sorted(s['banked'])} "
              f"lean_gate={s['lean_gate_pass']} "
              f"lean_kinds={s['lean_champ_kinds']} "
              f"mean_lean_profit={s['mean_lean_profit']} "
              f"gate={s['gate_pass_rate_all_evals']} "
              f"advance={s['advance_counts']} "
              f"rec_calls={s['record_calls_total']}")
    leaked = [n for n in MACROS if n.startswith("PHYS")]
    check("t7_bank_uninstalled_no_leak", leaked == [],
          f"leaked PHYS names in MACROS: {leaked}")


def main():
    t1_rescaled_bounty_and_read_only_eval()
    t2_crunch_banks_short_combo()
    t3_recordings_counted_and_lower_than_v1()
    t4_rescaled_bounty_exceeds_avg_cost()
    t5_gate_unchanged()
    t6_macro_phase_leans()
    t7_loop_run_2_rounds()
    total = N_CHECKS[0]
    print(f"TEST_PHYS_LOOP_V2 {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
