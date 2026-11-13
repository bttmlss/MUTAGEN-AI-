#!/usr/bin/env python3
"""test_phys_loop: tests for the physics shipped loop (phys_loop.py).
Run: PYTHONHASHSEED=0 python3 test_phys_loop.py. Prints PASS/FAIL
per test and a summary. Exit code 0 iff all pass.

What is proved here (acceptance a/b/c/d/e):
  (a) micro ranks by HIGHEST profit (constructed case: COLLECT
      pre-inflated, so same-bounty candidates get distinct profits);
  (b) crunch banks a winner (constructed case: a short combo whose
      dense prefix verifies — bank size grows), AND the honest
      negative: a real round-1 micro champion's long prefix does
      NOT verify (fire_rate 0.0), so the real loop's bank stays 0;
  (c) macro evaluates stock + banked single macros;
  (d) eviction fires at cap 8 (constructed bank fill + a
      higher-punch newcomer);
  (e) a crossover of two gate-passing sequences can produce a
      gate-passing child (constructed case);
  plus a 2-round loop run per seed (gate discipline, market moves,
  bank uninstall leaves no PHYS* names behind).
"""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from moves import MACROS
from mutation import crossover
from phys_abc_tournament import (evaluate_phys_candidate,
                                 phys_base_for_seed, phys_complexity_vector,
                                 phys_gate)
from phys_loop import (BANK_CAP, PHYS_STOCK_MACROS, crunch_phys_micro_champ,
                       evaluate_phys_mp, macro_phase, micro_phase,
                       rank_profit, run_phys_loop)
from phys_marketplace import PhysMarketplace
from run_engine_p import DiversePhysBank, build_phys7, evaluate_phys


def _raw_phys_bounty(seq):
    """The per-probe physics bounty (0..7) straight from
    evaluate_phys — the number the market must NOT price."""
    return evaluate_phys(tuple(seq), PROBES, EXPECTED)["bounty"]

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
# Engine P's gate-passing champions, derived once and shared
# (deriving one re-runs Engine P's loop).
CHAMP11 = phys_base_for_seed(11, PROBES, EXPECTED)
CHAMP22 = phys_base_for_seed(22, PROBES, EXPECTED)


# ---------------------------------------------------------------- t1: eval+pricing


def t1_evaluate_phys_mp_pricing():
    """evaluate_phys_mp attaches the tournament bounty (1.0/1.5),
    avg_cost and profit with profit == bounty - avg_cost; it
    RECORDS (moves the market); the stock macros are exactly the
    VOCAB macros (MACRO2..MACRO14)."""
    check("t1_stock_macros_are_vocab_macros",
          PHYS_STOCK_MACROS == tuple(m for m in
                                     ("MACRO2", "MACRO3", "MACRO4", "MACRO5",
                                      "MACRO6", "MACRO7", "MACRO8", "MACRO9",
                                      "MACRO10", "MACRO11", "MACRO12",
                                      "MACRO13", "MACRO14")),
          f"stock={PHYS_STOCK_MACROS}")
    m = PhysMarketplace()
    v = evaluate_phys_mp(CHAMP11, PROBES, EXPECTED, m,
                         base_size=0, phase="micro")
    check("t1_eval_records_once",
          dict(m.usage) == {it: CHAMP11.count(it) for it in set(CHAMP11)},
          f"usage={dict(m.usage)}")
    check("t1_profit_is_bounty_minus_avg_cost",
          abs(v["profit"] - (v["bounty"] - v["avg_cost"])) < 1e-12
          and v["bounty"] in (1.0, 1.5),
          f"bounty={v['bounty']} avg_cost={v['avg_cost']:.2f} "
          f"profit={v['profit']:.2f}")
    check("t1_per_probe_bounty_kept_separate",
          0 <= v["phys_bounty"] <= 7 and v["bounty"] in (1.0, 1.5)
          and v["phys_bounty"] == _raw_phys_bounty(CHAMP11),
          f"phys_bounty(0..7)={v['phys_bounty']} "
          f"tournament bounty={v['bounty']}")
    check("t1_gate_passer_phys_score_is_1.0",
          v["gate"] and v["phys_score"] == 1.0,
          f"gate={v['gate']} phys_score={v['phys_score']}")


# ---------------------------------------------------------------- t2: (a) micro ranks by profit


def t2_micro_ranks_by_profit():
    """Constructed case: COLLECT pre-inflated 10x (price 3.0), so
    same-bounty eligible micro variants get distinct profits via
    avg_cost. The micro champion is the profit-argmax among the
    eligible variants (ties: punch DESC, then fewer items) — i.e.
    micro_phase ranks by profit, not by size or by bounty alone."""
    m = PhysMarketplace()
    for _ in range(10):
        m.record(("COLLECT",))
    variants, champ = micro_phase(CHAMP11, PROBES, EXPECTED,
                                  random.Random(7), 1, m)
    elig = [v for v in variants if v["gate"]]
    profits = {round(v["profit"], 4) for v in elig}
    check("t2_construction_distinct_profits",
          len(elig) >= 2 and len(profits) >= 2,
          f"eligible={len(elig)}/{len(variants)} "
          f"distinct_profits={sorted(profits)}")
    expect = sorted(elig, key=rank_profit)[0] if elig else None
    check("t2_micro_champ_is_profit_argmax",
          champ is not None and expect is not None
          and champ["seq"] == expect["seq"]
          and abs(champ["profit"] - expect["profit"]) < 1e-12,
          f"champ profit={champ['profit']:.4f} "
          f"expected={expect['profit']:.4f} champ={champ['seq']}")
    check("t2_micro_champ_passes_gate",
          champ is not None and champ["gate"]
          and champ["phys_score"] == 1.0,
          f"gate={champ['gate']} phys_score={champ['phys_score']}")


# ---------------------------------------------------------------- t3: (b) crunch banks a winner


def t3_crunch_banks_a_winner():
    """Constructed case: ('EXPAND_POW','FACTOR','ADD_CANCEL') is a
    3-single sequence whose dense prefix (prefix 3) verifies on the
    physics probes (fire_rate 0.571 >= 0.5). Crunching it banks it
    (bank size grows 0 -> 1); crunching it again refuses it as
    already known. The negative control: a real round-1 micro
    champion's long prefix does NOT verify (fire_rate 0.0) — the
    mechanism works, the real winners just don't clear the dense
    criterion, which is why the real loop's bank stays 0."""
    bank = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank.probes = PROBES
    try:
        combo = ("EXPAND_POW", "FACTOR", "ADD_CANCEL")
        ev = evaluate_phys_candidate(combo, PROBES, EXPECTED)
        assert ev["prefix"] == 3, f"t3: combo prefix {ev['prefix']} != 3"
        rec = crunch_phys_micro_champ(ev, PROBES, bank, 1)
        check("t3_crunch_banks_verifying_winner",
              rec["name"] == "PHYS1" and len(bank.entries) == 1,
              f"crunch={rec} bank={sorted(bank.entries)}")
        check("t3_banked_combo_is_the_prefix",
              bank.entries.get("PHYS1", {}).get("combo") == combo,
              f"PHYS1={bank.entries.get('PHYS1')}")
        rec2 = crunch_phys_micro_champ(ev, PROBES, bank, 1)
        check("t3_second_crunch_refused_as_known",
              rec2["name"] is None and len(bank.entries) == 1
              and "known" in (rec2["reason"] or ""),
              f"second crunch={rec2}")
    finally:
        bank.uninstall()
    # Negative control: real micro champion (seed 11, round 1).
    m = PhysMarketplace()
    _, champ = micro_phase(CHAMP11, PROBES, EXPECTED,
                           random.Random(11), 1, m)
    bank2 = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank2.probes = PROBES
    try:
        rec3 = crunch_phys_micro_champ(champ, PROBES, bank2, 1)
        check("t3_real_champ_prefix_does_not_verify",
              rec3["name"] is None and rec3["fire_rate"] == 0.0
              and len(bank2.entries) == 0,
              f"real-champ crunch={rec3}")
    finally:
        bank2.uninstall()


# ---------------------------------------------------------------- t4: (c) macro uses stock+banked


def t4_macro_uses_stock_and_banked():
    """Macro phase evaluates every stock macro as a single-item
    variant, plus each live bank entry as a single-item variant.
    With an empty bank the variant set is exactly the stock set;
    with one banked entry the banked name is evaluated too."""
    fat_vec = phys_complexity_vector(CHAMP11, PROBES, EXPECTED)
    m0 = PhysMarketplace()
    bank0 = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank0.probes = PROBES
    try:
        variants0, _, _ = macro_phase(PROBES, EXPECTED, bank0, m0,
                                      CHAMP11, fat_vec)
        seqs0 = {v["seq"] for v in variants0}
        check("t4_empty_bank_macro_is_stock_only",
              seqs0 == {(n,) for n in PHYS_STOCK_MACROS}
              and len(variants0) == len(PHYS_STOCK_MACROS),
              f"variants={len(variants0)} stock={len(PHYS_STOCK_MACROS)}")
    finally:
        bank0.uninstall()
    bank = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank.probes = PROBES
    try:
        name, why = bank.add(("EXPAND_POW", "FACTOR", "ADD_CANCEL"),
                             1.71, 0.57, 0)
        assert name == "PHYS1", f"t4: bank.add -> {name} ({why})"
        m = PhysMarketplace()
        variants, champ, pareto = macro_phase(
            PROBES, EXPECTED, bank, m, CHAMP11, fat_vec)
        seqs = {v["seq"] for v in variants}
        check("t4_banked_macro_is_evaluated",
              ("PHYS1",) in seqs
              and len(variants) == len(PHYS_STOCK_MACROS) + 1,
              f"variants={len(variants)} PHYS1 evaluated={('PHYS1',) in seqs}")
        check("t4_stock_macros_all_evaluated",
              all((n,) in seqs for n in PHYS_STOCK_MACROS),
              f"stock evaluated={sum(1 for n in PHYS_STOCK_MACROS if (n,) in seqs)}"
              f"/{len(PHYS_STOCK_MACROS)}")
        elig = [v for v in variants if v["gate"]]
        if champ is not None:
            expect = sorted(elig, key=rank_profit)[0]
            check("t4_macro_champ_is_profit_argmax",
                  champ["seq"] == expect["seq"],
                  f"champ={champ['seq']} profit={champ['profit']:.4f}")
        else:
            check("t4_macro_champ_is_profit_argmax",
                  len(elig) == 0,
                  f"no macro champ; eligible={len(elig)} (single stock "
                  f"macros do not pass the gate alone)")
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- t5: (d) eviction at cap 8


def t5_eviction_fires_at_cap_8():
    """Fill the cap-8 bank with 8 distinct combos (max pairwise
    signature similarity 0.64 < CLONE_SIM 0.9, so no clone
    replacement), then add a 9th combo with a strictly higher
    punch that covers every used type: the bank stays at 8, the
    newcomer is in, exactly one old entry is out (cap eviction,
    not clone replacement)."""
    bank = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank.probes = PROBES
    combos = [
        ("EXPAND_POW", "FACTOR", "ADD_CANCEL"),
        ("EXPAND_POW", "ADD_CANCEL", "FACTOR"),
        ("COLLECT", "ADD_CANCEL", "FACTOR"),
        ("FACTOR", "DISTRIBUTE", "COLLECT"),
        ("FACTOR", "DISTRIBUTE", "ADD_CANCEL"),
        ("EXPAND_POW", "COMBINE_POW", "ADD_CANCEL"),
        ("COLLECT", "DERIV_EXPAND", "DERIV_LIFT"),
        ("EXPAND_POW", "DISTRIBUTE", "COLLECT"),
    ]
    newcomer = ("EXPAND_POW", "FACTOR", "ADD_CANCEL", "COLLECT",
                "DISTRIBUTE", "COMBINE_POW", "DERIV_EXPAND", "DERIV_LIFT")
    try:
        names = []
        for i, c in enumerate(combos):
            name, why = bank.add(c, 1.0 + 0.1 * i, 0.9, 0)
            names.append(name)
        check("t5_eight_adds_fill_cap_8",
              all(n is not None for n in names)
              and len(bank.entries) == 8,
              f"names={names} size={len(bank.entries)}")
        before = set(bank.entries)
        name9, why9 = bank.add(newcomer, 5.0, 0.9, 9)
        evicted = sorted(before - set(bank.entries))
        check("t5_ninth_add_evicts_one_stays_at_8",
              name9 is not None and len(bank.entries) == 8
              and name9 in bank.entries and len(evicted) == 1,
              f"newcomer={name9} ({why9}) size={len(bank.entries)} "
              f"evicted={evicted}")
        check("t5_evicted_entry_is_PHYS5",
              evicted == ["PHYS5"],
              f"evicted={evicted}")
        check("t5_newcomer_combo_stored",
              bank.entries[name9]["combo"] == newcomer,
              f"{name9}={bank.entries[name9]['combo']}")
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- t6: (e) crossover child passes


def t6_crossover_can_produce_gate_passer():
    """Crossover of the two gate-passing champions (seeds 11, 22)
    can produce a gate-passing child: try deterministic draws
    until one passes. The child must differ from both parents and
    mix them (an item only the seed-11 parent has, and one only
    the seed-22 parent has)."""
    b11_only = set(CHAMP11) - set(CHAMP22)
    b22_only = set(CHAMP22) - set(CHAMP11)
    passer = None
    for s in range(10):
        child = crossover(CHAMP11, CHAMP22, random.Random(1000 + s))
        if child in (CHAMP11, CHAMP22):
            continue
        ok, _ = phys_gate(child, PROBES, EXPECTED)
        if ok:
            passer = child
            break
    check("t6_crossover_child_passes_gate",
          passer is not None,
          f"child={passer}")
    if passer is not None:
        check("t6_child_differs_from_both_parents",
              passer != CHAMP11 and passer != CHAMP22,
              f"len={len(passer)}")
        check("t6_child_mixes_both_parents",
              bool(set(passer) & b11_only) and bool(set(passer) & b22_only),
              f"from-11-only={sorted(set(passer) & b11_only)} "
              f"from-22-only={sorted(set(passer) & b22_only)}")


# ---------------------------------------------------------------- t7: full loop run


def t7_loop_run_2_rounds():
    """2-round loop runs (seeds 11, 22): every champion passes the
    gate (phys_score 1.0); the market moved (evaluations recorded);
    the bank snapshot is recorded each round; the bank is
    uninstalled afterwards (no PHYS* names leak into MACROS); the
    run reports cap 8."""
    for seed, base in ((11, CHAMP11), (22, CHAMP22)):
        run = run_phys_loop(seed, PROBES, EXPECTED, rounds=2)
        s = run["summary"]
        champs_ok = all(
            (r["micro"]["champ"] is None
             or r["micro"]["champ_phys_score"] == 1.0)
            and (r["macro"]["champ"] is None
                 or r["macro"]["champ_phys_score"] == 1.0)
            for r in run["rounds"])
        check(f"t7_loop_seed{seed}_champs_pass_gate",
              champs_ok and len(run["rounds"]) == 2,
              f"rounds={len(run['rounds'])} "
              f"micro_champs={[r['micro']['champ_profit'] for r in run['rounds']]} "
              f"macro_champs={[r['macro']['champ'] for r in run['rounds']]}")
        check(f"t7_loop_seed{seed}_market_moved",
              len(run["rounds"][-1]["market_snapshot"]) > 0,
              f"priced items={len(run['rounds'][-1]['market_snapshot'])}")
        check(f"t7_loop_seed{seed}_bank_cap_8",
              s["bank_cap"] == 8,
              f"bank_cap={s['bank_cap']}")
        print(f"  seed {seed}: bank={sorted(s['banked'])} "
              f"lean_gate={s['lean_gate_pass']} "
              f"mean_lean_profit={s['mean_lean_profit']} "
              f"gate={s['gate_pass_rate_all_evals']} "
              f"advance={s['advance_counts']}")
    leaked = [n for n in MACROS if n.startswith("PHYS")]
    check("t7_bank_uninstalled_no_leak", leaked == [],
          f"leaked PHYS names in MACROS: {leaked}")


def main():
    t1_evaluate_phys_mp_pricing()
    t2_micro_ranks_by_profit()
    t3_crunch_banks_a_winner()
    t4_macro_uses_stock_and_banked()
    t5_eviction_fires_at_cap_8()
    t6_crossover_can_produce_gate_passer()
    t7_loop_run_2_rounds()
    total = N_CHECKS[0]
    print(f"TEST_PHYS_LOOP {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
