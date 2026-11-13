#!/usr/bin/env python3
"""test_code_loop_v2: independent tests for the CODE shipped loop v2
(code_loop_v2.py). Run: PYTHONHASHSEED=0 python3
test_code_loop_v2.py. Prints PASS/FAIL per check and a summary.
Exit code 0 iff all pass.

Proves the brief's acceptance items:
  (a) crunch now banks something v1 refused: a constructed case
      where the micro champion is length 1 ("too short" in v1) but
      a dominating multi-move chain sits elsewhere in the micro
      batch — v1's crunch_micro_champ refuses it, v2's crunch_v2
      banks it. Plus the chain-search fallback banks a combo when
      the micro batch contains NO qualifying combo at all.
  (b) recordings/round counted and LOWER than v1: a full v2 seed
      run is counted (<= 2/round by construction) against v1's
      counted 58 total / 4.83 per round (micro+macro variants
      evaluated per round in code_loop_results.json); and a direct
      evaluation-count check shows v2 evaluation records nothing
      while v1's evaluate_mp records every candidate.
  (c) the loop still ranks by profit: a cheap 1.0-bounty candidate
      beats an expensive 1.5-bounty candidate under v2's read-only
      pricing, and the micro/macro phases pick the highest-profit
      eligible candidate.
Plus: the gate is not weakened (a gate-failing combo is a kill and
is never banked), length-1 sequences are never banked, and a
2-round v2 loop smoke with determinism.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import Add, Const, Let, Var, render
from code_abc_tournament import code_gate
from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_loop import crunch_micro_champ, evaluate_mp
from code_loop_v2 import (
    crunch_v2, evaluate_mp_v2, macro_phase_v2, micro_phase_v2,
    record_winner, run_seed_v2)
from code_marketplace import CodeMarketplace
from code_mutation import (
    CROSSOVER, apply_move_sequence, code_micro_batch)
from code_simplify_moves import move_results
from code_loop import CodeLoopBank

FAILURES = []


def check(name, cond, detail):
    if cond:
        print(f"PASS {name}: {detail}", flush=True)
    else:
        print(f"FAIL {name}: {detail}", flush=True)
        FAILURES.append(name)


# ---------------------------------------------------------------- (a) crunch banks what v1 refused


def t1_crunch_banks_non_champ_chain():
    # Seed-11 round-1 base: under V1's record-then-price ranking the
    # profit champion is a length-1 point edit, but the micro batch
    # contains the dominating triple (CONSTANT_FOLD, INLINE_LET,
    # INLINE_LET) -> 3*(2+x). v1's crunch (champion only) refuses
    # it; v2's crunch_v2 (whole batch) banks it.
    base, _ = generate_challenge("C1", "mixed", 11)
    held, _ = generate_challenge("C1", "heldout_unused", 999)
    # (i) The v1 failure mode, reproduced with v1's own micro phase:
    # its champion is length 1 and its crunch refuses "too short".
    from code_loop import micro_phase
    v1_evals, v1_champ, _acc = micro_phase(
        base, random.Random(11), 1, CodeLoopBank(), CodeMarketplace())
    check("t1_v1_micro_champ_is_length_1",
          v1_champ is not None and len(v1_champ["seq"]) == 1,
          f"v1 micro champ seq={v1_champ['seq']}")
    v1_rec = crunch_micro_champ(v1_champ, base, held, CodeLoopBank(),
                                1)
    check("t1_v1_crunch_refuses_the_champ",
          v1_rec["name"] is None and "too short" in v1_rec["reason"],
          f"v1: {v1_rec['reason']}")
    # (ii) v2's crunch on those SAME v1 evaluations banks the triple
    # chain the champion-only crunch never saw.
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    rec = crunch_v2(v1_evals, base, held, bank, 1, random.Random(11))
    check("t1_v2_crunch_banks_a_combo",
          rec["name"] == "CRUNCH1" and len(bank) == 1,
          f"v2 crunch={rec}")
    check("t1_v2_banked_combo_is_a_real_combo",
          bank.entries["CRUNCH1"]["combo"]
          == ("CONSTANT_FOLD", "INLINE_LET", "INLINE_LET")
          and rec["source"] == "micro-batch"
          and rec["fire_rate"] == 0.5 and rec["punch"] == 1.5,
          f"combo={bank.entries['CRUNCH1']['combo']} "
          f"source={rec['source']} fire_rate={rec['fire_rate']} "
          f"punch={rec['punch']} (base fires, held-out has no site)")
    # (iii) Interaction worth recording: under v2's read-only pricing
    # the triple chain is the micro champion itself (profit ties at
    # 0.5 and the smaller size wins), so Fix 2 alone also unblocks
    # the champion path — the batch scan is the belt-and-braces.
    market = CodeMarketplace()
    _evals, champ, _a, _n = micro_phase_v2(
        base, random.Random(11), 1, CodeLoopBank(), market)
    check("t1_v2_micro_champ_is_the_chain_itself",
          champ is not None and tuple(champ["seq"]) == (
              "CONSTANT_FOLD", "INLINE_LET", "INLINE_LET"),
          f"v2 micro champ seq={champ['seq']} size={champ['size']} "
          f"profit={champ['profit']:.2f}")


def t2_chain_search_fallback_banks():
    # Empty micro-eval list: no batch combo at all. The chain search
    # must still find and bank a combo from the base directly.
    base, _ = generate_challenge("C1", "mixed", 11)
    held, _ = generate_challenge("C1", "heldout_unused", 999)
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    rec = crunch_v2([], base, held, bank, 1, random.Random(11))
    check("t2_chain_search_banks_with_empty_batch",
          rec["name"] == "CRUNCH1" and len(bank) == 1
          and rec["source"] == "chain-search",
          f"crunch={rec}")
    check("t2_chain_search_combo_is_pure_and_len_ge_2",
          len(bank.entries["CRUNCH1"]["combo"]) >= 2
          and len(set(bank.entries["CRUNCH1"]["combo"])) >= 2,
          f"combo={bank.entries['CRUNCH1']['combo']}")
    # The banked combo really reproduces a dominating program.
    prog = apply_move_sequence(
        base, bank.entries["CRUNCH1"]["combo"])
    check("t2_banked_combo_dominates_base",
          prog is not None and code_gate(base, prog)[0]
          and dominates(complexity_vector(prog),
                        complexity_vector(base)),
          f"combo -> {render(prog) if prog else None}")


def t3_gate_not_weakened_and_no_single_banking():
    # (i) A gate-failing combo is a kill: never banked, even when it
    # is the only candidate. (CONSTANT_FOLD, EXTRACT_CSE,
    # EXTRACT_CSE) on seed-22 base fails the gate.
    base22, _ = generate_challenge("C1", "mixed", 22)
    held, _ = generate_challenge("C1", "heldout_unused", 999)
    bad = ("CONSTANT_FOLD", "EXTRACT_CSE", "EXTRACT_CSE")
    bad_prog = apply_move_sequence(base22, bad)
    assert bad_prog is not None and not code_gate(base22, bad_prog)[0]
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    market = CodeMarketplace()
    ev = evaluate_mp_v2(bad_prog, base22, bad, market)
    assert not ev["gate_pass"]
    # Direct verification: a gate failure is a kill.
    from code_loop_v2 import _verify_combo
    ok, det = _verify_combo(bad, base22, held)
    check("t3_gate_failing_combo_is_a_kill",
          ok is False and "kill" in det["reason"],
          f"verify({bad}) -> ok={ok} reason={det['reason']}")
    # crunch_v2 on a batch of only that bad combo must never bank
    # the bad combo itself (it may fall through to the chain search
    # and bank a different, real combo — that is the designed
    # fallback, not a weakening: the bad combo stays unbanked).
    rec = crunch_v2([ev], base22, held, bank, 1, random.Random(22))
    banked = {tuple(e["combo"]) for e in bank.entries.values()}
    check("t3_gate_failing_combo_never_banked",
          bad not in banked,
          f"bad combo {bad} not in banked={banked}; "
          f"crunch={rec['name']} source={rec['source']}")
    # (ii) A length-1 champion is never banked by v2 either: feed
    # crunch_v2 a batch of only length-1 evals and confirm it falls
    # through to the chain search instead of banking the single.
    base11, _ = generate_challenge("C1", "mixed", 11)
    single = evaluate_mp_v2(move_results(base11, "INLINE_LET")[0],
                            base11, ("INLINE_LET",), CodeMarketplace())
    bank2 = CodeLoopBank(cap=8, prefix="CRUNCH")
    rec2 = crunch_v2([single], base11, held, bank2, 1,
                     random.Random(11))
    check("t3_length_1_never_banked_as_crunch",
          rec2["name"] is None
          or len(bank2.entries[rec2["name"]]["combo"]) >= 2,
          f"crunch on a lone single: name={rec2['name']} "
          f"source={rec2['source']} (any banked entry is a real "
          f"combo from the chain search, never the single move)")


# ---------------------------------------------------------------- (b) fewer recordings


def t4_v2_evaluation_records_nothing():
    # Direct count: v1's evaluate_mp records every candidate; v2's
    # evaluate_mp_v2 records none. Same candidates, same market.
    base, _ = generate_challenge("C1", "mixed", 11)
    batch = code_micro_batch(base, random.Random(11), 16, None)
    m1 = CodeMarketplace()
    for prog, seq in batch:
        evaluate_mp(prog, base, seq, m1)
    v1_increments = sum(m1.usage.values())
    v1_events = len(batch)  # one record() call per evaluated candidate
    m2 = CodeMarketplace()
    for prog, seq in batch:
        evaluate_mp_v2(prog, base, seq, m2)
    v2_recordings = sum(m2.usage.values())
    check("t4_v1_records_every_evaluation",
          v1_increments == sum(len(s) for _p, s in batch)
          and v1_increments > v1_events,
          f"v1 recorded {v1_increments} usage increments over "
          f"{v1_events} record() calls for {len(batch)} evaluations "
          f"(a 3-move chain records 3 increments)")
    check("t4_v2_evaluation_records_nothing",
          v2_recordings == 0 and m2.usage == {},
          f"v2 recorded {v2_recordings} during evaluation")
    # ...and recording the winner afterwards is exactly 1 record()
    # call (which adds len(seq) usage increments — the winner here
    # is the 3-move triple chain, so 3 increments from 1 call).
    evs = [evaluate_mp_v2(p, base, s, m2) for p, s in batch]
    eligible = [i for i, v in enumerate(evs) if v["gate_pass"]]
    from code_loop_v2 import rank_profit
    champ = min(eligible, key=lambda i: rank_profit(evs[i]))
    before = sum(m2.usage.values())
    n = record_winner(evs[champ], m2)
    check("t4_winner_recording_is_exactly_one_call",
          n == 1 and sum(m2.usage.values()) - before
          == len(evs[champ]["seq"]),
          f"record_winner returned {n} (1 call); usage +"
          f"{sum(m2.usage.values()) - before} for winner seq "
          f"{evs[champ]['seq']}")


def t5_recordings_per_round_lower_than_v1():
    # Counted over a full 6-round seed run, both seeds: v2 must be
    # <= 2/round by construction, and lower than v1's counted
    # 58 total / 4.83 per round (micro+macro variants evaluated
    # per round in code_loop_results.json).
    import json
    v1 = json.load(open(os.path.join(HERE, "code_loop_results.json")))
    v1_total = 0
    for run in v1["runs"]:
        for r in run["records"]:
            v1_total += r["micro"]["variants"] + r["macro"]["variants"]
    v1_mean = v1_total / 12
    totals = {}
    for seed in (11, 22):
        _recs, summary = run_seed_v2(seed, rounds=6, clean="C1",
                                     family="mixed", verbose=False)
        totals[seed] = summary["total_recordings"]
        check(f"t5_seed_{seed}_recordings_le_2_per_round",
              all(n <= 2 for n in summary["recordings_per_round"]),
              f"per-round={summary['recordings_per_round']} "
              f"total={summary['total_recordings']}")
    v2_total = sum(totals.values())
    v2_mean = v2_total / 12
    check("t5_v2_total_recordings_lower_than_v1",
          v2_total < v1_total,
          f"v2 total={v2_total} ({v2_mean:.2f}/round) vs v1 "
          f"total={v1_total} ({v1_mean:.2f}/round)")
    check("t5_v2_recordings_less_than_half_v1",
          v2_total * 2 < v1_total,
          f"v2 {v2_total} < half of v1 {v1_total} ({v1_total // 2})")


# ---------------------------------------------------------------- (c) still ranks by profit


def t6_still_ranks_by_profit():
    # Same constructed case as v1 t1: REMOVE_UNUSED pre-inflated to
    # price 2.0, CONSTANT_FOLD fresh. Both dominate (bounty 1.5); a
    # bloated crossover child does not (bounty 1.0). Under v2's
    # read-only pricing the cheap 1.0-bounty child must still beat
    # the expensive 1.5-bounty candidate — profit, not bounty, ranks.
    base = Let("u", Add((Const(1), Const(2))), Var("x"))
    market = CodeMarketplace()
    for _ in range(5):
        market.record(("REMOVE_UNUSED",))  # price 2.0
    a_prog = move_results(base, "REMOVE_UNUSED")[0]    # x
    b_prog = move_results(base, "CONSTANT_FOLD")[0]    # let u = 3 in x
    c_prog = Let("w", Const(9), base)                  # bloated child
    assert code_gate(base, a_prog)[0] and code_gate(base, b_prog)[0]
    assert code_gate(base, c_prog)[0]
    from code_loop_v2 import rank_profit
    a = evaluate_mp_v2(a_prog, base, ("REMOVE_UNUSED",), market)
    b = evaluate_mp_v2(b_prog, base, ("CONSTANT_FOLD",), market)
    c = evaluate_mp_v2(c_prog, base, (CROSSOVER,), market)
    check("t6_v2_profits_are_bounty_minus_cost",
          abs(a["profit"] - (1.5 - 2.0)) < 1e-9
          and abs(b["profit"] - (1.5 - 1.0)) < 1e-9
          and abs(c["profit"] - (1.0 - 1.0)) < 1e-9,
          f"A profit={a['profit']:.2f} (1.5-2.0), "
          f"B profit={b['profit']:.2f} (1.5-1.0), "
          f"C profit={c['profit']:.2f} (1.0-1.0) — read-only prices, "
          f"no self-payment")
    ranked = sorted([a, b, c], key=rank_profit)
    check("t6_cheap_beats_expensive_same_bounty",
          ranked[0] is b,
          f"order={[v['seq'] for v in ranked]}")
    check("t6_cheap_low_bounty_beats_expensive_high_bounty",
          ranked[1] is c and c["bounty"] == 1.0 and a["bounty"] == 1.5,
          f"middle={c['seq']} bounty={c['bounty']} profit={c['profit']:.2f} "
          f"beats A bounty={a['bounty']} profit={a['profit']:.2f}")
    # And the v2 phases pick the highest-profit eligible candidate
    # on a real base (micro + macro), with the winner recorded once.
    base11, _ = generate_challenge("C1", "mixed", 11)
    mkt = CodeMarketplace()
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    evals, champ, _acc, nrec = micro_phase_v2(
        base11, random.Random(11), 1, bank, mkt)
    best_profit = max(v["profit"] for v in evals if v["gate_pass"])
    check("t6_micro_phase_picks_highest_profit",
          champ is not None
          and abs(champ["profit"] - best_profit) < 1e-9 and nrec == 1,
          f"micro champ profit={champ['profit']:.2f} = max eligible "
          f"{best_profit:.2f}; recorded={nrec}")
    evals_m, champ_m, _acc_m, nrec_m = macro_phase_v2(
        base11, bank, mkt)
    best_m = max((v["profit"] for v in evals_m if v["gate_pass"]),
                 default=None)
    check("t6_macro_phase_picks_highest_profit",
          (champ_m is None and best_m is None)
          or (champ_m is not None
              and abs(champ_m["profit"] - best_m) < 1e-9
              and nrec_m == 1),
          f"macro champ profit="
          f"{champ_m['profit'] if champ_m else None} vs max "
          f"{best_m}; recorded={nrec_m}")


# ---------------------------------------------------------------- loop smoke


def t7_loop_smoke_and_determinism():
    recs, summary = run_seed_v2(11, rounds=2, clean="C1", family="mixed",
                                verbose=False)
    check("t7_two_rounds_run",
          len(recs) == 2,
          f"records={len(recs)}")
    check("t7_summary_fields_present",
          summary["mean_accuracy"] is not None
          and summary["final_vs_original_gate"] is True
          and isinstance(summary["loop_bank_size"], int)
          and summary["total_recordings"] <= 4,
          f"mean_accuracy={summary['mean_accuracy']} "
          f"final_gate={summary['final_vs_original_gate']} "
          f"loop_bank={summary['loop_bank_size']}/8 "
          f"lean_gate={summary['lean_gate_pass']} "
          f"recordings={summary['total_recordings']}")
    recs2, summary2 = run_seed_v2(11, rounds=2, clean="C1",
                                  family="mixed", verbose=False)
    check("t7_deterministic",
          summary2["final_base"] == summary["final_base"]
          and [r["micro"]["champ_seq"] for r in recs2]
          == [r["micro"]["champ_seq"] for r in recs]
          and summary2["loop_bank"] == summary["loop_bank"],
          f"same seed twice -> same final base "
          f"'{summary['final_base'][:40]}' and same bank "
          f"{summary['loop_bank']}")
    check("t7_bank_fills_in_smoke",
          summary["loop_bank_size"] >= 1,
          f"2-round smoke already banks "
          f"{summary['loop_bank_size']} combo(s): "
          f"{summary['loop_bank']}")


def main():
    t1_crunch_banks_non_champ_chain()
    t2_chain_search_fallback_banks()
    t3_gate_not_weakened_and_no_single_banking()
    t4_v2_evaluation_records_nothing()
    t5_recordings_per_round_lower_than_v1()
    t6_still_ranks_by_profit()
    t7_loop_smoke_and_determinism()
    total = 5 + 3 + 3 + 3 + 4 + 5 + 4  # t1..t7 checks = 27
    print(f"TEST_CODE_LOOP_V2 {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
