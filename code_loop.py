#!/usr/bin/env python3
"""code_loop: the SHIPPED loop for the CODE engine (Adrian's go,
2026-11-11: "lets fuckin close it" — give code the loop machinery
only math has).

Mirrors run_marketplace.py's structure exactly, with code's
vocabulary swapped in:

  per (seed): 6 rounds micro -> crunch -> macro; advance.
  MICRO:  free variants from base (code_mutation.code_micro_batch:
         point edit / chains / crossover / macro insert), ranked by
         HIGHEST profit via code_marketplace.CodeMarketplace.
  CRUNCH: bank the micro champion's move sequence as one CRUNCH<n>
         macro in the loop bank (cap 8, evict worst punch) — the
         code analogue of run_crunch.crunch_micro_champ.
  MACRO:  single-macro variants only (stock moves + banked/crunched
         combos), ranked by HIGHEST profit. Advance: macro champion
         becomes the next base, else the micro champion (fallback),
         else the base stays.

CODE ADAPTATIONS (where the math mirror cannot be literal, stated
plainly — the loop is honest about each one):
- Base is a PROGRAM, not a move sequence (math's base is a sequence
  tuple). "Improves" for the code bounty is Pareto-dominance of the
  round base (code_abc_tournament's lean rule), not "more nodes":
  the code yardstick is leanness, so a micro variant earns bounty
  1.5 by dominating its base and 1.0 by merely passing the gate.
- Math's crunch takes the micro champion's dense PREFIX of a long
  sequence. A code champion's sequence is short (1-3 moves), so the
  crunch takes the champion's WHOLE sequence — but only when it is
  a pure move combo of length >= 2 with >= 2 distinct move types
  (the >= 2-types half of macro_bank.combo_ok_shape; MIN_COMBO 3
  would admit nothing in code, so the length floor is 2 — a
  2-move combo is the smallest combinable unit, and a single move
  is already a stock macro). A crossover child (seq ("CROSSOVER",))
  or a macro-insert child (seq (name,)) is never crunched.
- Math verifies a combo on 7 probes x 5 seeds (35 applications).
  Code has ONE probe per round (the base program), so crunch
  verifies on TWO programs — the round base and a held-out program
  (C1/heldout_unused/999, the same held-out family the ABC cycle
  uses) — and requires fire_rate >= 0.5 (at least one of the two:
  the base application fires by construction when the champion
  dominates, so the held-out application is the real filter) with
  no kills (a gate failure anywhere is a kill: the combo does not
  bank). Punch = len(combo) * fire_rate, as in math.
- The loop bank (CodeLoopBank) is a NEW bank in the math
  MacroBank's shape (cap 8, punch, fire_rate, born, evict-worst):
  it banks move COMBOS (CRUNCH<n>), not single moves. It is NOT
  the SimplifyBank (code_simplify_bank): that bank holds the 5
  single simplification moves with their 5-condition qualifies()
  rule, and the loop ALSO maintains one per run — recording the
  macro phase's simplification applications and held-out checks
  exactly as run_code_fat_lean_cycle does — so the loop's
  SimplifyBank result is directly comparable to the ABC runs
  (which banked REMOVE_UNUSED only). The two banks answer
  different questions: "did the loop mint reusable combos?"
  (CodeLoopBank) vs "did the 5 moves qualify?" (SimplifyBank).
- Stock macros for the macro phase are the 8 code moves
  (ALL_MOVE_NAMES). In math the stock pool is MACRO2..MACRO12; in
  code the moves ARE the macros (each simplification move is a
  bankable macro, per code_abc_tournament.py).

WHAT MOVES THE MARKET vs WHAT DOES NOT (the same split as
code_abc_marketplace.py, kept apart and documented):
- MOVES IT: evaluating a candidate — micro AND macro — records its
  move sequence FIRST (record-then-price, mirroring
  run_marketplace.evaluate_mp) and its avg_cost / profit are
  computed from the post-record prices. The candidate pays for its
  own use, in batch order.
- DOES NOT MOVE IT: price/usage feature reads
  (features_for_candidate / price_usage_features — pure reads,
  record=False); the gate re-evaluations (evaluate_code_candidate
  calls, which do not record); bank recording and held-out
  verification; the micro donors' generation.
- The empty sequence costs 0.0 (a crossover child is priced as the
  single item ("CROSSOVER",), not as an empty sequence — see
  code_mutation.py). There is NO pad in this loop: the micro batch
  is never padded with the base, and the macro phase has no
  unchanged variant, so no candidate can win on profit by doing
  nothing. (The ABC marketplace run's pad-profit-1.0 hole is
  therefore closed here by construction.)

ACCURACY (loop definition, comparable in shape to the ABC runs):
per phase, 1.0 iff the PROFIT winner is also the measured-best
eligible candidate (Pareto-dominating if one exists, else lowest
node count N — the ABC lean rule). Mean accuracy pools micro and
macro phases. There is no predictor in this loop, so there is no
predictor accuracy to report.

Usage:
  PYTHONHASHSEED=0 python3 code_loop.py [--rounds 6]
      [--seeds 11,22] [--clean C1] [--family mixed]
      [--out code_loop_results.json]
Defaults mirror the math shipped loop (6 rounds) and the code ABC
marketplace run (seeds 11,22; clean C1; family mixed).
Writes code_loop_results.json.
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import render
from code_abc_marketplace import lean_rank_key
from code_abc_tournament import (
    code_bounty, code_gate, evaluate_code_candidate)
from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_marketplace import CodeMarketplace, features_for_candidate
from code_mutation import (
    CROSSOVER, apply_move_sequence, code_macro_variants,
    code_micro_batch)
from code_simplify_bank import SimplifyBank
from code_simplify_eval import verify_candidate as _verify
from code_simplify_moves import ALL_MOVE_NAMES, move_results

# ---------------------------------------------------------------- constants

N_ROUNDS = int(os.environ.get("CODE_LOOP_ROUNDS", 6))
SEEDS = [11, 22]
RESULTS = os.path.join(HERE, "code_loop_results.json")
HELD_OUT_ID = "heldout_unused/C1/s999"

# The 5 moves the SimplifyBank can bank (code_simplify_bank.MOVE_RULES).
BANKABLE_MOVES = ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                  "IDENTITY_REDUCE", "BRANCH_FOLD")

# Crunch floors (math mirror — see module docstring).
MIN_COMBO_LEN = 2        # math MIN_COMBO is 3; code combos are short
MIN_FIRE_RATE = 0.5      # math BANK_MIN_FIRE

# Baseline for the comparison section (code_abc_marketplace_results.json).
ABC_BASELINE = {
    "mean_accuracy": 0.875,
    "lean_gate_pass": "8/8",
    "mean_lean_profit": 0.225,
    "banked": {"REMOVE_UNUSED": True, "DEDUP_LET": False,
               "CONSTANT_FOLD": False, "IDENTITY_REDUCE": False,
               "BRANCH_FOLD": False},
    "rounds": 4, "seeds": [11, 22],
}


# ---------------------------------------------------------------- loop bank


class CodeLoopBank:
    """The loop's combo bank: math MacroBank's shape for code move
    combos. Entries are keyed CRUNCH<n>; each holds a move-combo
    tuple, its punch, its fire_rate and the round it was born in.
    Cap 8; adding past the cap evicts the worst-punch entry, but
    only when the newcomer strictly beats it (a newcomer that does
    not beat the worst is rejected). n_banked is len(entries) — the
    live bank size. Combos are never removed from any global table
    (there is none to install into: a CRUNCH<n> applies by expanding
    to its moves at use time)."""

    def __init__(self, cap=8, prefix="CRUNCH"):
        self.cap, self.prefix = cap, prefix
        self.entries = {}   # name -> {combo, punch, fire_rate, born}
        self._n = 0
        self.evictions = []  # (evicted_name, evicted_punch, by_name)

    def __len__(self):
        return len(self.entries)

    def known(self, combo):
        combo = tuple(combo)
        return combo in {tuple(e["combo"]) for e in self.entries.values()}

    def add(self, combo, punch, fire_rate, born):
        """Bank `combo`. Returns (name, evicted_name_or_None), or
        (None, None) when rejected (already known, or full and the
        newcomer does not beat the worst punch)."""
        combo = tuple(combo)
        if self.known(combo):
            return None, None
        evicted = None
        if len(self.entries) >= self.cap:
            worst = min(self.entries,
                        key=lambda n: self.entries[n]["punch"])
            if self.entries[worst]["punch"] >= punch:
                return None, None
            evicted = worst
            self.evictions.append((worst, self.entries[worst]["punch"],
                                   None))  # by-name filled below
            del self.entries[worst]
        self._n += 1
        name = f"{self.prefix}{self._n}"
        self.entries[name] = {"combo": combo, "punch": punch,
                              "fire_rate": fire_rate, "born": born}
        if evicted is not None:
            self.evictions[-1] = (evicted,
                                   self.evictions[-1][1], name)
        return name, evicted

    def snapshot(self):
        return {n: {"combo": list(e["combo"]),
                    "punch": round(e["punch"], 2),
                    "fire_rate": round(e["fire_rate"], 2),
                    "born": e["born"]}
                for n, e in self.entries.items()}


# ---------------------------------------------------------------- evaluation


def evaluate_mp(prog, base, seq, market):
    """evaluate + marketplace recording, avg_cost, profit, total.
    Record-then-price (mirrors run_marketplace.evaluate_mp): the
    sequence is recorded FIRST and the cost/profit are computed
    from the post-record prices. Records every evaluated candidate,
    gate-pass or not — same as math."""
    vec = complexity_vector(prog)
    ok, why = code_gate(base, prog)
    improves = dominates(vec, complexity_vector(base)) if ok else False
    bounty = code_bounty(ok, improves)
    market.record(seq)
    avg_cost = market.avg_cost(seq)
    return {
        "prog": prog,
        "render": render(prog),
        "vector": vec,
        "size": vec[0],
        "seq": list(seq),
        "gate_pass": ok,
        "gate_reason": why,
        "improves": improves,
        "bounty": bounty,
        "avg_cost": avg_cost,
        "profit": market.profit(bounty, seq),
        "total": market.total(bounty, seq),
    }


def rank_profit(v):
    """Highest profit first; ties -> smaller size (N), then fewer
    moves (lean_rank_key from code_abc_marketplace.py)."""
    return lean_rank_key(v["profit"], v["size"], len(v["seq"]))


def measured_best_idx(evals, eligible):
    """The measured-best eligible candidate: the one that
    Pareto-dominates all other eligible candidates, if one exists;
    else the lowest node count N (the ABC lean rule)."""
    if not eligible:
        return None
    for i in eligible:
        if all(i == j or dominates(evals[i]["vector"],
                                   evals[j]["vector"])
               for j in eligible):
            return i
    return min(eligible, key=lambda i: (evals[i]["size"], i))


def _phase_accuracy(evals, eligible, winner_idx):
    """1.0 iff the profit winner is the measured-best, else 0.0;
    None when no candidate was eligible."""
    if winner_idx is None:
        return None
    best = measured_best_idx(evals, eligible)
    return 1.0 if winner_idx == best else 0.0


# ---------------------------------------------------------------- phases


def micro_phase(base, rng, rno, bank, market):
    """Free variants from base (code_micro_batch), ranked by HIGHEST
    profit. Returns (evals, champ_or_None, accuracy)."""
    k = 16 if rno == 1 else 12
    batch = code_micro_batch(base, rng, k, bank)
    evals = [evaluate_mp(prog, base, seq, market)
             for prog, seq in batch]
    eligible = [i for i, v in enumerate(evals) if v["gate_pass"]]
    champ = None
    if eligible:
        champ = min(eligible, key=lambda i: rank_profit(evals[i]))
    return evals, (evals[champ] if champ is not None else None), \
        _phase_accuracy(evals, eligible, champ)


def crunch_micro_champ(micro_champ, base, held_out_prog, bank, rno):
    """Crunch the micro champion's move sequence into one CRUNCH<n>
    macro. The champion's sequence must reproduce the champion
    exactly when re-applied (first-result application is a pure
    function — see code_mutation.py); it must be a pure move combo
    of length >= 2 with >= 2 distinct move types; it must fire
    (gate-pass AND dominate) on the round base and is then checked
    on the held-out program, fire_rate >= 0.5, no kills. Returns a
    dict describing the crunch (name set only if banked)."""
    seq = tuple(micro_champ["seq"])
    if len(seq) < MIN_COMBO_LEN:
        return {"name": None,
                "reason": f"sequence too short (len={len(seq)}; "
                          f"need >={MIN_COMBO_LEN})",
                "candidate": list(seq), "fire_rate": None, "punch": None}
    if CROSSOVER in seq or any(
            item not in ALL_MOVE_NAMES for item in seq):
        return {"name": None,
                "reason": "sequence is not a pure move combo "
                          f"({list(seq)})",
                "candidate": list(seq), "fire_rate": None, "punch": None}
    if len(set(seq)) < 2:
        return {"name": None,
                "reason": f"single move type in {list(seq)}",
                "candidate": list(seq), "fire_rate": None, "punch": None}
    repro = apply_move_sequence(base, seq)
    if repro is None or render(repro) != micro_champ["render"]:
        return {"name": None,
                "reason": "sequence does not reproduce the champion",
                "candidate": list(seq), "fire_rate": None, "punch": None}
    fires = 0
    detail = {}
    for prog, label in ((base, "base"), (held_out_prog, "held_out")):
        res = apply_move_sequence(prog, seq)
        if res is None:
            detail[label] = "no site"
            continue
        ok, _ = code_gate(prog, res)
        dom = dominates(complexity_vector(res), complexity_vector(prog))
        detail[label] = {"gate": ok, "dominates": dom}
        if ok and dom:
            fires += 1
        elif not ok:
            return {"name": None,
                    "reason": f"kill on {label} (gate failed)",
                    "candidate": list(seq),
                    "fire_rate": round(fires / 2, 2), "punch": None,
                    "detail": detail}
    fire_rate = fires / 2
    if fire_rate < MIN_FIRE_RATE:
        return {"name": None,
                "reason": f"fire_rate {fire_rate:.2f} < {MIN_FIRE_RATE:.2f}",
                "candidate": list(seq), "fire_rate": round(fire_rate, 2),
                "punch": None, "detail": detail}
    punch = len(seq) * fire_rate
    name, evicted = bank.add(seq, punch, fire_rate, rno)
    if name is None:
        return {"name": None,
                "reason": "verified but not banked (already known / "
                          "cap / beaten by worst punch)",
                "candidate": list(seq), "fire_rate": round(fire_rate, 2),
                "punch": round(punch, 2), "detail": detail}
    return {"name": name, "expansion": list(seq),
            "expanded_len": len(seq), "fire_rate": round(fire_rate, 2),
            "punch": round(punch, 2), "evicted": evicted,
            "reason": None, "detail": detail}


def macro_phase(base, bank, market):
    """Single-macro variants only: one per stock move + one per
    banked/crunched combo (code_macro_variants), ranked by HIGHEST
    profit. Returns (evals, champ_or_None, accuracy)."""
    variants = code_macro_variants(base, bank)
    evals = [evaluate_mp(prog, base, seq, market)
             for prog, seq, _name in variants]
    eligible = [i for i, v in enumerate(evals) if v["gate_pass"]]
    champ = None
    if eligible:
        champ = min(eligible, key=lambda i: rank_profit(evals[i]))
    return evals, (evals[champ] if champ is not None else None), \
        _phase_accuracy(evals, eligible, champ)


# ---------------------------------------------------------------- bank recording


def record_bank_round(base, macro_evals, simplify_bank, held_out_prog,
                      family, program_id, rno):
    """The SimplifyBank bookkeeping for one round, identical to
    run_code_fat_lean_cycle: record each macro-phase simplification
    application (bankable moves only), run the held-out verification
    for the 5 bankable moves, and attempt to bank each one. Pure
    bookkeeping — it never touches the market."""
    for ev in macro_evals:
        seq = ev["seq"]
        if len(seq) != 1 or seq[0] not in BANKABLE_MOVES:
            continue
        move = seq[0]
        beh_ok = ev["gate_pass"]
        simplify_bank.record_application(
            move, complexity_vector(base), ev["vector"],
            beh_ok, beh_ok, family, f"{program_id}-r{rno}")
    held_vec = complexity_vector(held_out_prog)
    for move in BANKABLE_MOVES:
        try:
            outs = move_results(held_out_prog, move)
        except Exception:
            continue
        if not outs:
            continue
        ok_all = True
        for cand in outs:
            ok, _ = _verify(held_out_prog, cand)
            if not ok or not dominates(complexity_vector(cand), held_vec):
                ok_all = False
                break
        simplify_bank.record_held_out(move, HELD_OUT_ID, ok_all)
    for move in BANKABLE_MOVES:
        simplify_bank.bank(move)


# ---------------------------------------------------------------- run


def run_seed(seed, rounds, clean, family, verbose=True):
    """One full loop for one seed. Returns (records, summary)."""
    bloated, _clean = generate_challenge(clean, family, seed)
    original_base = bloated
    held_out_prog, _ = generate_challenge("C1", "heldout_unused", 999)
    market = CodeMarketplace()
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    simplify_bank = SimplifyBank()
    rng = random.Random(seed)
    base = bloated
    records = []
    t0 = time.time()
    for rno in range(1, rounds + 1):
        pre_base = base  # the round's base, before advancing
        # 1. micro (free, rank by highest profit)
        micro_evals, micro_champ, micro_acc = micro_phase(
            base, rng, rno, bank, market)
        if micro_champ is None:
            micro_rec = {"champ": None, "champ_seq": None,
                         "champ_bounty": None, "champ_avg_cost": None,
                         "champ_profit": None, "champ_size": None,
                         "champ_items": None, "champ_uses_crunch": False,
                         "champ_crunch_items": [],
                         "variants": len(micro_evals), "eligible": 0,
                         "accuracy": None}
            crunch_rec = {"name": None, "reason": "no micro champion",
                          "candidate": None, "fire_rate": None,
                          "punch": None}
        else:
            mseq = tuple(micro_champ["seq"])
            crunch_items = [it for it in mseq if it in bank.entries]
            micro_rec = {"champ": micro_champ["render"],
                         "champ_seq": list(mseq),
                         "champ_bounty": micro_champ["bounty"],
                         "champ_avg_cost": round(micro_champ["avg_cost"], 2),
                         "champ_profit": round(micro_champ["profit"], 2),
                         "champ_size": micro_champ["size"],
                         "champ_items": len(mseq),
                         "champ_uses_crunch": bool(crunch_items),
                         "champ_crunch_items": crunch_items,
                         "variants": len(micro_evals),
                         "eligible": sum(1 for v in micro_evals
                                         if v["gate_pass"]),
                         "accuracy": micro_acc}
            # 2. crunch the micro champion's sequence
            crunch_rec = crunch_micro_champ(micro_champ, base,
                                            held_out_prog, bank, rno)
        # 3. macro (single macros only, rank by highest profit)
        macro_evals, macro_champ, macro_acc = macro_phase(
            base, bank, market)
        record_bank_round(base, macro_evals, simplify_bank,
                          held_out_prog, family,
                          f"{family}/{clean}/s{seed}", rno)
        if macro_champ is None:
            macro_rec = {"champ": None, "champ_seq": None,
                         "champ_bounty": None, "champ_avg_cost": None,
                         "champ_profit": None, "champ_size": None,
                         "variants": len(macro_evals), "eligible": 0,
                         "accuracy": None}
        else:
            macro_rec = {"champ": macro_champ["render"],
                         "champ_seq": list(macro_champ["seq"]),
                         "champ_bounty": macro_champ["bounty"],
                         "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                         "champ_profit": round(macro_champ["profit"], 2),
                         "champ_size": macro_champ["size"],
                         "variants": len(macro_evals),
                         "eligible": sum(1 for v in macro_evals
                                         if v["gate_pass"]),
                         "accuracy": macro_acc}
        # 4. advance
        if macro_champ is not None:
            base = macro_champ["prog"]
            via = "macro"
        elif micro_champ is not None:
            base = micro_champ["prog"]
            via = "micro-fallback"
        else:
            via = "none"
        # Lean price features for the round's lean champion
        # (parent = the round's base). Pure read — record=False —
        # it never moves the market.
        lean_champ = macro_champ if macro_champ is not None \
            else micro_champ
        lean_price_features = None
        if lean_champ is not None:
            lean_price_features = features_for_candidate(
                pre_base, lean_champ["prog"], market,
                bank=simplify_bank)
        records.append({
            "round": rno,
            "base_in": render(pre_base),
            "base_vector": list(complexity_vector(pre_base)),
            "micro": micro_rec,
            "crunch": crunch_rec,
            "macro": macro_rec,
            "base_next": render(base),
            "base_next_vector": list(complexity_vector(base)),
            "advanced_via": via,
            "lean_price_features": lean_price_features,
            "market_snapshot": market.snapshot(),
            "loop_bank": bank.snapshot(),
            "loop_bank_size": len(bank),
            "simplify_banked": simplify_bank.banked_names(),
        })
    secs = round(time.time() - t0, 1)
    final_gate, final_reason = code_gate(original_base, base)
    final_eval = evaluate_code_candidate(base, original_base,
                                         label=f"s{seed}-final")
    accs = []
    for rec in records:
        for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
            if a is not None:
                accs.append(a)
    micro_accs = [r["micro"]["accuracy"] for r in records
                  if r["micro"]["accuracy"] is not None]
    macro_accs = [r["macro"]["accuracy"] for r in records
                  if r["macro"]["accuracy"] is not None]
    lean_gate = sum(1 for r in records if r["macro"]["champ"] is not None)
    lean_profits = [r["macro"]["champ_profit"] for r in records
                    if r["macro"]["champ_profit"] is not None]
    summary = {
        "seed": seed,
        "clean": clean,
        "family": family,
        "rounds": rounds,
        "mean_accuracy": round(sum(accs) / len(accs), 3) if accs else None,
        "micro_accuracy": (round(sum(micro_accs) / len(micro_accs), 3)
                           if micro_accs else None),
        "macro_accuracy": (round(sum(macro_accs) / len(macro_accs), 3)
                           if macro_accs else None),
        "lean_gate_pass": f"{lean_gate}/{len(records)}",
        "mean_lean_profit": (round(sum(lean_profits) / len(lean_profits), 3)
                             if lean_profits else None),
        "loop_bank_size": len(bank),
        "loop_bank": bank.snapshot(),
        "loop_bank_evictions": [list(e) for e in bank.evictions],
        "simplify_banked": simplify_bank.banked_names(),
        "simplify_bank": {k: v["banked"] for k, v in
                          simplify_bank.snapshot().items()},
        "final_base": render(base),
        "final_vector": list(complexity_vector(base)),
        "final_vs_original_gate": final_gate,
        "final_vs_original_reason": final_reason,
        "final_prices": market.snapshot(),
        "secs": secs,
    }
    if verbose:
        print(f"seed {seed} ({clean}/{family}): "
              f"acc={summary['mean_accuracy']} "
              f"micro_acc={summary['micro_accuracy']} "
              f"macro_acc={summary['macro_accuracy']} "
              f"lean_gate={summary['lean_gate_pass']} "
              f"mean_lean_profit={summary['mean_lean_profit']} "
              f"loop_bank={summary['loop_bank_size']}/8 "
              f"{summary['loop_bank']} "
              f"simplify_banked={summary['simplify_banked']} "
              f"final_gate={final_gate} ({secs}s)", flush=True)
        for rec in records:
            print(f"  round {rec['round']}: micro champ "
                  f"{rec['micro']['champ_seq']} "
                  f"profit={rec['micro']['champ_profit']} "
                  f"acc={rec['micro']['accuracy']} "
                  f"| crunch={rec['crunch']['name']} "
                  f"({rec['crunch']['reason'] or 'banked'}) "
                  f"| macro champ {rec['macro']['champ_seq']} "
                  f"profit={rec['macro']['champ_profit']} "
                  f"acc={rec['macro']['accuracy']} "
                  f"via={rec['advanced_via']}", flush=True)
    return records, summary


def _serialize_record(rec):
    return {
        "round": rec["round"],
        "base_in": rec["base_in"],
        "base_vector": rec["base_vector"],
        "micro": rec["micro"],
        "crunch": rec["crunch"],
        "macro": rec["macro"],
        "base_next": rec["base_next"],
        "base_next_vector": rec["base_next_vector"],
        "advanced_via": rec["advanced_via"],
        "lean_price_features": rec["lean_price_features"],
        "market_snapshot": rec["market_snapshot"],
        "loop_bank": rec["loop_bank"],
        "loop_bank_size": rec["loop_bank_size"],
        "simplify_banked": rec["simplify_banked"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="code_loop_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_accs = []
    lean_gate_total = lean_gate_n = 0
    lean_profits = []
    runs = []
    for seed in seeds:
        records, summary = run_seed(seed, args.rounds, args.clean,
                                    args.family)
        runs.append({"seed": seed, "summary": summary,
                     "records": [_serialize_record(r) for r in records]})
        for rec in records:
            for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
                if a is not None:
                    all_accs.append(a)
            lean_gate_n += 1
            lean_gate_total += 1 if rec["macro"]["champ"] is not None else 0
            if rec["macro"]["champ_profit"] is not None:
                lean_profits.append(rec["macro"]["champ_profit"])
    overall = {
        "mean_accuracy": round(sum(all_accs) / len(all_accs), 3)
                         if all_accs else None,
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "mean_lean_profit": (round(sum(lean_profits) / len(lean_profits), 3)
                             if lean_profits else None),
        "loop_bank_fills": {str(r["seed"]): r["summary"]["loop_bank_size"]
                            for r in runs},
        "loop_bank_filled": any(r["summary"]["loop_bank_size"] >= 8
                                for r in runs),
        "simplify_banked": {str(r["seed"]): r["summary"]["simplify_banked"]
                            for r in runs},
    }
    print(f"SUMMARY: {overall}", flush=True)
    out = {"method": {
        "rule": "micro (free variants: point edit / chains / "
                "crossover / macro insert) and macro (single macros "
                "only: stock moves + banked/crunched combos) ranked "
                "by HIGHEST profit = code bounty - avg_cost via "
                "CodeMarketplace; ties -> smaller size (N), then "
                "fewer moves. Crunch banks the micro champion's "
                "move combo (len>=2, >=2 move types, fire_rate>=0.5 "
                "on base + held-out, no kills) as CRUNCH<n>, cap 8, "
                "evict worst punch.",
        "prices": "base 1.0, step 0.2 per use; record-then-price in "
                  "candidate order; feature reads never record. "
                  "No pad anywhere, so no candidate wins by doing "
                  "nothing.",
        "accuracy": "per phase, 1.0 iff the profit winner is also "
                    "the Pareto/lowest-N measured-best.",
        "rounds": args.rounds, "seeds": seeds,
        "comparison_baseline": "code_abc_marketplace run "
                               "(mean_accuracy 0.875, lean_gate 8/8, "
                               "mean_lean_profit 0.225, banked "
                               "REMOVE_UNUSED only, 4 rounds) — "
                               "accuracies pooled over different "
                               "round counts, so compare as rates, "
                               "not totals.",
    }, "seeds": seeds, "rounds": args.rounds, "clean": args.clean,
        "family": args.family, "runs": runs, "summary": overall,
        "baseline": ABC_BASELINE}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
