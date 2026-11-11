#!/usr/bin/env python3
"""code_loop_v2: the CODE shipped loop, v2 (Adrian's go, 2026-11-11:
"tell your agents to go for it, tell them, if they see a way. make
it happen").

Reuses code_loop.py / code_mutation.py / code_marketplace.py via
import; modifies NONE of them. The gate (behavior + scope) is
unchanged. Only the recording rule and the crunch rule change.

V1's numbers (code_loop_results.json, seeds 11,22, 6 rounds):
bank 0/8 both seeds, mean accuracy 0.778, lean gate 7/12, mean lean
profit -0.9, 58 market recordings total (4.83/round; micro+macro
variants evaluated per round: 0-21). "Recordings" here means
record() CALLS (one per evaluated candidate in v1, one per phase
winner in v2); by usage increments (sum of sequence lengths
recorded, from the v1 final price tables) v1 recorded 66 items.

WHY V1's BANK NEVER FILLED — diagnosed from the v1 run, not
assumed:
- Every micro champion's sequence was length 1, so v1's crunch
  (which only looks at the champion) refused "too short" in all 12
  rounds. But dominating multi-move CHAINS were present in the
  micro batch all along: seed-11 round 1 already contains
  (CONSTANT_FOLD, INLINE_LET, INLINE_LET) -> 3*(2+x), size 5,
  dominating, and seed-22 round 1 contains (REMOVE_UNUSED,
  CONSTANT_FOLD) and (CONSTANT_FOLD, IDENTITY_REDUCE,
  CONSTANT_FOLD), both dominating. The chains lost the micro
  ranking on profit (record-then-price in shuffled batch order
  penalises whichever candidate is evaluated later), so the champ
  was a length-1 point edit and crunch never saw them.
- Prices inflated because v1 recorded EVERY evaluated candidate
  (~5/round on average, up to 21 in seed-22 round 1). INLINE_LET
  reached 3.4 and CONSTANT_FOLD 3.2 by the end of a run, so a real
  simplification's profit (max bounty 1.5 minus a ~3.0 cost) went
  to about -1.5, and selection became price-avoidance, not bounty.

FIX 1 — crunch scans the whole micro batch, then searches chains
directly (crunch_v2):
- Step A: every gate-passing, dominating micro evaluation whose
  sequence is a pure move combo (len >= 2, >= 2 distinct move
  types) is a crunch candidate — not just the champion.
- Step B (fallback): if no micro-batch candidate verifies, generate
  chains directly from the round base with chain_variants()
  (exhaustive pairs/triples, up to 500) and try those. This is the
  "crunch the lean/shortened form" route: the chain that reaches
  the lean result is banked even when the profit-ranked champion
  is a point edit.
- Each candidate is verified exactly as in v1 (reproduces exactly
  when re-applied; fires — gate-pass AND dominates — on the round
  base; checked on the held-out program; fire_rate >= 0.5; any gate
  failure is a kill). The best verified candidate banks (highest
  fire_rate, then smallest result size, then longest sequence,
  then sequence order — deterministic). At most one combo banks
  per round, as in v1.
- REJECTED (documented): lowering the minimum length to 1. A
  single move is already a stock macro in the macro phase; banking
  it as CRUNCH<n> would fill the bank with redundant stock moves
  and prove nothing about reusable combos. The bank fills here
  only with real multi-move combos.

FIX 2 — record only the winners (evaluate_mp_v2 / phases):
- Candidates are evaluated with READ-ONLY pricing: bounty, avg_cost
  and profit are computed from the market's current prices and
  nothing is recorded during evaluation. Ranking is still by
  HIGHEST profit (same rank_profit), so selection still follows
  profit — but every candidate in a phase is priced from the same
  pre-phase table instead of paying a shuffled-order penalty.
- After each phase, only the phase winner's sequence is recorded,
  once. Recordings per round are therefore <= 2 (one micro winner,
  one macro winner; fewer when a phase has no champion), down from
  v1's 0-21. Feature reads stay record=False, as in v1.

CONSIDERED AND NOT CHANGED (latitude, documented):
- The advance rule is unchanged (macro champ, else micro fallback,
  else stay). Once the base is fully lean — 3*(2+x), size 5 — it
  has no simplification sites left, so later rounds can mint no new
  combos; the crossover-bloated bases in later rounds are the only
  further crunch opportunities. Stopping the micro-fallback advance
  would not create more combos (a lean base stays lean), so it was
  left alone.
- The bounty scale is unchanged (flat 1.5 max; bounty rescaling is
  calculus/physics only). With Fix 2, prices stay near 1.0-1.4, so
  a dominating candidate's profit stays positive (~0.3-0.5) without
  touching the bounty.
- No pad is introduced anywhere (v1 already closed that hole).

Usage:
  PYTHONHASHSEED=0 python3 code_loop_v2.py [--rounds 6]
      [--seeds 11,22] [--clean C1] [--family mixed]
      [--out code_loop_v2_results.json]
Writes code_loop_v2_results.json.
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
from code_abc_tournament import (
    code_bounty, code_gate, evaluate_code_candidate)
from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_loop import (
    CodeLoopBank, MIN_COMBO_LEN, MIN_FIRE_RATE, record_bank_round,
    _phase_accuracy, measured_best_idx, rank_profit)
from code_loop import BANKABLE_MOVES, HELD_OUT_ID
from code_marketplace import CodeMarketplace, features_for_candidate
from code_mutation import (
    CROSSOVER, apply_move_sequence, chain_variants,
    code_macro_variants, code_micro_batch)
from code_simplify_bank import SimplifyBank
from code_simplify_moves import ALL_MOVE_NAMES

# ---------------------------------------------------------------- constants

N_ROUNDS = int(os.environ.get("CODE_LOOP_V2_ROUNDS", 6))
SEEDS = [11, 22]
RESULTS = os.path.join(HERE, "code_loop_v2_results.json")

# V1 baseline, grounded in code_loop_results.json (not the brief's
# "~6-16/round" batch-cap figure: actual v1 recordings = evaluated
# variants = 58 total, 4.83/round).
V1_BASELINE = {
    "mean_accuracy": 0.778,
    "lean_gate_pass": "7/12",
    "mean_lean_profit": -0.9,
    "loop_bank_fills": {"11": 0, "22": 0},
    "total_recordings": 58,
    "mean_recordings_per_round": 4.83,
    "total_usage_increments": 66,
    "rounds": 6, "seeds": [11, 22],
}

# Fallback chain search: exhaustive pairs/triples are at most ~50
# on these bases; 500 returns all of them (chain_variants caps).
CHAIN_SEARCH_MAX = 500


# ---------------------------------------------------------------- evaluation (FIX 2)


def evaluate_mp_v2(prog, base, seq, market):
    """evaluate + read-only pricing. Identical to code_loop.evaluate_mp
    EXCEPT nothing is recorded: avg_cost / profit are computed from
    the market's CURRENT prices. The caller records only the phase
    winner afterwards (record_winner). Returns the same dict shape
    as v1's evaluate_mp (minus the recording side effect)."""
    vec = complexity_vector(prog)
    ok, why = code_gate(base, prog)
    improves = dominates(vec, complexity_vector(base)) if ok else False
    bounty = code_bounty(ok, improves)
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


def record_winner(champ, market):
    """Record ONLY the phase winner's sequence, once. Returns 1 if
    something was recorded, else 0. This is the whole of FIX 2's
    market movement (plus nothing else in this module records)."""
    if champ is None:
        return 0
    market.record(tuple(champ["seq"]))
    return 1


# ---------------------------------------------------------------- phases (FIX 2)


def micro_phase_v2(base, rng, rno, bank, market):
    """Free variants from base, ranked by HIGHEST profit on read-only
    prices; only the winner is recorded. Returns
    (evals, champ_or_None, accuracy, n_recorded)."""
    k = 16 if rno == 1 else 12
    batch = code_micro_batch(base, rng, k, bank)
    evals = [evaluate_mp_v2(prog, base, seq, market)
             for prog, seq in batch]
    eligible = [i for i, v in enumerate(evals) if v["gate_pass"]]
    champ = None
    if eligible:
        champ = min(eligible, key=lambda i: rank_profit(evals[i]))
    champ_ev = evals[champ] if champ is not None else None
    n_recorded = record_winner(champ_ev, market)
    return evals, champ_ev, _phase_accuracy(evals, eligible, champ), \
        n_recorded


def macro_phase_v2(base, bank, market):
    """Single-macro variants only, ranked by HIGHEST profit on
    read-only prices; only the winner is recorded. Returns
    (evals, champ_or_None, accuracy, n_recorded)."""
    variants = code_macro_variants(base, bank)
    evals = [evaluate_mp_v2(prog, base, seq, market)
             for prog, seq, _name in variants]
    eligible = [i for i, v in enumerate(evals) if v["gate_pass"]]
    champ = None
    if eligible:
        champ = min(eligible, key=lambda i: rank_profit(evals[i]))
    champ_ev = evals[champ] if champ is not None else None
    n_recorded = record_winner(champ_ev, market)
    return evals, champ_ev, _phase_accuracy(evals, eligible, champ), \
        n_recorded


# ---------------------------------------------------------------- crunch (FIX 1)


def _is_pure_combo(seq):
    """A pure move combo: len >= 2, >= 2 distinct move types, no
    CROSSOVER, every item a stock code move."""
    seq = tuple(seq)
    if len(seq) < MIN_COMBO_LEN:
        return False
    if CROSSOVER in seq:
        return False
    if any(item not in ALL_MOVE_NAMES for item in seq):
        return False
    return len(set(seq)) >= 2


def _verify_combo(seq, base, held_out_prog):
    """v1's verification, unchanged: the sequence must reproduce the
    champion exactly on the base, fire (gate-pass AND dominate) on
    the base, and be checked on the held-out program with
    fire_rate >= MIN_FIRE_RATE and no kills (a gate failure anywhere
    is a kill; a held-out 'no site' is not a kill, it just does not
    fire). Returns (ok, detail_dict) where detail has fire_rate,
    punch, reason and per-probe detail when ok (or when it failed
    for a reportable reason)."""
    seq = tuple(seq)
    repro = apply_move_sequence(base, seq)
    if repro is None:
        return False, {"reason": "sequence does not apply to the base",
                       "candidate": list(seq), "fire_rate": None,
                       "punch": None}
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
            return False, {"reason": f"kill on {label} (gate failed)",
                           "candidate": list(seq),
                           "fire_rate": round(fires / 2, 2),
                           "punch": None, "detail": detail}
    fire_rate = fires / 2
    if fire_rate < MIN_FIRE_RATE:
        return False, {"reason": f"fire_rate {fire_rate:.2f} < "
                                 f"{MIN_FIRE_RATE:.2f}",
                       "candidate": list(seq),
                       "fire_rate": round(fire_rate, 2),
                       "punch": None, "detail": detail}
    return True, {"fire_rate": round(fire_rate, 2),
                  "punch": round(len(seq) * fire_rate, 2),
                  "detail": detail}


def _best_key(cand):
    """Best verified combo first: highest fire_rate, then smallest
    result size, then longest sequence, then sequence order."""
    return (-cand["fire_rate"], cand["size"], -len(cand["seq"]),
            tuple(cand["seq"]))


def crunch_v2(micro_evals, base, held_out_prog, bank, rno, rng):
    """Crunch for v2 (FIX 1). Step A scans every micro evaluation
    for a qualifying pure combo; Step B, only if Step A verifies
    nothing, searches chains generated directly from the base.
    Banks at most one combo (the best verified one). Returns a dict
    with v1's keys (name, reason, candidate, fire_rate, punch) plus
    v2 extras: source ('micro-batch' / 'chain-search' / None),
    candidates_considered, verified, and the full verified list's
    best-first order is implicit in the banked choice."""
    # Step A: qualifying combos among the micro evaluations.
    seen_seqs = set()
    candidates = []  # (seq, size, prog_render)
    for ev in micro_evals:
        seq = tuple(ev["seq"])
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        if not _is_pure_combo(seq):
            continue
        if not (ev["gate_pass"] and ev["improves"]):
            continue
        # Reproduction check against this evaluation's program.
        repro = apply_move_sequence(base, seq)
        if repro is None or render(repro) != ev["render"]:
            continue
        candidates.append({"seq": seq, "size": ev["size"],
                           "render": ev["render"]})
    source = "micro-batch"
    # Step B: fallback — chains generated directly from the base.
    if not candidates:
        source = "chain-search"
        for child, seq in chain_variants(base, rng,
                                         max_chains=CHAIN_SEARCH_MAX):
            seq = tuple(seq)
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            if not _is_pure_combo(seq):
                continue
            ok, _ = code_gate(base, child)
            if not ok:
                continue
            if not dominates(complexity_vector(child),
                             complexity_vector(base)):
                continue
            candidates.append({"seq": seq,
                               "size": complexity_vector(child)[0],
                               "render": render(child)})
    n_considered = len(candidates)
    if not candidates:
        return {"name": None,
                "reason": "no qualifying combo in micro batch or "
                          "chain search (no dominating pure combo of "
                          "len>=2 with >=2 move types)",
                "candidate": None, "fire_rate": None, "punch": None,
                "source": source, "candidates_considered": 0,
                "verified": 0}
    verified = []
    first_failure = None
    for cand in candidates:
        ok, det = _verify_combo(cand["seq"], base, held_out_prog)
        if ok:
            verified.append({"seq": cand["seq"], "size": cand["size"],
                             "fire_rate": det["fire_rate"],
                             "punch": det["punch"],
                             "detail": det["detail"]})
        elif first_failure is None:
            first_failure = det
    if not verified:
        reason = (first_failure or {}).get("reason",
                                           "no candidate verified")
        return {"name": None, "reason": reason,
                "candidate": (list(candidates[0]["seq"])
                              if candidates else None),
                "fire_rate": (first_failure or {}).get("fire_rate"),
                "punch": None, "source": source,
                "candidates_considered": n_considered, "verified": 0}
    verified.sort(key=_best_key)
    for cand in verified:
        name, evicted = bank.add(cand["seq"], cand["punch"],
                                 cand["fire_rate"], rno)
        if name is not None:
            return {"name": name, "expansion": list(cand["seq"]),
                    "expanded_len": len(cand["seq"]),
                    "fire_rate": cand["fire_rate"],
                    "punch": cand["punch"], "evicted": evicted,
                    "reason": None, "detail": cand["detail"],
                    "source": source,
                    "candidates_considered": n_considered,
                    "verified": len(verified)}
    best = verified[0]
    return {"name": None,
            "reason": "verified but not banked (already known / cap / "
                      "beaten by worst punch)",
            "candidate": list(best["seq"]),
            "fire_rate": best["fire_rate"], "punch": best["punch"],
            "source": source, "candidates_considered": n_considered,
            "verified": len(verified)}


# ---------------------------------------------------------------- run


def run_seed_v2(seed, rounds, clean, family, verbose=True):
    """One full v2 loop for one seed. Returns (records, summary)."""
    bloated, _clean = generate_challenge(clean, family, seed)
    original_base = bloated
    held_out_prog, _ = generate_challenge("C1", "heldout_unused", 999)
    market = CodeMarketplace()
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    simplify_bank = SimplifyBank()
    rng = random.Random(seed)
    base = bloated
    records = []
    total_recordings = 0
    t0 = time.time()
    for rno in range(1, rounds + 1):
        pre_base = base
        # 1. micro (free, rank by highest profit, record winner only)
        micro_evals, micro_champ, micro_acc, micro_rec = micro_phase_v2(
            base, rng, rno, bank, market)
        if micro_champ is None:
            micro_rec_dict = {"champ": None, "champ_seq": None,
                              "champ_bounty": None, "champ_avg_cost": None,
                              "champ_profit": None, "champ_size": None,
                              "champ_items": None,
                              "champ_uses_crunch": False,
                              "champ_crunch_items": [],
                              "variants": len(micro_evals), "eligible": 0,
                              "accuracy": None}
            crunch_rec = {"name": None, "reason": "no micro champion",
                          "candidate": None, "fire_rate": None,
                          "punch": None, "source": None,
                          "candidates_considered": 0, "verified": 0}
        else:
            mseq = tuple(micro_champ["seq"])
            crunch_items = [it for it in mseq if it in bank.entries]
            micro_rec_dict = {"champ": micro_champ["render"],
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
            # 2. crunch: whole micro batch, then chain search
            crunch_rec = crunch_v2(micro_evals, base, held_out_prog,
                                   bank, rno, rng)
        # 3. macro (single macros only, rank by highest profit,
        #    record winner only)
        macro_evals, macro_champ, macro_acc, macro_rec_n = macro_phase_v2(
            base, bank, market)
        record_bank_round(base, macro_evals, simplify_bank,
                          held_out_prog, family,
                          f"{family}/{clean}/s{seed}", rno)
        if macro_champ is None:
            macro_rec_dict = {"champ": None, "champ_seq": None,
                              "champ_bounty": None, "champ_avg_cost": None,
                              "champ_profit": None, "champ_size": None,
                              "variants": len(macro_evals), "eligible": 0,
                              "accuracy": None}
        else:
            macro_rec_dict = {"champ": macro_champ["render"],
                              "champ_seq": list(macro_champ["seq"]),
                              "champ_bounty": macro_champ["bounty"],
                              "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                              "champ_profit": round(macro_champ["profit"], 2),
                              "champ_size": macro_champ["size"],
                              "variants": len(macro_evals),
                              "eligible": sum(1 for v in macro_evals
                                              if v["gate_pass"]),
                              "accuracy": macro_acc}
        round_recordings = micro_rec + macro_rec_n
        total_recordings += round_recordings
        # 4. advance (unchanged from v1)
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
            "micro": micro_rec_dict,
            "crunch": crunch_rec,
            "macro": macro_rec_dict,
            "base_next": render(base),
            "base_next_vector": list(complexity_vector(base)),
            "advanced_via": via,
            "recordings": round_recordings,
            "recordings_micro": micro_rec,
            "recordings_macro": macro_rec_n,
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
        "total_recordings": total_recordings,
        "mean_recordings_per_round": round(total_recordings / rounds, 2)
                                     if rounds else None,
        "recordings_per_round": [r["recordings"] for r in records],
        # Usage increments (sum of winner sequence lengths recorded)
        # — the second way of counting market movement, for a fair
        # comparison with v1's 66 total increments.
        "total_usage_increments": sum(market.usage.values()),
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
              f"recordings={total_recordings} "
              f"({summary['mean_recordings_per_round']}/round) "
              f"final_gate={final_gate} ({secs}s)", flush=True)
        for rec in records:
            print(f"  round {rec['round']}: micro champ "
                  f"{rec['micro']['champ_seq']} "
                  f"profit={rec['micro']['champ_profit']} "
                  f"acc={rec['micro']['accuracy']} "
                  f"| crunch={rec['crunch']['name']} "
                  f"({rec['crunch']['reason'] or 'banked'}; "
                  f"src={rec['crunch'].get('source')} "
                  f"considered={rec['crunch'].get('candidates_considered')} "
                  f"verified={rec['crunch'].get('verified')}) "
                  f"| macro champ {rec['macro']['champ_seq']} "
                  f"profit={rec['macro']['champ_profit']} "
                  f"acc={rec['macro']['accuracy']} "
                  f"via={rec['advanced_via']} "
                  f"recordings={rec['recordings']}", flush=True)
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
        "recordings": rec["recordings"],
        "recordings_micro": rec["recordings_micro"],
        "recordings_macro": rec["recordings_macro"],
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
    ap.add_argument("--out", default="code_loop_v2_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_accs = []
    lean_gate_total = lean_gate_n = 0
    lean_profits = []
    total_recordings = 0
    runs = []
    for seed in seeds:
        records, summary = run_seed_v2(seed, args.rounds, args.clean,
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
        total_recordings += summary["total_recordings"]
    n_rounds = args.rounds * len(seeds)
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
        "total_recordings": total_recordings,
        "mean_recordings_per_round": round(total_recordings / n_rounds, 2)
                                     if n_rounds else None,
        "total_usage_increments": sum(
            r["summary"]["total_usage_increments"] for r in runs),
    }
    print(f"SUMMARY: {overall}", flush=True)
    print(f"V1 BASELINE: {V1_BASELINE}", flush=True)
    out = {"method": {
        "rule": "micro (free variants) and macro (single macros only) "
                "ranked by HIGHEST profit = code bounty - avg_cost "
                "via CodeMarketplace, priced READ-ONLY during "
                "evaluation; only each phase's winner is recorded "
                "(<=2 recordings/round). Crunch banks the best "
                "verified pure move combo (len>=2, >=2 move types, "
                "fire_rate>=0.5 on base + held-out, no kills) found "
                "anywhere in the micro batch, else in an exhaustive "
                "chain search from the round base — at most one per "
                "round, cap 8, evict worst punch. Gate (behavior + "
                "scope) unchanged; no pad anywhere.",
        "fix1": "crunch scans the whole micro batch (Step A) and "
                "falls back to an exhaustive chain search "
                "(Step B); length-1 sequences are NOT banked (a "
                "single move is already a stock macro).",
        "fix2": "record-only-winners: evaluate_mp_v2 prices "
                "read-only; record_winner records the phase winner "
                "once. Feature reads never record.",
        "accuracy": "per phase, 1.0 iff the profit winner is also "
                    "the Pareto/lowest-N measured-best.",
        "rounds": args.rounds, "seeds": seeds,
        "comparison_baseline": "code loop v1 "
                               "(code_loop_results.json): mean_accuracy "
                               "0.778, lean_gate 7/12, mean_lean_profit "
                               "-0.9, loop bank 0/8 both seeds, 58 "
                               "recordings total (4.83/round).",
    }, "seeds": seeds, "rounds": args.rounds, "clean": args.clean,
        "family": args.family, "runs": runs, "summary": overall,
        "v1_baseline": V1_BASELINE}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
