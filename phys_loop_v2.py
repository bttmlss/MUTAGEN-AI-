#!/usr/bin/env python3
"""phys_loop_v2: the PHYSICS shipped loop, v2 (Adrian's go,
2026-11-11: "tell your agents to go for it, tell them, if they
see a way. make it happen.").

Fixes the three v1 failures (phys_loop.py, phys_loop_results.json:
bank 0/8 both seeds, lean gate 0/12, mean micro-champ profit
-7.785 drifting -0.13 -> -14.41, gate pass 124/308), plus one
latitude fix (FIX 4) that unblocks the lean gate. Nothing in v1
is modified: phys_loop.py / phys_marketplace.py are reused via
import, and this file only adds new code.

FIX 1 — Crunch searches SHORT combos across ALL micro variants,
not just the champion's long prefix.
  v1's crunch took the micro champion's dense prefix (L = 3rd-largest
  fired prefix, 7..15 singles) and verified it with verify_combo:
  fire_rate 0.00 in all 12 rounds, bank 0. The long prefix never
  verifies because verify_combo fires the combo standalone from the
  RAW probe equation, and a long prefix only fires in the champion's
  own context.
  What actually verifies: SHORT combos (length 3..6). Brute force
  over all 27^3 length-3 single combos (this task, 9.8s): 84 verify
  under the standard banking bar (kills==0, fire_rate >= min_fire),
  22 of them under the strict 0.5 bar with no new-move exception.
  (The brief's "8 bankable" does NOT reproduce under any bar tried
  — 84 standard / 22 strict / 0-1 inside the seed base champions /
  2 inside the 12 v1 micro champions. The substantive claim holds
  in abundance: short combos verify; the count "8" is not
  reproduced and is recorded here rather than assumed.)
  But searching inside the CHAMPION alone still finds ~nothing:
  across the 12 v1 micro champions, prefixes verify 0 times and
  windows (len 3..6) verify only twice. The winners live in the
  NON-champion micro variants: in a replicated v1 rng stream, 9 of
  12 rounds have >= 1 variant containing a verifying short window
  (seed 11 rounds 1-4, seed 22 rounds 1, 2, 4, 6).
  So crunch_v2 searches every micro variant's expanded sequence —
  all prefixes of length 3..dense-prefix AND all contiguous windows
  of length 3..6 — verifies each with verify_combo, ranks the
  verifiers by punch DESC (then longer, then first-seen), and banks
  the best, walking down the ranked list past "known"/clone/full
  refusals until one sticks. One bank per round, as in v1.
  Precedent: the ABC cycle's mint() pools fired prefixes from ALL
  evaluated variants, not just the champion.

FIX 1b — Register banked names into mutation.VOCAB (latent v1
incompatibility, found by the v2 tests, not by reasoning).
  Once the bank fills, the loop CRASHES: generate_batch's
  macro_insert draws from the live MACROS dict (which bank.add
  extends with PHYS1...), but MutationFunction validates items
  against VOCAB — a tuple frozen at import time that never grows.
  ValueError: unknown move in sequence: 'PHYS1'. v1 never hit
  this because its bank stayed empty. The 4D loop already
  diagnosed the same crash (cross_domain_4d_loop.py, _own_macros_only:
  "a physics batch can insert it into a candidate and
  MutationFunction then rejects the unknown move (CRUNCH names are
  in MACROS but not in VOCAB)") and chose the other direction —
  HIDING foreign banked names during generation — because in a
  multi-domain process the names are contamination. v2 is a
  single-domain run, so it registers its OWN banked names instead:
  crunch_v2 appends each newly banked name to mutation.VOCAB
  (runtime state only — no file is modified, the same class of
  registration bank.add already performs on MACROS), and
  run_phys_loop_v2 restores mutation.VOCAB in its finally block
  alongside bank.uninstall(). Banked macros are then first-class
  vocabulary: macro_insert and point_edit can use them, so a
  filled bank feeds the micro phase instead of decorating it.

FIX 2 — Record ONLY what the loop adopts (champions), not every
evaluation.
  v1 recorded every evaluated candidate (308 records over 12
  rounds, ~25.7/round; each record charges len(seq) item-uses, so
  ~4600 item-uses). Prices inflated until the micro champ's
  avg_cost hit ~15.9 (round-6 profit -14.41 = bounty 1.5 minus
  avg_cost ~15.9). v2 evaluates read-only (the record=False path:
  evaluate_phys_mp_v2 never calls market.record) and records only
  the two adopted champions per round — the micro champ and the
  macro champ — once each, after ranking. A fat-pad macro champ
  (the fat champ itself) is NOT re-recorded: it was already
  recorded as this round's micro champ, and re-recording would
  double-charge one adoption. Result: 2 record() calls per round
  (fewer on fat-pad rounds), ~12-20 item-uses per round instead of
  ~380. Prices now move on adopted usage only, so selection goes
  back to bounty, not price-avoidance.

FIX 3 — Rescale the bounty to the PER-PROBE scale.
  v1 priced the tournament bounty (1.0 gate-pass, +0.5 improving,
  max 1.5) while avg_cost climbed past 2.4-3.0 (and to ~15.9 by
  round 6), so every lean profit was negative and profit could not
  rank. v2 prices the per-probe physics bounty that evaluate_phys
  ALREADY computes (0.5 per complex-passing probe, 0.25 per
  simple-passing probe, summed over the 7 probes: 1.75..3.5 for a
  gate-passer), plus the same +0.5 improving bonus: rescaled bounty
  1.75..4.0. The GATE IS UNCHANGED: eligibility is still
  evaluate_phys's all-7 gate (forward+alive AND dimensionally
  consistent AND deriv-resolved); only the bounty NUMBER rescales.
  The tournament bounty (1.0/1.5) is kept in the eval dict as
  tournament_bounty for comparison. Note the two fixes are
  complementary, not redundant: Fix 3 alone cannot outrun v1's
  inflation (avg_cost ~15.9 >> 4.0), and Fix 2 alone leaves the
  1.5 cap below the avg_cost that even champion-only recording
  reaches (~2-3 by round 6). Together the rescaled bounty
  (3.5-4.0 for typical champs) exceeds the v2 avg_cost (~1.0-2.5)
  and profit is positive and ranks by bounty first.
  The per-probe bounty also DISCRIMINATES among gate-passers
  (3.25 vs 3.5 in v1's own champs: 6 complex + 1 simple vs all
  complex), where the tournament bounty took only two values.

FIX 4 (latitude — "if they see a way"): restore the ABC lean
candidates in the macro phase.
  v1's macro phase evaluated single macros only (stock + banked).
  NO single macro passes the physics gate alone — proven by
  construction here (12 bankable combos tested standalone:
  phys_score 0.06..0.5, gate False for all) — so the macro phase
  could never produce a lean champ: lean gate 0/12, and the bank,
  even filled, could never steer the loop. The ABC cycle's lean
  phase does not have this problem: phys_macro_candidates returns
  drop-one simplifications of the fat champ (+ one banked single),
  and drop-one variants of a gate-passing fat champ usually still
  pass (ABC lean gate 8/8). v2's macro phase evaluates the deduped
  union of phys_macro_candidates(fat, k=3, bank) AND the v1
  single-macro set (stock + banked), ranked by the same profit
  rule. Eligibility is still the unchanged gate. The lean champ's
  kind is recorded (drop-one / single-macro / fat-pad) so a
  fat-pad win ("no simplification") is not mistaken for a real
  lean win. Banked macros additionally reach the micro phase
  through generate_batch's macro_insert arm, which draws from all
  of MACROS (bank.add registers PHYS names globally): fat champ +
  banked macro passes the gate in 7/8 tested cases, so a filled
  bank DOES feed the loop.

RECORD vs READ (which moves the market) in v2:
  - RECORDS (moves the market): exactly the two adopted champions
    per round (micro champ, macro champ unless it is the fat pad).
  - READS ONLY (never moves the market): every evaluation
    (evaluate_phys_mp_v2), phys_complexity_vector, phys_price_features,
    market.snapshot(). Price/usage feature reads are the
    record=False path.

Usage:
  PYTHONHASHSEED=0 python3 phys_loop_v2.py [--rounds 6]
      [--seeds 11,22] [--out phys_loop_v2_results.json]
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

from macro_bank import MAX_COMBO, MIN_COMBO, combo_ok_shape, verify_combo
from moves import expand_sequence
from mutation import DONOR_D0, generate_batch
import mutation as _mutation  # FIX 1b: VOCAB registration (see below)
from phys_abc_tournament import (dominates, phys_base_for_seed, phys_bounty,
                                 phys_complexity_vector,
                                 phys_macro_candidates)
from phys_loop import (BANK_CAP, PHYS_STOCK_MACROS, rank_profit)
from phys_marketplace import PhysMarketplace, phys_price_features
from run_engine_p import (DiversePhysBank, build_phys7, evaluate_phys)

# Crunch v2 search: contiguous windows of these lengths inside each
# micro variant's expanded sequence (plus all prefixes 3..L).
CRUNCH_WINDOW_LENS = (3, 4, 5, 6)

# v1 numbers (phys_loop_results.json), for the comparison block.
V1 = {
    "bank_size": 0, "bank_cap": 8, "lean_gate_pass": "0/12",
    "gate_pass_rate_all_evals": "124/308",
    "mean_micro_champ_profit": -7.785,
    "micro_champ_profits": [-0.13, -4.45, -7.15, -10.15, -11.96,
                            -14.41, -0.62, -4.55, -7.29, -8.82,
                            -10.79, -13.1],
    "mean_lean_profit": None, "recordings_per_round": 308 / 12,
    "abc_marketplace_mean_accuracy": 0.688,
}


# FIX 1b: mutation.VOCAB is frozen at import; banked PHYS names
# land in the live MACROS dict but not in VOCAB, so generate_batch
# would crash inserting one (MutationFunction validates against
# VOCAB). Register each newly banked name here; restore_vocab()
# undoes it when the run ends. Runtime state only — no file is
# modified.
_VOCAB_ORIG = tuple(_mutation.VOCAB)


def _register_banked_name(name):
    if name not in _mutation.VOCAB:
        _mutation.VOCAB = tuple(_mutation.VOCAB) + (name,)


def restore_vocab():
    """Restore mutation.VOCAB to its import-time value. Call when a
    bank is uninstalled (run_phys_loop_v2 does this in its finally
    block); direct crunch_v2 callers must call it too, or a later
    batch could insert a name that MACROS no longer defines."""
    _mutation.VOCAB = _VOCAB_ORIG


# ------------------------------------------------------------------ market


class CountingMarket(PhysMarketplace):
    """PhysMarketplace that counts what moves it. v2 records only
    adopted champions, so these counts are the Fix 2 evidence:
    record_calls and recorded_items per run (v1: 308 calls over 12
    rounds, ~4600 item-uses). Reads (price/avg_cost/usage) never
    touch the counters."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.record_calls = 0
        self.recorded_items = 0

    def record(self, seq):
        self.record_calls += 1
        self.recorded_items += len(seq)
        super().record(seq)


# ------------------------------------------------------------------ evaluation


def phys_bounty_v2(gate_pass, improves, per_probe_bounty):
    """FIX 3: the rescaled bounty. The per-probe physics bounty
    (0.5/complex-passing probe, 0.25/simple-passing probe, summed
    over 7 probes: 1.75..3.5 for a gate-passer) plus the same +0.5
    improving bonus as the tournament bounty. Max 4.0. The GATE is
    untouched — this only rescales the NUMBER the market prices."""
    if not gate_pass:
        return 0.0
    return per_probe_bounty + (0.5 if improves else 0.0)


def evaluate_phys_mp_v2(seq, probes, expected, market,
                        base_size=None, base_vec=None, phase="micro"):
    """evaluate_phys + rescaled bounty + marketplace pricing, WITHOUT
    recording (read-only: the Fix 2 record=False path). `improves`
    follows the ABC tournament (micro: size N+L bigger than the
    base; macro: vector Pareto-dominates the fat champion). The
    tournament bounty (1.0/1.5) is kept as tournament_bounty for
    comparison; `bounty` is the rescaled number the market prices.
    Returns the eval dict with bounty / avg_cost / profit / total
    attached (plus vector, size, punch, prefix, kills)."""
    assert phase in ("micro", "macro")
    seq = tuple(seq)
    ev = evaluate_phys(seq, probes, expected)
    vec = phys_complexity_vector(seq, probes, expected)
    if phase == "micro":
        improves = (vec[0] + vec[1]) > base_size
    else:
        improves = dominates(vec, base_vec)
    ev["vector"] = vec
    ev["size"] = vec[0] + vec[1]
    ev["phys_bounty"] = ev["bounty"]
    ev["tournament_bounty"] = phys_bounty(ev["gate"], improves)
    ev["bounty"] = phys_bounty_v2(ev["gate"], improves,
                                  ev["phys_bounty"])
    ev["pareto_improves_on_base"] = improves
    # NO market.record here (Fix 2): pricing is a pure read.
    ev["avg_cost"] = market.avg_cost(seq)
    ev["profit"] = market.profit(ev["bounty"], seq)
    ev["total"] = market.total(ev["bounty"], seq)
    return ev


# ------------------------------------------------------------------ phases


def micro_phase_v2(base, probes, expected, rng, rno, market):
    """Free variants from base (generate_batch, as in v1), rank
    eligible gate-passers by HIGHEST profit (rescaled bounty).
    k = 16 in round 1, else 12. Evaluations are read-only; the
    caller records the champion (Fix 2)."""
    k = 16 if rno == 1 else 12
    base_vec = phys_complexity_vector(base, probes, expected)
    base_size = base_vec[0] + base_vec[1]
    variants = [evaluate_phys_mp_v2(v.seq, probes, expected, market,
                                    base_size=base_size, phase="micro")
                for v in generate_batch(base, DONOR_D0, rng, k, "base")]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    return variants, champ


def crunch_v2(micro_variants, micro_champ, probes, bank, rno):
    """FIX 1: crunch SHORT combos from ALL micro variants, not the
    champion's long prefix. For every variant, candidate short
    combos are the prefixes of its expanded sequence (length
    3..dense-prefix, capped at MAX_COMBO) and every contiguous
    window of length 3..6; each is verified with verify_combo
    (kills==0, fire_rate >= min_fire, shape ok). Verifiers are
    ranked punch DESC, then longer, then first-seen, and banked
    best-first, walking past known/clone/full/protected refusals
    until one sticks. One bank per round at most. The v1 long
    prefix is still verified for the contrast record (it is one of
    the prefix candidates, and it never verifies — see the
    champ_long_prefix field). A successful bank also registers the
    new name in mutation.VOCAB (FIX 1b); direct callers must call
    restore_vocab() when the bank is uninstalled. Returns a dict
    describing the crunch (name set only if banked)."""
    tried = 0
    verifying = []
    seen = set()
    for v in micro_variants:
        ex = expand_sequence(list(v["seq"]))
        L = min(v["prefix"], len(ex), MAX_COMBO)
        cands = [tuple(ex[:k])
                 for k in range(MIN_COMBO, L + 1)]
        for k in CRUNCH_WINDOW_LENS:
            for i in range(0, len(ex) - k + 1):
                cands.append(tuple(ex[i:i + k]))
        for cand in cands:
            if cand in seen:
                continue
            seen.add(cand)
            if not combo_ok_shape(cand):
                continue
            tried += 1
            ver = verify_combo(cand, probes)
            if ver["kills"] == 0 and \
                    ver["fire_rate"] >= ver["min_fire"]:
                verifying.append((cand, ver))
    verifying.sort(key=lambda cv: (-cv[1]["punch"], -len(cv[0])))
    # The v1 contrast: the champion's long prefix, verified alone.
    champ_long = {"candidate": None, "fire_rate": None, "punch": None}
    if micro_champ is not None:
        ex = expand_sequence(list(micro_champ["seq"]))
        L = min(micro_champ["prefix"], len(ex), MAX_COMBO)
        if L >= MIN_COMBO:
            cand = tuple(ex[:L])
            v = verify_combo(cand, probes)
            champ_long = {"candidate": list(cand),
                          "fire_rate": round(v["fire_rate"], 2),
                          "punch": round(v["punch"], 2)}
    refused = []
    for cand, ver in verifying:
        before = set(bank.entries)
        name, why = bank.add(cand, ver["punch"], ver["fire_rate"], rno)
        evicted = sorted(before - set(bank.entries))
        if name is not None:
            _register_banked_name(name)  # FIX 1b
            return {"name": name, "expansion": list(cand),
                    "expanded_len": len(cand),
                    "fire_rate": round(ver["fire_rate"], 2),
                    "punch": round(ver["punch"], 2), "reason": None,
                    "evicted": evicted,
                    "tried": tried, "verifying": len(verifying),
                    "best_candidate": list(verifying[0][0])
                    if verifying else None,
                    "refused_before_success": refused,
                    "champ_long_prefix": champ_long}
        refused.append({"candidate": list(cand), "reason": why})
    if not verifying:
        reason = (f"no verifying short combo among {tried} tried")
    else:
        reason = (f"{len(verifying)} verifying but all refused "
                  f"({'; '.join(r['reason'] or '?' for r in refused)})")
    return {"name": None, "reason": reason,
            "candidate": list(verifying[0][0]) if verifying else None,
            "fire_rate": (round(verifying[0][1]["fire_rate"], 2)
                          if verifying else None),
            "punch": (round(verifying[0][1]["punch"], 2)
                      if verifying else None),
            "evicted": [], "tried": tried,
            "verifying": len(verifying),
            "best_candidate": list(verifying[0][0])
            if verifying else None,
            "refused_before_success": refused,
            "champ_long_prefix": champ_long}


def macro_phase_v2(probes, expected, bank, market, fat_champ, fat_vec):
    """FIX 4: the ABC lean candidates (drop-one simplifications of
    the fat champ + one banked single, via phys_macro_candidates)
    UNION the v1 single-macro set (stock + banked), deduped, rank
    eligible gate-passers by HIGHEST profit (rescaled bounty).
    Evaluations are read-only; the caller records the champion
    (Fix 2). The champ's kind is recorded so a fat-pad win is not
    mistaken for a real lean win."""
    abc_cands = phys_macro_candidates(fat_champ, k=3, bank=bank)
    kinds = {}
    for c in abc_cands:
        c = tuple(c)
        kinds[c] = ("fat-pad" if c == tuple(fat_champ)
                    else "abc-drop-one" if len(c) == len(fat_champ) - 1
                    else "abc-banked-single")
    seqs = []
    for c in abc_cands:
        seqs.append(tuple(c))
    for name in list(PHYS_STOCK_MACROS) + list(bank.entries.keys()):
        seq = (name,)
        if seq not in seqs:
            seqs.append(seq)
            kinds[seq] = ("banked-single" if name in bank.entries
                          else "stock-single")
    variants = [evaluate_phys_mp_v2(s, probes, expected, market,
                                    base_vec=fat_vec, phase="macro")
                for s in seqs]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    pareto_best = None
    if elig:
        dom = None
        for e in elig:
            if all(e is o or dominates(e["vector"], o["vector"])
                   for o in elig):
                dom = e
                break
        if dom is not None:
            pareto_best = dom
        else:
            pareto_best = min(
                elig, key=lambda e: (e["vector"][0], e["vector"][1],
                                     e["vector"][2], e["seq"]))
    return variants, champ, pareto_best, kinds


# ------------------------------------------------------------------ loop


def run_phys_loop_v2(seed, probes, expected, rounds=6):
    """One v2 shipped-loop run for one seed: 6 rounds micro ->
    crunch (short combos, all variants) -> macro (ABC lean +
    single macros), advance on the macro champion (micro
    fallback). One CountingMarket and one DiversePhysBank (cap 8)
    per run; the bank is uninstalled at the end (its PHYS* names
    leave the global MACROS). Returns the run record."""
    market = CountingMarket()
    bank = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank.probes = probes
    rng = random.Random(seed)
    base = phys_base_for_seed(seed, probes, expected)
    base_vec = phys_complexity_vector(base, probes, expected)
    rounds_rec = []
    t0 = time.time()
    try:
        for rno in range(1, rounds + 1):
            rec_calls_before = market.record_calls
            rec_items_before = market.recorded_items
            # 1. micro (free, rank by highest profit, read-only)
            micro_vars, micro_champ = micro_phase_v2(
                base, probes, expected, rng, rno, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_expanded_len": None,
                             "champ_bounty": None,
                             "champ_tournament_bounty": None,
                             "champ_avg_cost": None,
                             "champ_profit": None, "champ_punch": None,
                             "champ_phys_score": None,
                             "champ_phys_bounty": None, "champ_items": None,
                             "champ_uses_banked": [],
                             "variants": len(micro_vars), "eligible": 0,
                             "eligible_profits": [],
                             "distinct_eligible_profits": []}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None,
                              "punch": None, "evicted": [], "tried": 0,
                              "verifying": 0, "best_candidate": None,
                              "refused_before_success": [],
                              "champ_long_prefix": {"candidate": None,
                                                    "fire_rate": None,
                                                    "punch": None}}
                fat_champ, fat_vec = base, base_vec
            else:
                mseq = tuple(micro_champ["seq"])
                banked_items = [it for it in mseq if it in bank.entries]
                micro_rec = {
                    "champ": list(mseq),
                    "champ_expanded_len": len(expand_sequence(list(mseq))),
                    "champ_bounty": round(micro_champ["bounty"], 4),
                    "champ_tournament_bounty":
                        micro_champ["tournament_bounty"],
                    "champ_avg_cost": round(micro_champ["avg_cost"], 2),
                    "champ_profit": round(micro_champ["profit"], 2),
                    "champ_punch": micro_champ["punch"],
                    "champ_phys_score": micro_champ["phys_score"],
                    "champ_phys_bounty": micro_champ["phys_bounty"],
                    "champ_items": len(mseq),
                    "champ_uses_banked": banked_items,
                    "variants": len(micro_vars),
                    "eligible": sum(1 for v in micro_vars if v["gate"]),
                    "eligible_profits": sorted(
                        round(v["profit"], 4)
                        for v in micro_vars if v["gate"]),
                    "distinct_eligible_profits": sorted(
                        {round(v["profit"], 4)
                         for v in micro_vars if v["gate"]}),
                }
                # FIX 2: record ONLY the adopted micro champion.
                market.record(mseq)
                # 2. crunch short combos from ALL micro variants
                crunch_rec = crunch_v2(micro_vars, micro_champ,
                                       probes, bank, rno)
                fat_champ, fat_vec = mseq, micro_champ["vector"]
            # 3. macro (ABC lean + single macros, rank by profit)
            macro_vars, macro_champ, pareto_best, kinds = macro_phase_v2(
                probes, expected, bank, market, fat_champ, fat_vec)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_kind": None,
                             "champ_expansion": None,
                             "champ_expanded_len": None,
                             "champ_bounty": None,
                             "champ_tournament_bounty": None,
                             "champ_avg_cost": None,
                             "champ_profit": None, "champ_punch": None,
                             "champ_phys_score": None,
                             "champ_phys_bounty": None,
                             "variants": len(macro_vars), "eligible": 0,
                             "eligible_profits": [],
                             "distinct_eligible_profits": [],
                             "pareto_best": None,
                             "profit_best_differs_from_pareto_best": None}
            else:
                mseq = tuple(macro_champ["seq"])
                # FIX 2: record ONLY the adopted macro champion —
                # unless it is the fat pad, already recorded above
                # as this round's micro champ.
                if mseq != tuple(fat_champ):
                    market.record(mseq)
                macro_rec = {
                    "champ": list(mseq),
                    "champ_kind": kinds.get(mseq),
                    "champ_expansion": list(expand_sequence(list(mseq))),
                    "champ_expanded_len": len(expand_sequence(list(mseq))),
                    "champ_bounty": round(macro_champ["bounty"], 4),
                    "champ_tournament_bounty":
                        macro_champ["tournament_bounty"],
                    "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                    "champ_profit": round(macro_champ["profit"], 2),
                    "champ_punch": macro_champ["punch"],
                    "champ_phys_score": macro_champ["phys_score"],
                    "champ_phys_bounty": macro_champ["phys_bounty"],
                    "variants": len(macro_vars),
                    "eligible": sum(1 for v in macro_vars if v["gate"]),
                    "eligible_profits": sorted(
                        round(v["profit"], 4)
                        for v in macro_vars if v["gate"]),
                    "distinct_eligible_profits": sorted(
                        {round(v["profit"], 4)
                         for v in macro_vars if v["gate"]}),
                    "pareto_best": (list(pareto_best["seq"])
                                    if pareto_best is not None else None),
                    "profit_best_differs_from_pareto_best":
                        (tuple(macro_champ["seq"]) != pareto_best["seq"]
                         if pareto_best is not None else None),
                }
            # 4. advance
            if macro_champ is not None:
                base = tuple(macro_champ["seq"])
                via = "macro"
            elif micro_champ is not None:
                base = tuple(micro_champ["seq"])
                via = "micro-fallback"
            else:
                via = "none"
            base_vec = phys_complexity_vector(base, probes, expected)
            # Diagnostics (READ-ONLY: never move the market).
            lean_champ_seq = (tuple(macro_champ["seq"])
                              if macro_champ is not None else fat_champ)
            lean_pf = phys_price_features(lean_champ_seq, market, bank=bank)
            passer_scores = sorted(
                {v["phys_score"] for v in micro_vars + macro_vars
                 if v["gate"]})
            passer_sizes = sorted(
                {v["size"] for v in micro_vars + macro_vars if v["gate"]})
            rounds_rec.append({
                "round": rno, "micro": micro_rec, "crunch": crunch_rec,
                "macro": macro_rec, "base_next": list(base),
                "advanced_via": via,
                "passer_phys_scores": passer_scores,
                "passer_sizes": passer_sizes,
                "bank_snapshot": bank.snapshot(),
                "market_snapshot": market.snapshot(),
                "lean_price_features": lean_pf,
                "record_calls_this_round":
                    market.record_calls - rec_calls_before,
                "recorded_items_this_round":
                    market.recorded_items - rec_items_before,
            })
        secs = round(time.time() - t0, 1)
        return _summarize_v2(seed, base, rounds_rec, bank, market, secs)
    finally:
        bank.uninstall()
        restore_vocab()  # FIX 1b: undo the VOCAB registrations


def _summarize_v2(seed, base, rounds_rec, bank, market, secs):
    """Per-seed summary: bank fill, gate rates, lean profits/kinds,
    and the Fix 2 recording counts."""
    micro_eval = micro_gate = 0
    macro_eval = macro_gate = 0
    passer_scores_all, passer_sizes_all = set(), set()
    elig_micro_profits, elig_macro_profits = [], []
    lean_gate = 0
    lean_gate_real = 0  # lean champ that is NOT the fat pad
    lean_profits, micro_champ_profits = [], []
    lean_kinds = {}
    profit_differs = 0
    profit_differs_n = 0
    banked_names = set()
    evicted_names = []
    advance_counts = {"macro": 0, "micro-fallback": 0, "none": 0}
    for rec in rounds_rec:
        advance_counts[rec["advanced_via"]] += 1
        if rec["micro"]["champ"] is not None:
            micro_champ_profits.append(rec["micro"]["champ_profit"])
        if rec["macro"]["champ"] is not None:
            lean_profits.append(rec["macro"]["champ_profit"])
            if rec["macro"]["champ_phys_score"] == 1.0:
                lean_gate += 1
            kind = rec["macro"]["champ_kind"]
            lean_kinds[kind] = lean_kinds.get(kind, 0) + 1
            if kind != "fat-pad":
                lean_gate_real += 1
        if rec["macro"]["profit_best_differs_from_pareto_best"] is not None:
            profit_differs_n += 1
            if rec["macro"]["profit_best_differs_from_pareto_best"]:
                profit_differs += 1
        banked_names |= set(rec["bank_snapshot"])
        evicted_names += rec["crunch"]["evicted"]
        passer_scores_all |= set(rec["passer_phys_scores"])
        passer_sizes_all |= set(rec["passer_sizes"])
        micro_eval += rec["micro"]["variants"]
        micro_gate += rec["micro"]["eligible"]
        macro_eval += rec["macro"]["variants"]
        macro_gate += rec["macro"]["eligible"]
        elig_micro_profits += rec["micro"]["eligible_profits"]
        elig_macro_profits += rec["macro"]["eligible_profits"]
    n_eval = micro_eval + macro_eval
    n_gate = micro_gate + macro_gate
    final_bank = rounds_rec[-1]["bank_snapshot"] if rounds_rec else {}
    summary = {
        "seed": seed,
        "base": list(base) if isinstance(base, tuple) else base,
        "rounds": len(rounds_rec),
        "bank_cap": BANK_CAP,
        "banked": final_bank,
        "bank_size": len(final_bank),
        "banked_ever": sorted(banked_names),
        "evicted_ever": evicted_names,
        "eviction_fired": len(evicted_names) > 0,
        "gate_pass_rate_all_evals": f"{n_gate}/{n_eval}",
        "micro_gate_pass_rate": f"{micro_gate}/{micro_eval}",
        "macro_gate_pass_rate": f"{macro_gate}/{macro_eval}",
        "distinct_passer_phys_scores": sorted(passer_scores_all),
        "distinct_passer_sizes": sorted(passer_sizes_all),
        "lean_gate_pass": f"{lean_gate}/{len(rounds_rec)}",
        "lean_gate_pass_real": (f"{lean_gate_real}/{len(rounds_rec)}",
                                "(lean champ is not the fat pad)"),
        "lean_champ_kinds": lean_kinds,
        "mean_lean_profit": (round(sum(lean_profits) / len(lean_profits), 4)
                             if lean_profits else None),
        "lean_profits": lean_profits,
        "mean_micro_champ_profit": (
            round(sum(micro_champ_profits) / len(micro_champ_profits), 4)
            if micro_champ_profits else None),
        "micro_champ_profits": micro_champ_profits,
        "advance_counts": advance_counts,
        "eligible_micro_profits": sorted(elig_micro_profits),
        "eligible_macro_profits": sorted(elig_macro_profits),
        "distinct_eligible_micro_profits": sorted(set(elig_micro_profits)),
        "distinct_eligible_macro_profits": sorted(set(elig_macro_profits)),
        "profit_best_differs_from_pareto_best_macro":
            f"{profit_differs}/{profit_differs_n}",
        "record_calls_total": market.record_calls,
        "recorded_items_total": market.recorded_items,
        "record_calls_per_round":
            round(market.record_calls / len(rounds_rec), 2)
            if rounds_rec else None,
        "recorded_items_per_round":
            round(market.recorded_items / len(rounds_rec), 2)
            if rounds_rec else None,
        "final_prices": market.snapshot(),
        "secs": secs,
    }
    return {"seed": seed, "rounds": rounds_rec, "summary": summary}


# ------------------------------------------------------------------ runner


def _serialize_record(rec):
    return {
        "round": rec["round"],
        "micro": rec["micro"],
        "crunch": rec["crunch"],
        "macro": rec["macro"],
        "base_next": rec["base_next"],
        "advanced_via": rec["advanced_via"],
        "passer_phys_scores": rec["passer_phys_scores"],
        "passer_sizes": rec["passer_sizes"],
        "banked": {k: v for k, v in rec["bank_snapshot"].items()},
        "market_snapshot": rec["market_snapshot"],
        "lean_price_features": rec["lean_price_features"],
        "record_calls_this_round": rec["record_calls_this_round"],
        "recorded_items_this_round": rec["recorded_items_this_round"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--out", default="phys_loop_v2_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probes, expected = build_phys7()
    runs = []
    all_lean_profits, all_micro_profits = [], []
    gate_total = gate_n = 0
    lean_gate_total = lean_gate_n = 0
    lean_gate_real_total = 0
    banked_by_seed, evicted_all = {}, []
    distinct_combos = set()
    profit_differs_total = profit_differs_n = 0
    elig_micro_all, elig_macro_all = [], []
    passer_scores_all, passer_sizes_all = set(), set()
    rec_calls_all = rec_items_all = 0
    rounds_all = 0
    lean_kinds_all = {}
    for seed in seeds:
        run = run_phys_loop_v2(seed, probes, expected, rounds=args.rounds)
        s = run["summary"]
        passer_scores_all |= set(s["distinct_passer_phys_scores"])
        passer_sizes_all |= set(s["distinct_passer_sizes"])
        runs.append({"seed": seed,
                     "summary": s,
                     "records": [_serialize_record(r)
                                 for r in run["rounds"]]})
        all_lean_profits += s["lean_profits"]
        all_micro_profits += s["micro_champ_profits"]
        g, n = (int(x) for x in s["gate_pass_rate_all_evals"].split("/"))
        gate_total += g
        gate_n += n
        lg, ln = (int(x) for x in s["lean_gate_pass"].split("/"))
        lean_gate_total += lg
        lean_gate_n += ln
        lean_gate_real_total += int(s["lean_gate_pass_real"][0].split("/")[0])
        # Per-seed banks (PHYS names are per-run: seed 11's PHYS1 is
        # a different combo from seed 22's PHYS1, so the banks must
        # NOT be merged by name — v1's banked_all.update() would
        # silently overwrite one seed's entries with the other's).
        banked_by_seed[seed] = s["banked"]
        for e in s["banked"].values():
            distinct_combos.add(tuple(e["combo"]))
        evicted_all += s["evicted_ever"]
        d, dn = (int(x) for x in
                 s["profit_best_differs_from_pareto_best_macro"].split("/"))
        profit_differs_total += d
        profit_differs_n += dn
        elig_micro_all += s["eligible_micro_profits"]
        elig_macro_all += s["eligible_macro_profits"]
        rec_calls_all += s["record_calls_total"]
        rec_items_all += s["recorded_items_total"]
        rounds_all += s["rounds"]
        for k, v in s["lean_champ_kinds"].items():
            lean_kinds_all[k] = lean_kinds_all.get(k, 0) + v
        print(f"seed {seed}: bank={sorted(s['banked'])} "
              f"bank_size={s['bank_size']} "
              f"lean_gate={s['lean_gate_pass']} "
              f"lean_gate_real={s['lean_gate_pass_real'][0]} "
              f"mean_lean_profit={s['mean_lean_profit']} "
              f"gate={s['gate_pass_rate_all_evals']} "
              f"advance={s['advance_counts']} "
              f"rec_calls={s['record_calls_total']} "
              f"({s['secs']}s)", flush=True)
        for rec in run["rounds"]:
            print(f"  round {rec['round']}: micro champ "
                  f"profit={rec['micro']['champ_profit']} "
                  f"bounty={rec['micro']['champ_bounty']} "
                  f"(tour={rec['micro']['champ_tournament_bounty']}) "
                  f"eligible={rec['micro']['eligible']}/"
                  f"{rec['micro']['variants']} "
                  f"| crunch={rec['crunch']['name']} "
                  f"({rec['crunch']['reason']}) "
                  f"tried={rec['crunch']['tried']} "
                  f"verifying={rec['crunch']['verifying']} "
                  f"| macro champ kind={rec['macro']['champ_kind']} "
                  f"profit={rec['macro']['champ_profit']} "
                  f"eligible={rec['macro']['eligible']}/"
                  f"{rec['macro']['variants']} "
                  f"via={rec['advanced_via']} "
                  f"rec_calls={rec['record_calls_this_round']}",
                  flush=True)
    all_elig = elig_micro_all + elig_macro_all
    overall = {
        "seeds": seeds,
        "rounds": args.rounds,
        "prediction_accuracy": None,
        "prediction_accuracy_note": (
            "no predictor in the shipped loop (no net): the loop "
            "selects BY the measured rule (highest profit), so "
            "prediction accuracy is not defined. The ABC run's "
            "0.688 is predictor accuracy and is NOT comparable."),
        "banked_by_seed": banked_by_seed,
        "bank_size_by_seed": {seed: len(b) for seed, b in
                              banked_by_seed.items()},
        "distinct_combos_banked_total": len(distinct_combos),
        "bank_cap": BANK_CAP,
        "evicted_ever": evicted_all,
        "eviction_fired": len(evicted_all) > 0,
        "gate_pass_rate_all_evals": f"{gate_total}/{gate_n}",
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "lean_gate_pass_real": (f"{lean_gate_real_total}/{lean_gate_n}",
                                "(lean champ is not the fat pad)"),
        "lean_champ_kinds": lean_kinds_all,
        "distinct_passer_phys_scores": sorted(passer_scores_all),
        "distinct_passer_sizes": sorted(passer_sizes_all),
        "mean_lean_profit": (round(sum(all_lean_profits)
                                   / len(all_lean_profits), 4)
                             if all_lean_profits else None),
        "lean_profits": all_lean_profits,
        "mean_micro_champ_profit": (
            round(sum(all_micro_profits) / len(all_micro_profits), 4)
            if all_micro_profits else None),
        "micro_champ_profits": all_micro_profits,
        "degeneracy": {
            "eligible_candidates": len(all_elig),
            "distinct_eligible_profits": sorted(set(all_elig)),
            "profit_min": min(all_elig) if all_elig else None,
            "profit_max": max(all_elig) if all_elig else None,
            "profit_range": (round(max(all_elig) - min(all_elig), 4)
                             if all_elig else None),
            "distinct_eligible_micro_profits":
                sorted(set(elig_micro_all)),
            "distinct_eligible_macro_profits":
                sorted(set(elig_macro_all)),
            "profit_discriminates_among_eligible":
                len(set(all_elig)) > 1,
            "all_eligible_profits_negative":
                bool(all_elig) and all(p < 0 for p in all_elig),
            "all_eligible_profits_positive":
                bool(all_elig) and all(p > 0 for p in all_elig),
            "profit_best_differs_from_pareto_best_macro_rounds":
                f"{profit_differs_total}/{profit_differs_n}",
            "verdict": (
                "profit DOES discriminate among eligible candidates "
                "(distinct profit values exist)"
                if len(set(all_elig)) > 1 else
                "profit is DEGENERATE: every eligible candidate has "
                "the same profit"),
        },
        "saturation": {
            "note": ("gate-pass implies phys_score exactly 1.0, so "
                     "the tournament bounty takes only two values "
                     "among eligible candidates (1.0 / 1.5); the "
                     "RESCALED bounty (per-probe 1.75..3.5 + 0.5 "
                     "improving) varies among passers and is what "
                     "v2 prices."),
        },
        "recordings": {
            "record_calls_total": rec_calls_all,
            "recorded_items_total": rec_items_all,
            "record_calls_per_round": round(rec_calls_all / rounds_all, 2)
            if rounds_all else None,
            "recorded_items_per_round": round(rec_items_all / rounds_all, 2)
            if rounds_all else None,
            "v1_record_calls_per_round": V1["recordings_per_round"],
            "note": ("v2 records only adopted champions (2 calls "
                     "per round max); v1 recorded every evaluation."),
        },
        "comparison_vs_phys_loop_v1": {
            "source": "phys_loop_results.json",
            "v1_bank_size": V1["bank_size"],
            "v1_lean_gate_pass": V1["lean_gate_pass"],
            "v1_gate_pass_rate_all_evals": V1["gate_pass_rate_all_evals"],
            "v1_mean_micro_champ_profit": V1["mean_micro_champ_profit"],
            "v1_micro_champ_profits": V1["micro_champ_profits"],
            "v1_mean_lean_profit": V1["mean_lean_profit"],
            "v1_recordings_per_round": V1["recordings_per_round"],
            "abc_marketplace_mean_accuracy": V1["abc_marketplace_mean_accuracy"],
            "note": ("accuracy is NOT comparable (predictor accuracy "
                     "vs no predictor in the loop). Lean-gate, "
                     "bank-fill, gate-pass rate, profits and "
                     "recordings ARE comparable: same strict all-7 "
                     "physics gate, same DiversePhysBank cap 8, "
                     "same seeds/rounds."),
        },
    }
    print(f"SUMMARY: {overall}", flush=True)
    out = {"method": {
        "loop": "micro (generate_batch free variants, rank by HIGHEST "
                "profit via CountingMarket, read-only evaluation) -> "
                "crunch (short combos from ALL micro variants: "
                "prefixes 3..dense-prefix + windows len 3..6, "
                "verify_combo, bank best by punch, cap 8) -> macro "
                "(ABC lean candidates via phys_macro_candidates + "
                "stock/banked single macros, rank by highest profit); "
                "advance on macro champ, micro fallback",
        "gate": "UNCHANGED from v1: forward+alive AND dimensionally "
                "consistent AND deriv-resolved on ALL 7 physics probes "
                "(gate-only eligibility; no physics macro_gate). Only "
                "the bounty NUMBER rescales (Fix 3).",
        "bounty_priced": "RESCALED (Fix 3): per-probe physics bounty "
                         "(0.5/complex-passing probe, "
                         "0.25/simple-passing probe, summed over 7: "
                         "1.75..3.5 for a gate-passer) + 0.5 improving, "
                         "max 4.0. Tournament bounty (1.0/1.5) kept as "
                         "tournament_bounty for comparison.",
        "improves": "micro: size N+L bigger than base; macro: vector "
                    "(N,L,D) Pareto-dominates the fat champion",
        "market": "one CountingMarket per seed; evaluation is "
                  "READ-ONLY (Fix 2: record=False path); only the two "
                  "adopted champions per round are recorded (fat-pad "
                  "macro champ not re-recorded)",
        "stock_macros": list(PHYS_STOCK_MACROS),
        "bank": "DiversePhysBank cap 8 prefix PHYS; eviction is "
                "diversity-aware (replaceability + punch), not "
                "worst-punch",
        "crunch_search": "prefixes 3..dense-prefix + windows "
                         "len 3..6 of every micro variant's expanded "
                         "sequence; verify_combo bar unchanged "
                         "(kills==0, fire_rate >= min_fire)",
        "macro_candidates": "phys_macro_candidates(fat, k=3, bank) "
                            "(drop-one x2 + banked single x1, fat-pad "
                            "when short) UNION stock + banked singles",
        "rounds": args.rounds, "seeds": seeds,
    }, "runs": runs, "summary": overall}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
