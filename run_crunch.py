#!/usr/bin/env python3
"""Crunch run: micro (free) -> crunch micro champion into ONE macro ->
macro (single-macro champion) -> advance.

Adrian's design: in micro the model can use as many sequences as it
wants; by macro it must use ONE sequence, a crunched-down version of a
long sequence. Long sequence -> one macro -> longer sequence -> bigger
macro. The progression is the point.

Reuses (imported, not copied): macro_bank.py (mining + verification)
and run_macro_bank.py (the ranking rule, the probe sets, the held-out
readout). The yardstick, detectors, moves, mutation, ledger and trials
are untouched.

Rule (both phases, the macro-bank rule): least bounty among
gate-passers; the champion must carry >= 1 macro that FIRES (all its
singles run and each changes the equation) on >= 3 of the 6 gate
probes; ties by punch DESC (new forms reached), then fewer items.
NOTE (yardstick consequence, checked): a single-macro sequence has
exactly 1 operation type, and COMPLEX needs >= 2 types, so a single
macro can NEVER be complex and NEVER earns bounty (bounty is always
0). In the macro phase the ranking therefore reduces to punch DESC
(most changing steps) among gate-passing, firing single macros.

Crunch step: the micro champion's dense prefix (macro_bank's mining:
the leading run where every step changes the equation; the prefix
length is the 3rd-largest fired_prefix across the 6 gate probes,
i.e. it holds on >= 3 probes), capped at MAX_COMBO singles, verified
with macro_bank's verification (fire_rate >= 0.5, >= 2 move types,
padding capped at 1 per 3 singles, any kill rejects it). If it
verifies it is banked as CRUNCH<n> and installed into moves.MACROS
(in-memory only, uninstalled at the end of the run). If it does not
verify, no crunch that round (recorded plainly).

Bank: fresh empty MacroBank (prefix CRUNCH) per (line, seed) run;
stock macros only at the start. It accumulates the crunched macros
across the 6 rounds of that run, so later micros can use them.
"""
import json, os, random, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

from macro_bank import MAX_COMBO, MIN_COMBO, MacroBank, combo_ok_shape, verify_combo
from moves import MACROS, expand_sequence
from mutation import SEED_M0
from run_design_b import LEXICON_BASE, build_probes
from run_macro_bank import (
    BANK_MIN_FIRE, MACRO_MIN_PROBES, PROBE_ORDER, batch, evaluate,
    held_out, held_out_probes, rank,
)

RESULTS = os.path.join(HERE, "crunch_results.json")
REPORT = os.path.join(HERE, "crunch_report.md")

N_ROUNDS = 6
SEEDS = [11, 22, 33, 44, 55]
BASES = {"m0": tuple(SEED_M0), "l0": tuple(LEXICON_BASE)}
STOCK_MACROS = ("MACRO2", "MACRO3", "MACRO4", "MACRO5", "MACRO6", "MACRO7", "MACRO8", "MACRO9", "MACRO10", "MACRO11", "MACRO12")


def crunch_micro_champ(micro_champ, probes, bank, rno):
    """Crunch the micro champion's dense prefix into one macro.
    Returns a dict describing the crunch (name set only if banked)."""
    seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(seq))
    L = min(micro_champ["prefix"], len(ex), MAX_COMBO)
    if L < MIN_COMBO:
        return {"name": None, "reason": f"prefix too short (L={L})",
                "candidate": None, "fire_rate": None, "punch": None}
    cand = tuple(ex[:L])
    if not combo_ok_shape(cand):
        return {"name": None,
                "reason": "shape rejected (padding/type/length)",
                "candidate": list(cand), "fire_rate": None, "punch": None}
    v = verify_combo(cand, {p: probes[p] for p in PROBE_ORDER})
    if v["kills"] > 0:
        return {"name": None, "reason": f"kill in verification ({v['kills']} kills)",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    # New-move exception: a combo containing a Batch 2/3 single only
    # needs to fire on >=1 gate probe (min_fire 1/7, returned by
    # verify_combo); otherwise the floor is BANK_MIN_FIRE (0.5).
    min_fire = v.get("min_fire", BANK_MIN_FIRE)
    if v["fire_rate"] < min_fire:
        return {"name": None,
                "reason": f"fire_rate {v['fire_rate']:.2f} < {min_fire:.2f}",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    name = bank.add(cand, v["punch"], v["fire_rate"], rno)
    if name is None:
        return {"name": None,
                "reason": "verified but not banked (already known / cap)",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    return {"name": name, "expansion": list(cand), "expanded_len": len(cand),
            "fire_rate": round(v["fire_rate"], 2), "punch": round(v["punch"], 2),
            "reason": None}


def micro_phase(base, probes, rng, rno, bank):
    """Free variants from base; pick the micro champion by the rule."""
    k = 16 if rno == 1 else 12
    variants = [evaluate(s, probes) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=lambda v: rank(v, "bank"))
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase(probes, bank):
    """Single-macro variants only: one macro item each, drawn from the
    stock macros + the banked/crunched macros. Rank by the rule."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate((name,), probes) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=lambda v: rank(v, "bank"))
    champ = cands[0] if cands else None
    return variants, champ


def run_line(line, seed, probes, held):
    bank = MacroBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    base = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # 1. micro
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno, bank)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_expanded_len": None,
                             "champ_bounty": None, "champ_punch": None,
                             "champ_items": None, "champ_uses_crunch": False,
                             "champ_crunch_items": [], "variants": len(micro_vars),
                             "eligible": 0}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None, "punch": None}
            else:
                mseq = tuple(micro_champ["seq"])
                crunch_items = [it for it in mseq if it in bank.entries]
                micro_rec = {"champ": list(mseq),
                             "champ_expanded_len": len(expand_sequence(list(mseq))),
                             "champ_bounty": micro_champ["bounty"],
                             "champ_punch": micro_champ["punch"],
                             "champ_items": len(mseq),
                             "champ_uses_crunch": bool(crunch_items),
                             "champ_crunch_items": crunch_items,
                             "variants": len(micro_vars),
                             "eligible": sum(1 for v in micro_vars
                                             if v["gate"] and v["macro_gate"])}
                # 2. crunch
                crunch_rec = crunch_micro_champ(micro_champ, probes, bank, rno)
            # 3. macro (single macros only)
            macro_vars, macro_champ = macro_phase(probes, bank)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_expansion": None,
                             "champ_expanded_len": None, "champ_bounty": None,
                             "champ_punch": None, "champ_fires_probes": None,
                             "variants": len(macro_vars), "eligible": 0}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {"champ": mname,
                             "champ_expansion": list(expand_sequence([mname])),
                             "champ_expanded_len": len(expand_sequence([mname])),
                             "champ_bounty": macro_champ["bounty"],
                             "champ_punch": macro_champ["punch"],
                             "champ_fires_probes": sum(
                                 1 for p in PROBE_ORDER
                                 if macro_champ["per"][p]["macro"] >= 1),
                             "variants": len(macro_vars),
                             "eligible": sum(1 for v in macro_vars
                                             if v["gate"] and v["macro_gate"])}
            # 4. advance
            if macro_champ is not None:
                base = (macro_champ["seq"][0],)
                via = "macro"
            elif micro_champ is not None:
                base = tuple(micro_champ["seq"])
                via = "micro-fallback"
            else:
                via = "none"
            rounds.append({"round": rno, "micro": micro_rec, "crunch": crunch_rec,
                           "macro": macro_rec, "base_next": list(base),
                           "advanced_via": via})
        final = held_out(base, bank, held)
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_macro_champ": list(base), "bank": bank.snapshot(),
                "held_out": final}
    finally:
        bank.uninstall()


def main():
    t0 = time.time()
    probes = build_probes()
    held = held_out_probes()
    out = [run_line(line, s, probes, held) for s in SEEDS for line in ("m0", "l0")]
    json.dump({"method": {
        "rule": "macro-bank rule: least bounty among gate-passers; champion must carry >=1 macro firing on >=3 of 6 gate probes; ties punch DESC, then fewer items",
        "gate_probes": list(PROBE_ORDER),
        "wall_readout": "C6b",
        "held_out_probes": 8,
        "rounds": N_ROUNDS, "seeds": SEEDS,
        "bases": {k: list(v) for k, v in BASES.items()},
        "crunch": "micro champion dense prefix (3rd-largest fired_prefix), capped at MAX_COMBO singles, verified fire_rate>=0.5, >=2 types, padding<=len//3, no kills; banked as CRUNCH<n>, empty start, cap 8",
        "macro_phase": "single-macro variants only (stock + banked/crunched), ranked by the same rule; note: a single macro has 1 type so it can never be complex/bounty, ranking reduces to punch DESC",
        "note": "no existing code modified; crunched macros registered in-memory into moves.MACROS only, uninstalled per run",
    }, "runs": out}, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out:
        h = r["held_out"]
        print(f"{r['line']:3s} s={r['seed']} final_macro_champ={r['final_macro_champ']} "
              f"bank={sorted(r['bank'])} held pass={h['champ_pass']:.2f} "
              f"macro_fires={h['champ_macro_fires']:.2f}")


if __name__ == "__main__":
    main()
