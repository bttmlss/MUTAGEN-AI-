#!/usr/bin/env python3
"""Marketplace-crunch run: the crunch structure (micro -> crunch ->
single-macro phase) with marketplace pricing and PROFIT ranking.

Adrian's corrections (2026-11-05):
- Inflation up: PRICE_STEP 0.05 -> 0.2, so spamming actually hurts.
- More bounty is NOT good. The program optimizes for LEAST bounty
  (design B). Ranking was by TOTAL = bounty + avg_cost, ASC (least
  total wins): a cheap way to get the job done, low bounty AND cheap
  moves. The champion should be a single macro (at least one macro
  move; no long sequence needed) — micro maximizes, then compresses
  into one macro combo move, least total possible.

PROFIT FLIP (2026-11-07, Adrian's go "flip the bounty from minimum
amount to maximum like we did a bit ago"): ranking is now by PROFIT
= bounty - avg_cost, HIGHEST wins (the tech-run flip). More bounty
IS good now — a higher bounty raises profit. Combined with the
expanded-types rule (single macros can be complex, bounty up to 7),
the loop now selects FOR complex macros instead of against them.

Structure per (line, seed): 6 rounds micro -> crunch -> macro.
Micro: free variants from base, rank by profit DESC. Crunch: bank the
micro champion's dense prefix as CRUNCH<n> (same as run_crunch).
Macro: single-macro variants only (stock + banked/crunched), rank by
profit DESC. Advance: macro champion (single) becomes the next base.
Gate unchanged (forward+alive on all 7 probes, >=1 macro firing on
>= MACRO_MIN_PROBES probes). Banking unchanged (mint/crunch, cap 8).

Usage: MP_SEEDS=11,22,33,44,55 MP_ROUNDS=6 python3 run_marketplace.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
Writes marketplace_results.json.
"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from marketplace import Marketplace
from moves import expand_sequence
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import (evaluate, batch, build_probes, held_out_probes,
                            PROBE_ORDER, MACRO_MIN_PROBES, MacroBank,
                            held_out)

N_ROUNDS = int(os.environ.get("MP_ROUNDS", 6))
SEEDS = [11, 22, 33, 44, 55]
RESULTS = os.path.join(HERE, "marketplace_results.json")


def evaluate_mp(seq, probes, market):
    """evaluate() + marketplace recording, avg_cost, profit, total."""
    v = evaluate(seq, probes)
    market.record(seq)
    v["avg_cost"] = market.avg_cost(seq)
    v["profit"] = market.profit(v["bounty"], seq)
    v["total"] = market.total(v["bounty"], seq)
    return v


def rank_profit(v):
    # Highest profit (bounty - avg_cost) first; ties -> more punch,
    # then fewer items. (2026-11-07 profit flip, Adrian's go.)
    return (-v["profit"], -v["punch"], len(v["seq"]))


def micro_phase(base, probes, rng, rno, bank, market):
    k = 16 if rno == 1 else 12
    variants = [evaluate_mp(s, probes, market) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase(probes, bank, market):
    """Single-macro variants only: one macro item each, stock + banked."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_mp((name,), probes, market) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    return variants, champ


def run_line(line, seed, probes, held):
    market = Marketplace()
    bank = MacroBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    base = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # 1. micro (free, rank by highest profit)
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno, bank, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_total": None,
                             "champ_profit": None,
                             "champ_punch": None, "champ_items": None,
                             "variants": len(micro_vars), "eligible": 0}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None, "punch": None}
            else:
                mseq = tuple(micro_champ["seq"])
                micro_rec = {"champ": list(mseq),
                             "champ_expanded_len": len(expand_sequence(list(mseq))),
                             "champ_bounty": micro_champ["bounty"],
                             "champ_avg_cost": round(micro_champ["avg_cost"], 2),
                             "champ_total": round(micro_champ["total"], 2),
                             "champ_profit": round(micro_champ["profit"], 2),
                             "champ_punch": micro_champ["punch"],
                             "champ_items": len(mseq),
                             "variants": len(micro_vars),
                             "eligible": sum(1 for v in micro_vars
                                             if v["gate"] and v["macro_gate"])}
                # 2. crunch the micro champion's dense prefix
                crunch_rec = crunch_micro_champ(micro_champ, probes, bank, rno)
            # 3. macro (single macros only, rank by highest profit)
            macro_vars, macro_champ = macro_phase(probes, bank, market)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_expansion": None,
                             "champ_expanded_len": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_total": None,
                             "champ_profit": None,
                             "champ_punch": None, "champ_fires_probes": None,
                             "variants": len(macro_vars), "eligible": 0}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {"champ": mname,
                             "champ_expansion": list(expand_sequence([mname])),
                             "champ_expanded_len": len(expand_sequence([mname])),
                             "champ_bounty": macro_champ["bounty"],
                             "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                             "champ_total": round(macro_champ["total"], 2),
                             "champ_profit": round(macro_champ["profit"], 2),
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
                "held_out": final, "final_prices": market.snapshot()}
    finally:
        bank.uninstall()


def main():
    t0 = time.time()
    probes = build_probes()
    held = held_out_probes()
    seeds = [int(x) for x in os.environ.get("MP_SEEDS", "11,22,33,44,55").split(",")]
    out = [run_line(line, s, probes, held) for s in seeds for line in ("m0", "l0")]
    json.dump({"method": {
        "rule": "least TOTAL (bounty + avg_cost) among gate-passers; champion must carry >=1 macro firing on >=3 of 7 gate probes; ties punch DESC, then fewer items",
        "inflation": "PRICE_STEP 0.2 (was 0.05); base 1.0; price = base + uses*step; cost = avg price of original-sequence items",
        "gate_probes": list(PROBE_ORDER),
        "wall_readout": "C6b",
        "held_out_probes": 8,
        "rounds": N_ROUNDS, "seeds": seeds,
        "bases": {k: list(v) for k, v in BASES.items()},
        "crunch": "micro champion dense prefix, verified fire_rate>=0.5, >=2 types, padding<=len//3, no kills; banked as CRUNCH<n>, empty start, cap 8",
        "macro_phase": "single-macro variants only (stock + banked/crunched), ranked by least total",
        "note": "more bounty is NOT good here — least total (least bounty + cheapest moves) wins, per design B",
    }, "runs": out}, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out:
        h = r["held_out"]
        last = r["rounds"][-1]["macro"]
        print(f"{r['line']:3s} s={r['seed']} final_macro_champ={r['final_macro_champ']} "
              f"bank={sorted(r['bank'])} held pass={h['champ_pass']:.2f} "
              f"macro_fires={h['champ_macro_fires']:.2f} "
              f"last_macro_total={last['champ_total']} last_macro_bounty={last['champ_bounty']}")


if __name__ == "__main__":
    main()
