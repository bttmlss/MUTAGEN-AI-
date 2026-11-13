#!/usr/bin/env python3
"""Shape-fitness run: the marketplace-crunch structure (micro -> crunch ->
single-macro phase) but ranked by SHAPE FITNESS instead of least-total.

Bare-bones integration of the Algebraic Morphogenesis game's yardstick
into the Mutagen loop (Adrian's go, 2026-11-07). The ONLY change vs
run_marketplace.py is the ranking: candidates are scored by the mean
BALANCED shape-fitness of the equations they produce on the 7 gate
probes (highest wins), instead of least TOTAL (bounty + avg_cost).
Eligibility is unchanged (gate + macro_gate). No marketplace, no
pricing — the shape score is the ranking. The crunch, banking, and
held-out readout are unchanged, so the held pass is directly
comparable to the marketplace control.

Structure per (line, seed): 6 rounds micro -> crunch -> macro.
Micro: free variants from base, rank by shape-fitness DESC.
Crunch: bank the micro champion's dense prefix (same as run_crunch).
Macro: single-macro variants only (stock + banked/crunched), rank by
shape-fitness DESC. Advance: macro champion (single) becomes the
next base. Gate unchanged (forward+alive on all 7 probes, >=1 macro
firing on >= MACRO_MIN_PROBES probes). Banking unchanged.

Usage: SHAPE_SEEDS=11,22,33,44,55 SHAPE_ROUNDS=6 python3 run_shape.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
Writes shape_results.json.
"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from moves import expand_sequence
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import (evaluate, batch, build_probes, held_out_probes,
                            PROBE_ORDER, MACRO_MIN_PROBES, MacroBank,
                            held_out)
from shape_fitness import mean_shape_fitness

N_ROUNDS = int(os.environ.get("SHAPE_ROUNDS", 6))
SEEDS = [11, 22, 33, 44, 55]
RESULTS = os.path.join(HERE, "shape_results.json")


def evaluate_shape(seq, probes):
    """evaluate() + mean shape-fitness of the equations it produces."""
    v = evaluate(seq, probes)
    mean_fit, min_fit, per = mean_shape_fitness(seq, probes, "BALANCED")
    v["shape_mean"] = round(mean_fit, 2)
    v["shape_min"] = round(min_fit, 2)
    v["shape_per"] = {p: round(x, 2) for p, x in per.items()}
    return v


def rank_shape(v):
    # Highest mean shape-fitness first; ties -> more punch, then fewer items.
    return (-v["shape_mean"], -v["punch"], len(v["seq"]))


def micro_phase(base, probes, rng, rno, bank):
    k = 16 if rno == 1 else 12
    variants = [evaluate_shape(s, probes) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_shape)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase(probes, bank):
    """Single-macro variants only: one macro item each, stock + banked."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_shape((name,), probes) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_shape)
    champ = cands[0] if cands else None
    return variants, champ


def run_line(line, seed, probes, held):
    bank = MacroBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    base = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # 1. micro (free, rank by shape-fitness DESC)
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno, bank)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_bounty": None,
                             "champ_shape_mean": None, "champ_shape_min": None,
                             "champ_punch": None, "champ_items": None,
                             "variants": len(micro_vars), "eligible": 0}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None, "punch": None}
            else:
                mseq = tuple(micro_champ["seq"])
                micro_rec = {"champ": list(mseq),
                             "champ_expanded_len": len(expand_sequence(list(mseq))),
                             "champ_bounty": micro_champ["bounty"],
                             "champ_shape_mean": micro_champ["shape_mean"],
                             "champ_shape_min": micro_champ["shape_min"],
                             "champ_punch": micro_champ["punch"],
                             "champ_items": len(mseq),
                             "variants": len(micro_vars),
                             "eligible": sum(1 for v in micro_vars
                                             if v["gate"] and v["macro_gate"])}
                # 2. crunch the micro champion's dense prefix
                crunch_rec = crunch_micro_champ(micro_champ, probes, bank, rno)
            # 3. macro (single macros only, rank by shape-fitness DESC)
            macro_vars, macro_champ = macro_phase(probes, bank)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_expansion": None,
                             "champ_expanded_len": None, "champ_bounty": None,
                             "champ_shape_mean": None, "champ_shape_min": None,
                             "champ_punch": None, "champ_fires_probes": None,
                             "variants": len(macro_vars), "eligible": 0}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {"champ": mname,
                             "champ_expansion": list(expand_sequence([mname])),
                             "champ_expanded_len": len(expand_sequence([mname])),
                             "champ_bounty": macro_champ["bounty"],
                             "champ_shape_mean": macro_champ["shape_mean"],
                             "champ_shape_min": macro_champ["shape_min"],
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
    seeds = [int(x) for x in os.environ.get("SHAPE_SEEDS", "11,22,33,44,55").split(",")]
    out = [run_line(line, s, probes, held) for s in seeds for line in ("m0", "l0")]
    json.dump({"method": {
        "rule": "highest MEAN BALANCED shape-fitness among gate-passers; champion must carry >=1 macro firing on >=3 of 7 gate probes; ties punch DESC, then fewer items",
        "shape_fitness": "ported from the Algebraic Morphogenesis game (v3 computeShapeMetrics): compactness/symmetry/layering/sprawl from the resulting equation's form; BALANCED weights 0.38/0.37/0.25; mean across the 7 gate probes",
        "gate_probes": list(PROBE_ORDER),
        "wall_readout": "C6b",
        "held_out_probes": 8,
        "rounds": N_ROUNDS, "seeds": seeds,
        "bases": {k: list(v) for k, v in BASES.items()},
        "crunch": "micro champion dense prefix, verified fire_rate>=0.5, >=2 types, padding<=len//3, no kills; banked as CRUNCH<n>, empty start, cap 8",
        "macro_phase": "single-macro variants only (stock + banked/crunched), ranked by shape-fitness DESC",
        "note": "no marketplace, no pricing, no bounty in the ranking — the shape score is the ranking. Bounty is recorded only for context.",
    }, "runs": out}, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out:
        h = r["held_out"]
        last = r["rounds"][-1]["macro"]
        print(f"{r['line']:3s} s={r['seed']} final_macro_champ={r['final_macro_champ']} "
              f"bank={sorted(r['bank'])} held pass={h['champ_pass']:.2f} "
              f"macro_fires={h['champ_macro_fires']:.2f} "
              f"last_macro_shape={last['champ_shape_mean']} last_macro_bounty={last['champ_bounty']}")


if __name__ == "__main__":
    main()
