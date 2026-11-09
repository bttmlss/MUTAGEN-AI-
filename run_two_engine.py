#!/usr/bin/env python3
"""Two-engine run: Engine A transforms the mutation function (the
shipped marketplace-crunch loop on the 7 gate probes); Engine B
transforms the dense priority equation (same loop shape, single
probe, ranked by bounty DESC). They run in the same cycle, one round
each per cycle, then their champions are CROSS-TESTED: A's champion
on the priority equation, B's champion on the 7 gate probes.

Bare-bones version of Adrian's two-engine idea (2026-11-07): two
engines, different parts of the model, bringing their transformations
back to the main model, judged by mutual reflection. If A is
genuinely improving (not just gaming the gate probes), its champion
should also transform the priority equation well — and vice versa.
A cross-score that rises with the own-target score is reflection;
a cross-score that stays low while the own-target score rises is
overfitting to one target.

Engine A: micro -> crunch -> macro, least-total ranking, 7 gate
probes (the shipped marketplace loop). Engine B: micro -> crunch ->
macro, bounty-DESC ranking, single probe (the dense priority
equation from priority_dense.py). Separate banks (a macro that works
on the gate probes need not work on the priority equation).
Cross-test after every round. No machinery modified; this is a new
runner only. Writes two_engine_results.json.

Usage: TE_SEEDS=11,22,33,44,55 TE_ROUNDS=6 python3 run_two_engine.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from detectors import assess_trace
from fastmoves import apply_sequence_fast
from marketplace import Marketplace
from moves import expand_sequence
from priority_dense import priority_dense
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import (evaluate, batch, build_probes, held_out_probes,
                            PROBE_ORDER, MACRO_MIN_PROBES, MacroBank,
                            held_out)

N_ROUNDS = int(os.environ.get("TE_ROUNDS", 6))
SEEDS = [11, 22, 33, 44, 55]
RESULTS = os.path.join(HERE, "two_engine_results.json")
PRIORITY_SEED = 12345

PRIORITY_EQ = priority_dense().equation


# ---------------------------------------------------------- Engine B
def evaluate_priority(seq, seed=PRIORITY_SEED):
    """Gate + bounty of a sequence on the dense priority equation."""
    tr = apply_sequence_fast(PRIORITY_EQ, list(seq), random.Random(seed),
                             track_idx=True, hard_stop=True, render_states=False)
    a = assess_trace(tr, list(seq))
    return {"seq": tuple(seq), "pass": a["pass"], "bounty": a["bounty"],
            "distinct": a["distinct"], "changing": a["changing_steps"],
            "kill": a["kill"], "prefix": _fired_prefix(tr),
            "gate": a["pass"], "macro_gate": True}


def _fired_prefix(tr):
    # Longest leading run of steps that changed the equation.
    states = tr["states"]
    n = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            n = i
        else:
            break
    return n


def rank_priority(v):
    # Most bounty first; ties -> more distinct forms, then fewer items.
    return (-v["bounty"], -v["distinct"], len(v["seq"]))


def micro_phase_priority(base, rng, rno, bank):
    k = 16 if rno == 1 else 12
    variants = [evaluate_priority(s) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_priority)
    champ = cands[0] if cands else None
    return variants, champ


def crunch_priority(micro_champ, bank, rno):
    """Bank the micro champion's dense prefix if it transforms the
    priority equation (forward+alive, no kill). Single-probe version
    of crunch_micro_champ."""
    seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(seq))
    L = min(micro_champ["prefix"], len(ex))
    if L < 3:
        return {"name": None, "reason": f"prefix too short (L={L})",
                "candidate": None, "fire_rate": None, "punch": None}
    cand = tuple(ex[:L])
    v = evaluate_priority(cand)
    if v["kill"]:
        return {"name": None, "reason": "kill in verification",
                "candidate": list(cand), "fire_rate": 0.0, "punch": None}
    if not v["pass"]:
        return {"name": None, "reason": "does not transform the priority equation",
                "candidate": list(cand), "fire_rate": 0.0, "punch": None}
    name = bank.add(cand, v["distinct"], 1.0, rno)
    if name is None:
        return {"name": None, "reason": "verified but not banked (already known / cap)",
                "candidate": list(cand), "fire_rate": 1.0, "punch": v["distinct"]}
    return {"name": name, "expansion": list(cand), "expanded_len": len(cand),
            "fire_rate": 1.0, "punch": v["distinct"], "reason": None}


def macro_phase_priority(bank):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_priority((name,)) for name in names]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_priority)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- Engine A
def evaluate_mp(seq, probes, market):
    v = evaluate(seq, probes)
    market.record(seq)
    v["avg_cost"] = market.avg_cost(seq)
    v["profit"] = market.profit(v["bounty"], seq)
    v["total"] = market.total(v["bounty"], seq)
    return v


def rank_total(v):
    return (v["total"], -v["punch"], len(v["seq"]))


def micro_phase_a(base, probes, rng, rno, bank, market):
    k = 16 if rno == 1 else 12
    variants = [evaluate_mp(s, probes, market) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_total)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase_a(probes, bank, market):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_mp((name,), probes, market) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_total)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- cross-test
def cross_a_on_priority(seq_a):
    """Engine A's champion on the priority equation."""
    v = evaluate_priority(seq_a)
    return {"pass": v["pass"], "bounty": v["bounty"], "distinct": v["distinct"]}


def cross_b_on_gate(seq_b, probes):
    """Engine B's champion on the 7 gate probes."""
    v = evaluate(seq_b, probes)
    return {"gate": v["gate"], "macro_gate": v["macro_gate"],
            "bounty": v["bounty"], "punch": v["punch"]}


# ---------------------------------------------------------- one line
def run_line(line, seed, probes, held):
    market = Marketplace()
    bank_a = MacroBank(cap=8, prefix="CRUNCH")
    bank_b = MacroBank(cap=8, prefix="PRIO")
    rng = random.Random(seed)
    base_a = BASES[line]
    base_b = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # --- Engine A: one marketplace round on the gate probes
            micro_a, champ_a = micro_phase_a(base_a, probes, rng, rno, bank_a, market)
            crunch_a = ({"name": None, "reason": "no micro champion"}
                        if champ_a is None else
                        crunch_micro_champ(champ_a, probes, bank_a, rno))
            macro_a_vars, macro_a = macro_phase_a(probes, bank_a, market)
            if macro_a is not None:
                base_a = (macro_a["seq"][0],)
                via_a = "macro"
            elif champ_a is not None:
                base_a = tuple(champ_a["seq"])
                via_a = "micro-fallback"
            else:
                via_a = "none"
            # --- Engine B: one priority round on the dense priority eq
            micro_b, champ_b = micro_phase_priority(base_b, rng, rno, bank_b)
            crunch_b = ({"name": None, "reason": "no micro champion"}
                        if champ_b is None else
                        crunch_priority(champ_b, bank_b, rno))
            macro_b_vars, macro_b = macro_phase_priority(bank_b)
            if macro_b is not None:
                base_b = (macro_b["seq"][0],)
                via_b = "macro"
            elif champ_b is not None:
                base_b = tuple(champ_b["seq"])
                via_b = "micro-fallback"
            else:
                via_b = "none"
            # --- Cross-test: mutual reflection
            cross = {
                "a_on_priority": cross_a_on_priority(base_a),
                "b_on_gate": cross_b_on_gate(base_b, probes),
            }
            rounds.append({
                "round": rno,
                "engine_a": {
                    "base_next": list(base_a), "advanced_via": via_a,
                    "micro_champ": list(champ_a["seq"]) if champ_a else None,
                    "micro_champ_bounty": champ_a["bounty"] if champ_a else None,
                    "macro_champ": macro_a["seq"][0] if macro_a else None,
                    "macro_champ_bounty": macro_a["bounty"] if macro_a else None,
                    "macro_champ_total": round(macro_a["total"], 2) if macro_a else None,
                    "crunch": crunch_a.get("name"),
                    "bank": sorted(bank_a.snapshot().keys()),
                },
                "engine_b": {
                    "base_next": list(base_b), "advanced_via": via_b,
                    "micro_champ": list(champ_b["seq"]) if champ_b else None,
                    "micro_champ_bounty": champ_b["bounty"] if champ_b else None,
                    "macro_champ": macro_b["seq"][0] if macro_b else None,
                    "macro_champ_bounty": macro_b["bounty"] if macro_b else None,
                    "crunch": crunch_b.get("name"),
                    "bank": sorted(bank_b.snapshot().keys()),
                },
                "cross": cross,
            })
        final_a = held_out(base_a, bank_a, held)
        final_b_priority = evaluate_priority(base_b)
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_a": list(base_a), "final_b": list(base_b),
                "bank_a": bank_a.snapshot(), "bank_b": bank_b.snapshot(),
                "held_out_a": final_a,
                "final_b_on_priority": {"pass": final_b_priority["pass"],
                                        "bounty": final_b_priority["bounty"],
                                        "distinct": final_b_priority["distinct"]},
                "final_a_on_priority": cross_a_on_priority(base_a),
                "final_b_on_gate": cross_b_on_gate(base_b, probes)}
    finally:
        bank_a.uninstall()
        bank_b.uninstall()


def main():
    t0 = time.time()
    probes = build_probes()
    held = held_out_probes()
    seeds = [int(x) for x in os.environ.get("TE_SEEDS", "11,22,33,44,55").split(",")]
    out = [run_line(line, s, probes, held) for s in seeds for line in ("m0", "l0")]
    json.dump({"method": {
        "engine_a": "shipped marketplace-crunch loop on the 7 gate probes (least-total ranking); the mutation function",
        "engine_b": "same loop shape on the dense priority equation only (priority_dense.py), bounty-DESC ranking; the priority equation",
        "cross_test": "after every round, A's champion on the priority equation and B's champion on the 7 gate probes",
        "gate_probes": list(PROBE_ORDER),
        "priority_probe": "PRIORITY_DENSE (value-identical to priority = wh*dc + wg*ng - lift - wdh*dh)",
        "rounds": N_ROUNDS, "seeds": seeds,
        "bases": {k: list(v) for k, v in BASES.items()},
        "note": "two engines, separate banks, mutual reflection via the cross-test. A cross-score that rises with the own-target score is reflection; a cross-score that stays low while the own-target score rises is overfitting to one target.",
    }, "runs": out}, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out:
        last = r["rounds"][-1]
        c = last["cross"]
        print(f"{r['line']:3s} s={r['seed']} A={r['final_a']} B={r['final_b']} "
              f"held_a={r['held_out_a']['champ_pass']:.2f} "
              f"A_on_prio pass={c['a_on_priority']['pass']} bounty={c['a_on_priority']['bounty']} "
              f"B_on_gate gate={c['b_on_gate']['gate']} bounty={c['b_on_gate']['bounty']}")


if __name__ == "__main__":
    main()
