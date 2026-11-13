#!/usr/bin/env python3
"""Two-engine run WITH FEEDBACK: the cross-scores feed back into the
ranking, so the engines improve each other instead of merely being
measured against each other.

Same structure as run_two_engine.py (Engine A = shipped marketplace
loop on the 7 gate probes; Engine B = same loop shape on
the dense priority equation; SEPARATE banks, SEPARATE markets —
Engine A has a Marketplace, Engine B has none, unchanged from
run_two_engine.py). The ONLY change is Engine B's ranking: a
candidate is now scored by the COMBINED bounty — its bounty on the
priority equation PLUS its bounty on the 7 gate probes — highest
wins. A sequence that only works on the priority equation scores
low; a sequence that works on both scores high. That is the feedback:
Engine B is rewarded for champions that also work on the gate
probes, not just for champions that work on the priority equation.

RIGGED CLEAN (2026-11-07, Adrian's go "just rig the two engines"):
Engine A now ranks by PROFIT (bounty - avg_cost, highest wins), matching
the shipped loop's profit flip (2026-11-07). It used to rank by
least-total; that is now out of date. Engine B's combined-bounty
ranking is unchanged. The expanded-types rule (COMPLEX counts expanded
singles) applies to both engines via detectors.py. Claude's speedup
(cached validate, cached evaluate, cached verify_combo, cached
ADD_CANCEL lists) is active in both engines via the shared machinery
(expr.py, fastmoves.py, macro_bank.py, run_macro_bank.py).

Cross-test after every round, as before, so we can see whether the
feedback works: does B's cross-score on the gate probes stop
declining (it fell 3.35 -> 2.40 over 6 rounds without feedback) and
start rising, or at least hold steady?

No machinery modified; this is a new runner only. Banks and markets
stay separate. Writes two_engine_fb_results.json.

Usage: TEFB_SEEDS=11,22,33,44,55 TEFB_ROUNDS=6 python3 run_two_engine_fb.py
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

N_ROUNDS = int(os.environ.get("TEFB_ROUNDS", 6))
SEEDS = [11, 22, 33, 44, 55]
RESULTS = os.path.join(HERE, "two_engine_fb_results.json")
PRIORITY_SEED = 12345

PRIORITY_EQ = priority_dense().equation


# ---------------------------------------------------------- Engine B (feedback)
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
    states = tr["states"]
    n = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            n = i
        else:
            break
    return n


def evaluate_priority_fb(seq, probes):
    """Engine B candidate WITH FEEDBACK: bounty on the priority
    equation PLUS bounty on the 7 gate probes. The combined score
    is what Engine B now ranks by."""
    p = evaluate_priority(seq)
    g = evaluate(seq, probes)
    p["gate_bounty"] = g["bounty"]
    p["gate_pass"] = g["gate"]
    p["combined"] = round(p["bounty"] + g["bounty"], 2)
    return p


def rank_priority_fb(v):
    # Highest combined bounty first; ties -> more distinct forms on
    # the priority equation, then fewer items.
    return (-v["combined"], -v["distinct"], len(v["seq"]))


def micro_phase_priority_fb(base, probes, rng, rno, bank):
    k = 16 if rno == 1 else 12
    variants = [evaluate_priority_fb(s, probes) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_priority_fb)
    champ = cands[0] if cands else None
    return variants, champ


def crunch_priority(micro_champ, bank, rno):
    """Bank the micro champion's dense prefix if it transforms the
    priority equation (forward+alive, no kill). Unchanged from
    run_two_engine.py (banking is on the priority equation only;
    the feedback lives in the ranking, not the banking)."""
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


def macro_phase_priority_fb(probes, bank):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_priority_fb((name,), probes) for name in names]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_priority_fb)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- Engine A (unchanged)
def evaluate_mp(seq, probes, market):
    v = evaluate(seq, probes)
    market.record(seq)
    v["avg_cost"] = market.avg_cost(seq)
    v["profit"] = market.profit(v["bounty"], seq)
    v["total"] = market.total(v["bounty"], seq)
    return v


def rank_profit(v):
    # Highest profit (bounty - avg_cost) first; ties -> more punch,
    # then fewer items. Matches the shipped loop's profit flip.
    return (-v["profit"], -v["punch"], len(v["seq"]))


def micro_phase_a(base, probes, rng, rno, bank, market):
    k = 16 if rno == 1 else 12
    variants = [evaluate_mp(s, probes, market) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase_a(probes, bank, market):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_mp((name,), probes, market) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- cross-test
def cross_a_on_priority(seq_a):
    v = evaluate_priority(seq_a)
    return {"pass": v["pass"], "bounty": v["bounty"], "distinct": v["distinct"]}


def cross_b_on_gate(seq_b, probes):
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
            # --- Engine B: one priority round, ranked by COMBINED bounty
            micro_b, champ_b = micro_phase_priority_fb(base_b, probes, rng, rno, bank_b)
            crunch_b = ({"name": None, "reason": "no micro champion"}
                        if champ_b is None else
                        crunch_priority(champ_b, bank_b, rno))
            macro_b_vars, macro_b = macro_phase_priority_fb(probes, bank_b)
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
                    "micro_champ_combined": champ_b["combined"] if champ_b else None,
                    "macro_champ": macro_b["seq"][0] if macro_b else None,
                    "macro_champ_bounty": macro_b["bounty"] if macro_b else None,
                    "macro_champ_combined": macro_b["combined"] if macro_b else None,
                    "macro_champ_gate_bounty": macro_b["gate_bounty"] if macro_b else None,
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
    seeds = [int(x) for x in os.environ.get("TEFB_SEEDS", "11,22,33,44,55").split(",")]
    out = [run_line(line, s, probes, held) for s in seeds for line in ("m0", "l0")]
    json.dump({"method": {
        "engine_a": "shipped marketplace-crunch loop on the 7 gate probes (least-total ranking); unchanged",
        "engine_b": "same loop shape on the dense priority equation, ranked by COMBINED bounty (priority bounty + gate bounty), highest wins — the feedback",
        "banks_markets": "separate banks (CRUNCH / PRIO) and separate markets (A has a Marketplace, B has none) — unchanged from run_two_engine.py",
        "cross_test": "after every round, A's champion on the priority equation and B's champion on the 7 gate probes",
        "gate_probes": list(PROBE_ORDER),
        "priority_probe": "PRIORITY_DENSE (value-identical to priority = wh*dc + wg*ng - lift - wdh*dh)",
        "rounds": N_ROUNDS, "seeds": seeds,
        "bases": {k: list(v) for k, v in BASES.items()},
        "note": "the feedback is Engine B's ranking only: a candidate scores its priority bounty PLUS its gate bounty. Without feedback B's cross on the gate fell 3.35 -> 2.40 over 6 rounds; the question is whether the feedback holds it steady or lifts it.",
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
