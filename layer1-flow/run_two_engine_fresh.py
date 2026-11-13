#!/usr/bin/env python3
"""Two-engine run, Engine B on FRESH SHAPES: Adrian's go (2026-11-07)
"your idea has my greenlight, making engine B and new shapes".

Engine A = shipped marketplace loop on the 7 gate probes, PROFIT
ranking (bounty - avg_cost, highest wins), separate CRUNCH bank,
has a Marketplace. Unchanged from run_two_engine_fb.py (rigged clean).

Engine B = fresh-shape engine. New shapes every round from the
transfer block generator (A: 2 per training block for screening,
B: 3 per training block for confirming), ranking by WORST-BLOCK
transfer (score_fam), so a specialist can't win. Separate FRESH
bank, no Marketplace. WITH FEEDBACK: Engine B ranks by a COMBINED
score — its transfer on fresh shapes PLUS its bounty on the 7 gate
probes (normalised to 0-1, so both terms are on the same scale).
A sequence that only works on fresh shapes scores low; a sequence
that works on both scores high. That is the feedback: Engine B is
rewarded for champions that also work on the gate probes, not just
for champions that work on fresh shapes.

Cross-test after every round: A's champion on B's fresh shapes
(transfer), B's champion on the 7 gate probes (bounty). Mutual
reflection, as before.

New runner; no machinery modified. Banks and markets stay separate.
Writes two_engine_fresh_results.json.

Usage: TEFRESH_SEEDS=11,22,33,44,55 TEFRESH_ROUNDS=6 python3 run_two_engine_fresh.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from detectors import assess_trace
from fastmoves import apply_sequence_fast
from marketplace import Marketplace
from moves import expand_sequence
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import (evaluate, batch, build_probes, held_out_probes,
                            PROBE_ORDER, MACRO_MIN_PROBES, MacroBank,
                            held_out)
from run_transfer import (TRAIN_BLOCKS, TRAIN_POOL, draw_shapes_by_block,
                          score_fam, ALL_BLOCKS_METADATA)

N_ROUNDS = int(os.environ.get("TEFRESH_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("TEFRESH_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, "two_engine_fresh_results.json")
HELD_OUT_BLOCKS = [(n, fn) for n, fn, role in ALL_BLOCKS_METADATA if role.startswith("held_out")]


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


# ---------------------------------------------------------- Engine B (fresh shapes + feedback)
def evaluate_fresh(seq, shapes_B, probes):
    """Engine B candidate WITH FEEDBACK: worst-block transfer on fresh
    shapes B PLUS bounty on the 7 gate probes (normalised to 0-1).
    The combined score is what Engine B ranks by."""
    sc = score_fam(seq, shapes_B, seeds=2, base=9100)
    g = evaluate(seq, probes)
    combined = round(sc["transfer"] + (g["bounty"] / 7.0), 3)
    return {"seq": tuple(seq), "transfer": sc["transfer"],
            "mean_tr": sc["mean_tr"], "kills": sc["kills"],
            "gate_bounty": g["bounty"], "gate_pass": g["gate"],
            "combined": combined, "prefix": g["prefix"]}


def rank_fresh_fb(v):
    # Highest combined (transfer + gate_bounty/7) first; ties -> more
    # kills is bad, then higher mean transfer, then fewer items.
    return (v["kills"] > 0, -v["combined"], -v["mean_tr"], len(v["seq"]))


def micro_phase_fresh_fb(base, probes, rng, rno, bank, srng, used):
    """Screen on A (2 fresh shapes/block), confirm top 4 on B (3 fresh
    shapes/block). Returns (champ, A, B)."""
    A = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
    B = draw_shapes_by_block(srng, TRAIN_BLOCKS, 3, used, TRAIN_POOL)
    cands = [tuple(base)] + batch(base, rng, 20, bank, "bank")
    scr = sorted(((score_fam(s, A), s) for s in cands),
                 key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
    kids = []
    for _, p in scr[:4]:
        kids += batch(p, rng, 2, bank, "bank")
    pool = [s for _, s in scr[:4]] + kids + [tuple(base)]
    pool = list(dict.fromkeys(pool))
    conf = sorted(((evaluate_fresh(s, B, probes), s) for s in pool),
                  key=lambda t: (rank_fresh_fb(t[0]), len(t[1])))
    champ = conf[0][0] if conf else None
    return champ, A, B


def crunch_fresh(micro_champ, bank, rno, srng, used):
    """Bank the micro champion's dense prefix, verified on fresh shapes
    V (1 per training block). Returns a dict describing the crunch."""
    seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(seq))
    L = min(micro_champ["prefix"], len(ex))
    if L < 3:
        return {"name": None, "reason": f"prefix too short (L={L})",
                "candidate": None, "fire_rate": None, "punch": None}
    cand = tuple(ex[:L])
    V = draw_shapes_by_block(srng, TRAIN_BLOCKS, 1, used, TRAIN_POOL)
    sc = score_fam(cand, V, seeds=2, base=9300)
    if sc["kills"] > 0:
        return {"name": None, "reason": f"kill in verification ({sc['kills']} kills)",
                "candidate": list(cand), "fire_rate": None, "punch": None}
    if sc["transfer"] < 1.0 / len(TRAIN_BLOCKS):
        return {"name": None, "reason": f"transfer {sc['transfer']:.2f} too low",
                "candidate": list(cand), "fire_rate": round(sc["transfer"], 2),
                "punch": None}
    name = bank.add(cand, max(1.0, sc["mean_tr"] * len(cand)), sc["transfer"], rno)
    if name is None:
        return {"name": None, "reason": "verified but not banked (already known / cap)",
                "candidate": list(cand), "fire_rate": round(sc["transfer"], 2),
                "punch": round(sc["mean_tr"], 2)}
    return {"name": name, "expansion": list(cand), "expanded_len": len(cand),
            "fire_rate": round(sc["transfer"], 2), "punch": round(sc["mean_tr"], 2),
            "reason": None}


def macro_phase_fresh_fb(probes, bank, shapes_B):
    """Single-macro variants only (stock + banked), evaluated with
    feedback on fresh shapes B, ranked by combined score."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_fresh((name,), shapes_B, probes) for name in names]
    elig = [v for v in variants if v["kills"] == 0]
    cands = sorted(elig, key=lambda v: (rank_fresh_fb(v), len(v["seq"])))
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- cross-test
def cross_a_on_fresh(seq_a, shapes):
    """Engine A's champion on fresh shapes (transfer)."""
    sc = score_fam(seq_a, shapes, seeds=2, base=9400)
    return {"transfer": round(sc["transfer"], 3), "mean_tr": round(sc["mean_tr"], 3),
            "kills": sc["kills"]}


def cross_b_on_gate(seq_b, probes):
    v = evaluate(seq_b, probes)
    return {"gate": v["gate"], "macro_gate": v["macro_gate"],
            "bounty": v["bounty"], "punch": v["punch"]}


# ---------------------------------------------------------- one line
def run_line(line, seed, probes, held):
    market = Marketplace()
    bank_a = MacroBank(cap=8, prefix="CRUNCH")
    bank_b = MacroBank(cap=8, prefix="FRESH")
    rng = random.Random(seed)
    srng = random.Random(1000 + seed + (0 if line == "m0" else 500))
    used = set()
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
            # --- Engine B: one fresh-shape round, ranked by COMBINED
            micro_b, A_b, B_b = micro_phase_fresh_fb(base_b, probes, rng, rno, bank_b, srng, used)
            crunch_b = ({"name": None, "reason": "no micro champion"}
                        if micro_b is None else
                        crunch_fresh(micro_b, bank_b, rno, srng, used))
            macro_b_vars, macro_b = macro_phase_fresh_fb(probes, bank_b, B_b)
            if macro_b is not None:
                base_b = (macro_b["seq"][0],)
                via_b = "macro"
            elif micro_b is not None:
                base_b = tuple(micro_b["seq"])
                via_b = "micro-fallback"
            else:
                via_b = "none"
            # --- Cross-test: mutual reflection
            # Fresh shapes for the cross-test (drawn this round, never reused)
            X = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
            Hb = draw_shapes_by_block(srng, HELD_OUT_BLOCKS, 2, used, TRAIN_POOL)
            cross = {
                "a_on_fresh": cross_a_on_fresh(base_a, X),
                "a_on_unseen": cross_a_on_fresh(base_a, Hb),
                "b_on_gate": cross_b_on_gate(base_b, probes),
                "b_on_unseen": cross_a_on_fresh(base_b, Hb),
            }
            rounds.append({
                "round": rno,
                "engine_a": {
                    "base_next": list(base_a), "advanced_via": via_a,
                    "micro_champ": list(champ_a["seq"]) if champ_a else None,
                    "micro_champ_bounty": champ_a["bounty"] if champ_a else None,
                    "macro_champ": macro_a["seq"][0] if macro_a else None,
                    "macro_champ_bounty": macro_a["bounty"] if macro_a else None,
                    "macro_champ_profit": round(macro_a["profit"], 2) if macro_a else None,
                    "crunch": crunch_a.get("name"),
                    "bank": sorted(bank_a.snapshot().keys()),
                },
                "engine_b": {
                    "base_next": list(base_b), "advanced_via": via_b,
                    "micro_champ": list(micro_b["seq"]) if micro_b else None,
                    "micro_champ_transfer": micro_b["transfer"] if micro_b else None,
                    "micro_champ_combined": micro_b["combined"] if micro_b else None,
                    "macro_champ": macro_b["seq"][0] if macro_b else None,
                    "macro_champ_transfer": macro_b["transfer"] if macro_b else None,
                    "macro_champ_combined": macro_b["combined"] if macro_b else None,
                    "macro_champ_gate_bounty": macro_b["gate_bounty"] if macro_b else None,
                    "crunch": crunch_b.get("name"),
                    "bank": sorted(bank_b.snapshot().keys()),
                },
                "cross": cross,
            })
        final_a = held_out(base_a, bank_a, held)
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_a": list(base_a), "final_b": list(base_b),
                "bank_a": bank_a.snapshot(), "bank_b": bank_b.snapshot(),
                "held_out_a": final_a,
                "final_a_on_fresh": cross_a_on_fresh(base_a, draw_shapes_by_block(
                    random.Random(777), TRAIN_BLOCKS, 2, set(), TRAIN_POOL)),
                "final_b_on_gate": cross_b_on_gate(base_b, probes)}
    finally:
        bank_a.uninstall()
        bank_b.uninstall()


def main():
    t0 = time.time()
    probes = build_probes()
    held = held_out_probes()
    out = {"method": "two_engine_fresh", "runs": []}
    for line in ("m0", "l0"):
        for s in SEEDS:
            out["runs"].append(run_line(line, s, probes, held))
    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out["runs"]:
        last = r["rounds"][-1]["cross"]
        print(f"{r['line']}  s={r['seed']} A={r['final_a']} B={r['final_b']} "
              f"held_a={r['held_out_a']['champ_pass']:.2f} "
              f"A_on_fresh={last['a_on_fresh']['transfer']} "
              f"A_on_unseen={last['a_on_unseen']['transfer']} "
              f"B_on_gate={last['b_on_gate']['bounty']} "
              f"B_on_unseen={last['b_on_unseen']['transfer']}")


if __name__ == "__main__":
    main()
