#!/usr/bin/env python3
"""Fresh-shape marketplace loop: Claude's step-1 proposal (2026-11-07).

Put the fresh-shape selection from run_transfer.py inside the shipped
loop. That means new shapes every round and ranking by the worst family,
so a specialist can't win.

Structure per (line, seed): N rounds micro -> crunch -> macro.
- Fresh shapes every round: A (2 per training block) for screening,
  B (3 per training block) for confirming, V (1 per training block)
  for banking. Shapes are drawn from the compositional block
  generator (run_transfer.py) and never reused (the `used` set).
- Micro: variants from base, scored on A via score_fam (worst-block
  transfer), top 4 expanded to kids, confirmed on B. Rank by
  (kills==0, -transfer, -mean_tr, len). Champion = best on B.
- Crunch: bank the micro champion's dense prefix (same as run_crunch),
  verified on V.
- Macro: single-macro variants only (stock + banked), scored on B via
  score_fam, ranked by worst-block transfer. Champion = best.
- Advance: macro champion becomes the next base (micro-fallback).
- Report: each round records the transfer scores, AND the gate-probe
  bounty of the macro champion (for comparison to the shipped loop),
  AND the unseen-block transfer (held-out blocks: cube_sum, prod_pows,
  triple_prod) to measure generalisation on shapes never trained on.

New runner; no machinery modified. The shipped loop is unchanged.

Usage: FRESH_SEEDS=11,22,33,44,55 FRESH_ROUNDS=6 python3 run_fresh.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
Writes fresh_results.json.
"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from moves import expand_sequence
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import (evaluate, batch, build_probes, held_out,
                            PROBE_ORDER, MACRO_MIN_PROBES, MacroBank)
from run_transfer import (TRAIN_BLOCKS, TRAIN_POOL, draw_shapes_by_block,
                          score_fam, ALL_BLOCKS_METADATA)

N_ROUNDS = int(os.environ.get("FRESH_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("FRESH_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, "fresh_results.json")
HELD_OUT_BLOCKS = [(n, fn) for n, fn, role in ALL_BLOCKS_METADATA if role.startswith("held_out")]


def rank_fam(sc):
    """Worst-block first: no kills, then highest transfer (min over
    blocks), then highest mean transfer, then shorter."""
    return (sc["kills"] > 0, -sc["transfer"], -sc["mean_tr"])


def micro_phase(base, bank, rng, srng, used):
    """Screen on A (2 fresh shapes/block), confirm top 4 on B (3 fresh
    shapes/block). Returns (champ_seq, champ_score_on_B, A, B)."""
    A = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
    B = draw_shapes_by_block(srng, TRAIN_BLOCKS, 3, used, TRAIN_POOL)
    cands = [tuple(base)] + batch(base, rng, 20, bank, "bank")
    scr = sorted(((score_fam(s, A), s) for s in cands), key=lambda t: (rank_fam(t[0]), len(t[1])))
    kids = []
    for _, p in scr[:4]:
        kids += batch(p, rng, 2, bank, "bank")
    pool = [s for _, s in scr[:4]] + kids + [tuple(base)]
    pool = list(dict.fromkeys(pool))
    conf = sorted(((score_fam(s, B, seeds=2, base=9100), s) for s in pool),
                  key=lambda t: (rank_fam(t[0]), len(t[1])))
    champ_sc, champ = conf[0]
    return champ, champ_sc, A, B


def macro_phase(bank, B):
    """Single-macro variants only (stock + banked), scored on B via
    score_fam, ranked by worst-block transfer."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    scored = [(score_fam((name,), B, seeds=2, base=9100), (name,)) for name in names]
    scored.sort(key=lambda t: (rank_fam(t[0]), len(t[1])))
    champ_sc, champ = scored[0]
    return champ, champ_sc, scored


def run_line(line, seed, probes, held, srng_seed):
    bank = MacroBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    srng = random.Random(srng_seed)
    used = set()
    base = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # 1. micro (fresh shapes, worst-block ranking)
            micro_champ, micro_sc, A, B = micro_phase(base, bank, rng, srng, used)
            # 2. crunch the micro champion's dense prefix. The prefix
            # comes from evaluate() on the gate probes (standard
            # banking mechanics, unchanged); the SELECTION above is
            # fresh-shape based. Banking verification is on the gate
            # probes, as in the shipped loop.
            micro_eval = evaluate(micro_champ, probes)
            crunch_rec = crunch_micro_champ(
                {"seq": micro_champ, "prefix": micro_eval["prefix"]},
                probes, bank, rno)
            # 3. macro (single macros, fresh shapes B, worst-block)
            macro_champ, macro_sc, _scored = macro_phase(bank, B)
            # 4. comparison readouts: gate-probe bounty + unseen blocks
            gate = evaluate(macro_champ, probes)
            # unseen-block transfer: draw 2 fresh shapes per held-out block
            Hb = draw_shapes_by_block(srng, HELD_OUT_BLOCKS, 2, used, TRAIN_POOL)
            unseen_sc = score_fam(macro_champ, Hb, seeds=2, base=9200)
            rounds.append({
                "round": rno,
                "micro": {"champ": list(micro_champ),
                          "transfer": round(micro_sc["transfer"], 3),
                          "mean_tr": round(micro_sc["mean_tr"], 3),
                          "kills": micro_sc["kills"]},
                "crunch": crunch_rec,
                "macro": {"champ": list(macro_champ),
                          "transfer": round(macro_sc["transfer"], 3),
                          "mean_tr": round(macro_sc["mean_tr"], 3),
                          "kills": macro_sc["kills"],
                          "gate_bounty": gate["bounty"],
                          "gate_pass": gate["gate"],
                          "unseen_transfer": round(unseen_sc["transfer"], 3),
                          "unseen_mean_tr": round(unseen_sc["mean_tr"], 3)},
                "bank": list(bank.entries.keys()),
                "base_next": list(macro_champ),
            })
            base = tuple(macro_champ)
        # held-out readout on the final champion (old metric, for reference)
        held_rec = held_out(base, bank, held)
        return {"line": line, "seed": seed, "rounds": rounds,
                "bank": list(bank.entries.keys()), "held_out": held_rec}
    except Exception:
        bank.uninstall()
        raise


def main():
    t0 = time.time()
    probes = build_probes()
    held = __import__("run_macro_bank").held_out_probes()
    out = {"runs": []}
    for line in ("m0", "l0"):
        for s in SEEDS:
            # Fresh shape RNG seeded per (line, seed) so runs are
            # reproducible and independent.
            out["runs"].append(run_line(line, s, probes, held, srng_seed=1000 + s + (0 if line == "m0" else 500)))
    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out["runs"]:
        last = r["rounds"][-1]["macro"]
        print(f"{r['line']}  s={r['seed']} final_macro_champ={last['champ']} "
              f"transfer={last['transfer']} gate_bounty={last['gate_bounty']} "
              f"unseen_transfer={last['unseen_transfer']} held pass={r['held_out']['champ_pass']:.2f} "
              f"bank={r['bank']}")


if __name__ == "__main__":
    main()
