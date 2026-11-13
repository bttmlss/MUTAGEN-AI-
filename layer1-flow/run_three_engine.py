#!/usr/bin/env python3
"""Three-engine run: Engine A = gate probes, Engine B = fresh shapes,
Engine C = shape-fitness (creature game phenotype).

Adrian's go (2026-11-07): "Shape-fitness — the creature game phenotype
as Engine C". Built on the adopted two-engine fresh bank runner
(run_two_engine_fresh_bank.py, Claude's bank fix + Gemini's speedup).

  Engine A = shipped marketplace loop on the 7 gate probes, PROFIT
  ranking (bounty - avg_cost, highest wins), separate CRUNCH bank,
  has a Marketplace. Unchanged from run_two_engine_fresh_bank.py.

  Engine B = fresh-shape engine. New shapes every round from the
  transfer block generator, ranking by WORST-BLOCK transfer
  (score_fam), WITH FEEDBACK (combined = transfer + gate_bounty/7).
  Separate FRESH bank (DiverseFreshBank, Claude's fix), no
  Marketplace. Unchanged from run_two_engine_fresh_bank.py.

  Engine C = shape-fitness engine. Ranks by MEAN BALANCED
  shape-fitness of the equations a sequence produces on the 7 gate
  probes (highest wins), using the Algebraic Morphogenesis game's
  v3 formula (compactness/symmetry/layering, BALANCED weights
  0.38/0.37/0.25). Separate SHAPE bank (standard MacroBank, cap 8),
  no Marketplace. Micro: free variants from base, rank by shape
  DESC. Crunch: bank the micro champion's dense prefix (standard
  crunch_micro_champ). Macro: single-macro variants only (stock +
  banked), rank by shape DESC. Advance: macro champion becomes next
  base. Eligibility unchanged (gate + macro_gate).

Cross-test after every round: each engine's champion on the other
engines' targets (A on fresh shapes + unseen blocks + shape,
B on gate + unseen blocks + shape, C on gate + fresh shapes +
unseen blocks + shape). Mutual reflection, three ways.

New runner; no machinery modified. Banks and markets stay separate.
Writes three_engine_results.json.

Usage: TE3_SEEDS=11,22,33,44,55 TE3_ROUNDS=50 python3 run_three_engine.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
"""
import json, os, random, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_two_engine_fresh_bank as FB
from run_two_engine_fresh_bank import *            # Engine A/B pieces + bank fix + speedup
from run_shape import evaluate_shape, rank_shape   # Engine C ranking
from shape_fitness import mean_shape_fitness
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import MacroBank, held_out

N_ROUNDS = int(os.environ.get("TE3_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("TE3_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, os.environ.get("TE3_OUT", "three_engine_results.json"))


# ---------------------------------------------------------- Engine C (shape-fitness)
def micro_phase_c(base, probes, rng, rno, bank):
    k = 16 if rno == 1 else 12
    variants = [evaluate_shape(s, probes) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_shape)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase_c(probes, bank):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_shape((name,), probes) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_shape)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- cross-tests
def cross_c_on_gate(seq_c, probes):
    v = evaluate(seq_c, probes)
    return {"gate": v["gate"], "macro_gate": v["macro_gate"],
            "bounty": v["bounty"], "punch": v["punch"]}


def cross_shape(seq, probes):
    mean_fit, min_fit, per = mean_shape_fitness(seq, probes, "BALANCED")
    return {"shape_mean": round(mean_fit, 2), "shape_min": round(min_fit, 2)}


# ---------------------------------------------------------- one line
def run_line(line, seed, probes, held):
    market = Marketplace()
    bank_a = MacroBank(cap=8, prefix="CRUNCH")
    bank_b = DiverseFreshBank(cap=8, prefix="FRESH")
    bank_c = MacroBank(cap=8, prefix="SHAPE")
    rng = random.Random(seed)
    srng = random.Random(1000 + seed + (0 if line == "m0" else 500))
    used = set()
    base_a = base_b = base_c = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # ---- Engine A: unchanged (marketplace, PROFIT)
            micro_a, champ_a = micro_phase_a(base_a, probes, rng, rno, bank_a, market)
            if champ_a is not None:
                crunch_micro_champ(champ_a, probes, bank_a, rno)
            _, macro_a = macro_phase_a(probes, bank_a, market)
            if macro_a is not None:
                base_a = (macro_a["seq"][0],)
            elif champ_a is not None:
                base_a = tuple(champ_a["seq"])
            # ---- Engine B: unchanged (fresh shapes + feedback, DiverseFreshBank)
            micro_b, conf_b, A_b, B_b = micro_phase_fresh_multi(base_b, probes, rng, rno,
                                                                bank_b, srng, used)
            cr = ({"banked": [], "reason": "no micro champion"} if micro_b is None else
                  crunch_fresh_multi(conf_b, bank_b, rno, srng, used))
            _, macro_b = macro_phase_fresh_fb(probes, bank_b, B_b)
            if macro_b is not None:
                base_b = (macro_b["seq"][0],)
            elif micro_b is not None:
                base_b = tuple(micro_b["seq"])
            # ---- Engine C: shape-fitness (mean BALANCED, SHAPE bank)
            micro_c_vars, micro_c = micro_phase_c(base_c, probes, rng, rno, bank_c)
            if micro_c is not None:
                crunch_micro_champ(micro_c, probes, bank_c, rno)
            _, macro_c = macro_phase_c(probes, bank_c)
            if macro_c is not None:
                base_c = (macro_c["seq"][0],)
            elif micro_c is not None:
                base_c = tuple(micro_c["seq"])
            # ---- Cross-test: mutual reflection, three ways
            X = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
            Hb = draw_shapes_by_block(srng, HELD_OUT_BLOCKS, 2, used, TRAIN_POOL)
            rounds.append({
                "round": rno,
                "champ_a": list(base_a), "champ_b": list(base_b), "champ_c": list(base_c),
                "bank_c": sorted(bank_c.entries),
                "cross": {"a_on_fresh": cross_a_on_fresh(base_a, X),
                           "a_on_unseen": cross_a_on_fresh(base_a, Hb),
                           "a_on_shape": cross_shape(base_a, probes),
                           "b_on_gate": cross_b_on_gate(base_b, probes),
                           "b_on_unseen": cross_a_on_fresh(base_b, Hb),
                           "b_on_shape": cross_shape(base_b, probes),
                           "c_on_gate": cross_c_on_gate(base_c, probes),
                           "c_on_fresh": cross_a_on_fresh(base_c, X),
                           "c_on_unseen": cross_a_on_fresh(base_c, Hb),
                           "c_on_shape": cross_shape(base_c, probes)}})
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_a": list(base_a), "final_b": list(base_b), "final_c": list(base_c),
                "bank_c": bank_c.snapshot(),
                "held_out_a": held_out(base_a, bank_a, held),
                "held_out_c": held_out(base_c, bank_c, held),
                "final_b_on_gate": cross_b_on_gate(base_b, probes),
                "final_c_on_gate": cross_c_on_gate(base_c, probes),
                "final_c_shape": cross_shape(base_c, probes)}
    finally:
        bank_a.uninstall()
        bank_b.uninstall()
        bank_c.uninstall()
        expr._preorder_rel.cache_clear()
        fastmoves._sites.cache_clear()
        fastmoves._nparams.cache_clear()


def _worker_task(args):
    line, s, probes, held, n_rounds, take, max_verify = args
    global N_ROUNDS, TAKE, MAX_VERIFY
    N_ROUNDS = n_rounds
    TAKE = take
    MAX_VERIFY = max_verify
    return run_line(line, s, probes, held)


def main():
    t0 = time.time()
    probes, held = build_probes(), held_out_probes()
    out = {"method": "three_engine", "take": TAKE, "runs": []}
    workers = int(os.environ.get("TE3_WORKERS", min(os.cpu_count() or 1, 2)))
    tasks = []
    for line in ("m0", "l0"):
        for s in SEEDS:
            tasks.append((line, s, probes, held, N_ROUNDS, TAKE, MAX_VERIFY))

    if workers > 1:
        with mp.Pool(workers, initializer=install_optimizations, maxtasksperchild=1) as pool:
            for r in pool.imap(_worker_task, tasks, chunksize=1):
                out["runs"].append(r)
                json.dump(out, open(RESULTS, "w"), indent=1)
                last = r["rounds"][-1]["cross"]
                print(f"{r['line']} s={r['seed']} A={r['final_a']} B={r['final_b']} C={r['final_c']} "
                      f"bankC={len(r['bank_c'])} held_a={r['held_out_a']['champ_pass']:.2f} "
                      f"held_c={r['held_out_c']['champ_pass']:.2f} "
                      f"C_shape={last['c_on_shape']['shape_mean']} C_gate={last['c_on_gate']['bounty']} "
                      f"A_shape={last['a_on_shape']['shape_mean']} B_shape={last['b_on_shape']['shape_mean']}",
                      flush=True)
    else:
        for t in tasks:
            r = _worker_task(t)
            out["runs"].append(r)
            json.dump(out, open(RESULTS, "w"), indent=1)
            last = r["rounds"][-1]["cross"]
            print(f"{r['line']} s={r['seed']} A={r['final_a']} B={r['final_b']} C={r['final_c']} "
                  f"bankC={len(r['bank_c'])} held_a={r['held_out_a']['champ_pass']:.2f} "
                  f"held_c={r['held_out_c']['champ_pass']:.2f} "
                  f"C_shape={last['c_on_shape']['shape_mean']} C_gate={last['c_on_gate']['bounty']} "
                  f"A_shape={last['a_on_shape']['shape_mean']} B_shape={last['b_on_shape']['shape_mean']}",
                  flush=True)

    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
