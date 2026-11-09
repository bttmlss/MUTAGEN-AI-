#!/usr/bin/env python3
"""Neural-net arena: evolve the single-net prediction machine by population.

This arena targets the neural net itself (not the code around it). It spins
up entire versions of the net loop, one per population member, gives each
member's net a small mutation, runs them in parallel on the same lines and
seeds, and keeps the champion that beats random. Then it iterates on that
champion and loops.

Design (Muse's calls, 2026-11-09):
- Population: P members. Member 0 is the incumbent (the base weights,
  unmutated). Members 1..P-1 are the base weights plus a small Gaussian
  mutation. The base for generation 0 is a fresh EditPolicy (seed 0).
- Mutation: add N(0, sigma * scale) to every weight array, where scale is
  the array's own std (or 1.0 for an all-zero array). sigma defaults to
  0.1, so each weight moves by ~10% of its array's scale. A "small"
  mutation by construction.
- Evaluation: each member runs the net arm (arm="net", training ON, the
  real operating mode) on the SAME (line, seed) pairs, in the SAME order,
  so the comparison is paired and the only difference is the net's
  weights. One policy object per member, reused across its pairs (like
  pretrain mode), so the member has a single trained net at the end and
  the champion's final weights can be carried forward. The random arm
  runs once on the same pairs as the shared baseline.
- Fitness: the combined net-minus-random margin. For each of the four
  task measures (gate_bounty 0-7, fresh 0-1, unseen 0-1, shape ~0-100),
  margin = member - random, normalized by the measure's scale (7, 1, 1,
  100). Fitness is the mean of the four normalized margins, using the
  mean across all rounds (more stable than the final round for short
  evaluations). "Beats random" is fitness > 0. The individual margins
  are reported alongside, so the size of any win is visible.
- Champion: the member with the highest fitness. Its final trained
  weights become the base for the next generation. If no member has
  fitness > 0, that generation reports a null (no champion beats
  random) and still carries forward the best member, clearly labeled.
- Parallelism: members are evaluated in parallel with a process pool
  (workers = min(population, 4) by default). Each member's evaluation is
  independent (its own policy, its own tag so ledger/html files do not
  collide). workers=1 runs serially (the fallback that always works).
- Cost: the full 50-round / 20-line run is ~105 min serial. The arena
  defaults to a SHORT evaluation (rounds=10, lines=m0, seeds=[11]) so a
  generation is fast enough to smoke-test. Rounds/lines/seeds are
  configurable; a champion found on a short evaluation should be
  validated on a longer run before it is trusted.

Known limits (stated plainly, not hidden):
- The gate is SATURATED: random scores ~6.2/7 and the max beat-random
  margin observed is ~0.8. So the fitness margin is expected to be
  small and noisy, and the arena may return a null (no champion beats
  random). That is a result, not a failure.
- The machine has ~1.5 shared CPUs, so true parallelism is limited.
  Four workers each get ~30% CPU. The arena is structured for parallel
  evaluation, but it will not be 4x faster here.

Usage:
  python3 run_net_arena.py                      # defaults: pop 4, gens 3, rounds 10
  ARENA_POP=6 ARENA_GENS=5 ARENA_ROUNDS=10 ARENA_WORKERS=2 python3 run_net_arena.py
  ARENA_LINES=m0,l0 ARENA_SEEDS=11,22 python3 run_net_arena.py
"""
import copy
import json
import os
import random
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- config (env vars). NET_ROUNDS must be set BEFORE importing run_net_engine,
# because that module reads it at import time.
POP = int(os.environ.get("ARENA_POP", 4))
GENS = int(os.environ.get("ARENA_GENS", 3))
ROUNDS = int(os.environ.get("ARENA_ROUNDS", 10))
LINES = [s for s in os.environ.get("ARENA_LINES", "m0").split(",") if s]
SEEDS = [int(s) for s in os.environ.get("ARENA_SEEDS", "11").split(",")]
SIGMA = float(os.environ.get("ARENA_SIGMA", 0.1))
WORKERS = int(os.environ.get("ARENA_WORKERS", 1))
BASE_SEED = int(os.environ.get("ARENA_BASE_SEED", 0))
OUTDIR = os.path.join(HERE, os.environ.get("ARENA_OUTDIR", "net_arena_runs"))

os.environ["NET_ROUNDS"] = str(ROUNDS)

import numpy as np
import run_net_engine as RNE
from run_net_engine import run_line, build_probes
from run_two_engine_fresh_bank import BASES
from net_policy import EditPolicy

# Keep the arena's ledger/html files out of the main net_runs/ dir.
RNE.OUTDIR = os.path.join(OUTDIR, "ledgers")
os.makedirs(RNE.OUTDIR, exist_ok=True)
os.makedirs(OUTDIR, exist_ok=True)

MEASURES = ("gate_bounty", "fresh", "unseen", "shape")
SCALES = {"gate_bounty": 7.0, "fresh": 1.0, "unseen": 1.0, "shape": 100.0}


# ------------------------------------------------------------------ mutation
def mutate_weights(weights, sigma, rng):
    """Return a new weight dict: each array plus Gaussian noise.

    Noise std for an array is sigma * max(1.0, std of that array), so the
    mutation is ~sigma of each array's own scale (absolute sigma for an
    all-zero array, which wakes it up slightly)."""
    out = {}
    for k, arr in weights.items():
        a = np.asarray(arr, dtype=float)
        s = float(np.std(a)) if a.size else 0.0
        scale = max(1.0, s)
        out[k] = a + rng.normal(0.0, sigma * scale, size=a.shape)
    return out


def get_weights(policy):
    """Extract a policy's learnable weights as plain numpy dicts."""
    w = {k: np.array(v, dtype=float, copy=True) for k, v in policy.params.items()}
    for k, v in policy.shape_params.items():
        w["shape_" + k] = np.array(v, dtype=float, copy=True)
    return w


def policy_from_weights(weights, seed=0):
    """A fresh EditPolicy whose learnable weights are replaced by `weights`.

    Optimizer state and the anchor start fresh (zero/neutral), as in
    __init__ and in load(). The weights are the only thing carried over.
    """
    pol = EditPolicy(seed=seed)
    for k, v in weights.items():
        if k.startswith("shape_"):
            pol.shape_params[k[len("shape_"):]] = np.array(v, dtype=float, copy=True)
        elif k in pol.params:
            pol.params[k] = np.array(v, dtype=float, copy=True)
    return pol


# ------------------------------------------------------------------ evaluation
def mean_cross(runs):
    """Mean of each task measure across all rounds of all runs."""
    out = {}
    for key in MEASURES:
        vals = [x["cross"][key] for r in runs for x in r["rounds"]]
        out[key] = float(st.mean(vals)) if vals else 0.0
    return out


def eval_member(task):
    """Evaluate one population member. `task` is a dict; returns a dict.

    Runs the net arm on the member's (line, seed) pairs, in order, reusing
    one policy object (so the member has a single trained net at the end).
    Returns the member's mean task scores and its final trained weights.
    """
    member_id = task["member_id"]
    weights = task["weights"]
    lines = task["lines"]
    seeds = task["seeds"]
    probes = task["probes"]
    tag = task["tag"]
    policy = policy_from_weights(weights, seed=task.get("seed", 0))
    runs = []
    t0 = time.time()
    for line in lines:
        for s in seeds:
            r, policy = run_line("net", line, s, probes, policy=policy,
                                 tag=f"{tag}m{member_id}_")
            runs.append(r)
    return {
        "member_id": member_id,
        "scores": mean_cross(runs),
        "final_weights": get_weights(policy),
        "secs": round(time.time() - t0, 1),
    }


def eval_random(lines, seeds, probes, tag):
    """The shared random baseline on the same (line, seed) pairs."""
    runs = []
    for line in lines:
        for s in seeds:
            r, _ = run_line("random", line, s, probes, tag=f"{tag}rand_")
            runs.append(r)
    return mean_cross(runs)


def fitness(member_scores, random_scores):
    """Combined net-minus-random margin (mean of the four normalized margins).

    Returns (fitness, margins_dict). fitness > 0 means the member beats
    random on average across the four measures.
    """
    margins = {}
    for key in MEASURES:
        margins[key] = round((member_scores[key] - random_scores[key]) / SCALES[key], 4)
    return round(float(st.mean(margins.values())), 4), margins


# ------------------------------------------------------------------ arena
def run_arena():
    probes = build_probes()
    for line in LINES:
        if line not in BASES:
            raise ValueError(f"Unknown line '{line}'. BASES are {sorted(BASES)}.")
    rng = random.Random(1234)
    np_rng = np.random.default_rng(1234)

    base_policy = EditPolicy(seed=BASE_SEED)
    base_weights = get_weights(base_policy)
    results = {"pop": POP, "gens": GENS, "rounds": ROUNDS, "lines": LINES,
               "seeds": SEEDS, "sigma": SIGMA, "workers": WORKERS,
               "measures": list(MEASURES), "generations": []}

    for gen in range(1, GENS + 1):
        print(f"\n=== arena generation {gen}/{GENS} (pop {POP}, rounds {ROUNDS}, "
              f"lines {LINES}, seeds {SEEDS}, sigma {SIGMA}) ===", flush=True)
        tag = f"arena_g{gen}_"
        # Random baseline once, shared across members.
        print("  random baseline ...", flush=True)
        rand_scores = eval_random(LINES, SEEDS, probes, tag)
        print(f"    random: gate={rand_scores['gate_bounty']:.3f} fresh={rand_scores['fresh']:.3f} "
              f"unseen={rand_scores['unseen']:.3f} shape={rand_scores['shape']:.1f}", flush=True)

        # Spawn the population. Member 0 is the incumbent (unmutated base).
        tasks = []
        for m in range(POP):
            w = base_weights if m == 0 else mutate_weights(base_weights, SIGMA, np_rng)
            tasks.append({"member_id": m, "weights": w, "lines": LINES, "seeds": SEEDS,
                          "probes": probes, "tag": tag, "seed": BASE_SEED + m})

        # Evaluate members (parallel or serial).
        if WORKERS > 1:
            import multiprocessing as mp
            with mp.Pool(processes=min(WORKERS, POP)) as pool:
                member_results = pool.map(eval_member, tasks)
        else:
            member_results = [eval_member(t) for t in tasks]

        # Fitness and champion.
        scored = []
        for mr in member_results:
            f, margins = fitness(mr["scores"], rand_scores)
            scored.append({"member_id": mr["member_id"], "fitness": f, "margins": margins,
                           "scores": {k: round(v, 3) for k, v in mr["scores"].items()},
                           "secs": mr["secs"]})
            print(f"  member {mr['member_id']}: fitness={f:+.4f} "
                  f"(gate {margins['gate_bounty']:+.3f}, fresh {margins['fresh']:+.3f}, "
                  f"unseen {margins['unseen']:+.3f}, shape {margins['shape']:+.3f}) "
                  f"[{mr['secs']}s]", flush=True)
        scored.sort(key=lambda d: d["fitness"], reverse=True)
        best = scored[0]
        beats = best["fitness"] > 0
        print(f"  champion: member {best['member_id']} fitness={best['fitness']:+.4f} "
              f"{'BEATS RANDOM' if beats else 'does NOT beat random (null)'}", flush=True)

        # The champion's final trained weights become the next base.
        champ_result = next(mr for mr in member_results if mr["member_id"] == best["member_id"])
        base_weights = champ_result["final_weights"]

        # Save the champion's weights and the generation's results.
        champ_path = os.path.join(OUTDIR, f"arena_gen{gen}_champion.npz")
        champ_pol = policy_from_weights(base_weights, seed=BASE_SEED)
        champ_pol.save(champ_path)
        gen_rec = {"gen": gen, "random": {k: round(v, 3) for k, v in rand_scores.items()},
                   "members": scored, "champion": best["member_id"],
                   "champion_fitness": best["fitness"], "beats_random": beats,
                   "champion_weights": champ_path}
        results["generations"].append(gen_rec)
        json.dump(results, open(os.path.join(OUTDIR, "arena_results.json"), "w"), indent=2)

    print(f"\n=== arena done: {GENS} generations ===", flush=True)
    for g in results["generations"]:
        print(f"  gen {g['gen']}: champion member {g['champion']} "
              f"fitness={g['champion_fitness']:+.4f} "
              f"{'BEATS RANDOM' if g['beats_random'] else 'null'}", flush=True)
    print(f"results: {os.path.join(OUTDIR, 'arena_results.json')}", flush=True)
    return results


if __name__ == "__main__":
    run_arena()
