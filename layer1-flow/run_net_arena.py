#!/usr/bin/env python3
"""Neural-net arena, v3: a trainable low-rank Gaussian mutator.

Gemini Solution 1 (2026-11-09), built by Muse. This replaces the v2
MutatorNet arena. The v2 mutator was a brand-new net with NO learning
mechanism — it could only be randomly perturbed and selected on. This
version uses a GaussianDeltaMutator (see delta_mutator.py) that LEARNS
by continuous REINFORCE.

How it works:
- ONE mutator (a low-rank Gaussian policy over a latent z in R^K,
  K=8). It is NOT a population of mutators. The population is SAMPLES
  from this one mutator's distribution.
- Each generation: the mutator produces POP members. Member 0 is the
  incumbent (z = 0, i.e. NO delta — the unmutated patient, the
  baseline). The other members are samples z ~ N(mu, sigma^2), drawn
  in ANTITHETIC pairs (z = mu + sigma*eps and z = mu - sigma*eps) so
  the gradient signal is clean. Each sample is decoded (delta = D z)
  and applied to the FIXED patient base weights, and the mutated net
  runs the loop. The fitness of that sample is recorded.
- After all members are evaluated, advantages are computed
  (leave-one-out, normalized by a running std, clipped to +-3 — the
  same formula as EditPolicy.advantages). The mutator is updated by
  continuous REINFORCE: the Gaussian log-prob gradient times the
  advantage, plus a KL penalty against a standard normal prior. Only
  the output biases (bmu, blogstd — 2K = 16 params) are trained at
  first; the encoder and head weights stay frozen.
- The mutator PERSISTS across generations (its parameters are updated,
  not replaced). There is no "champion mutator" to carry forward —
  the mutator itself is the thing that improves. The best fitness in a
  generation is reported, but selection is by gradient, not by
  replacing the mutator.
- The current net (EditPolicy) is the patient and stays FIXED: its
  base weights never change across generations, it never gets random
  noise directly, and it never generates its own mutation. It still
  trains by REINFORCE during its own evaluation run (that is the net
  learning, not mutation), but those trained weights are discarded
  after evaluation — only the mutator learns.

Fitness is the same as v1/v2: the combined net-minus-random margin
across the four task measures (gate/7, fresh, unseen, shape/100),
mean across all rounds. "Beats random" is fitness > 0. If no member
beats random, that generation reports a null.

Cost: the full 50-round / 20-line run is ~105 min serial. The arena
defaults to a SHORT evaluation (rounds=10, lines=m0, seeds=[11]) so a
generation is fast enough to smoke-test. A champion found on a short
evaluation should be validated on a longer run before it is trusted.

Known limits (stated plainly, not hidden):
- The gate is SATURATED: random scores ~6.2/7 and the max beat-random
  margin observed is ~0.8. So the fitness margin is expected to be
  small and noisy, and the arena may return a null (no member beats
  random). That is a result, not a failure. (v1 and v2, corrected and
  uncorrected, were all effectively null.)
- The fitness signal is noisy (±0.01-0.02, comparable to the signal).
  REINFORCE on a noisy scalar reward is a weak learner. Antithetic
  pairs and the leave-one-out advantage help, but they do not remove
  the noise. A positive fitness in one generation does not prove the
  mutator learned anything — it must reproduce on held-out seeds.
- The machine has ~1.5 shared CPUs, so true parallelism is limited.
  Four workers each get ~30% CPU. The arena is structured for parallel
  evaluation, but it will not be 4x faster here.

Usage:
  python3 run_net_arena.py                      # defaults: pop 5, gens 3, rounds 10
  ARENA_POP=6 ARENA_GENS=5 ARENA_ROUNDS=10 ARENA_WORKERS=2 python3 run_net_arena.py
  ARENA_LINES=m0,l0 ARENA_SEEDS=11,22 python3 run_net_arena.py
  ARENA_MUT_LATENT=8 ARENA_MUT_HIDDEN=48 ARENA_MUT_SCALE=0.1 python3 run_net_arena.py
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
POP = int(os.environ.get("ARENA_POP", 5))
GENS = int(os.environ.get("ARENA_GENS", 3))
ROUNDS = int(os.environ.get("ARENA_ROUNDS", 10))
LINES = [s for s in os.environ.get("ARENA_LINES", "m0").split(",") if s]
SEEDS = [int(s) for s in os.environ.get("ARENA_SEEDS", "11").split(",")]
WORKERS = int(os.environ.get("ARENA_WORKERS", 1))
BASE_SEED = int(os.environ.get("ARENA_BASE_SEED", 0))
OUTDIR = os.path.join(HERE, os.environ.get("ARENA_OUTDIR", "net_arena_runs"))
MUT_LATENT = int(os.environ.get("ARENA_MUT_LATENT", 8))
MUT_HIDDEN = int(os.environ.get("ARENA_MUT_HIDDEN", 48))
MUT_SCALE = float(os.environ.get("ARENA_MUT_SCALE", 0.1))
MUT_LR = float(os.environ.get("ARENA_MUT_LR", 5e-3))
MUT_KL = float(os.environ.get("ARENA_MUT_KL", 0.02))

os.environ["NET_ROUNDS"] = str(ROUNDS)

import numpy as np
import run_net_engine as RNE
from run_net_engine import run_line, build_probes
from run_two_engine_fresh_bank import BASES
from net_policy import EditPolicy
from delta_mutator import GaussianDeltaMutator

# Keep the arena's ledger/html files out of the main net_runs/ dir.
RNE.OUTDIR = os.path.join(OUTDIR, "ledgers")
os.makedirs(RNE.OUTDIR, exist_ok=True)
os.makedirs(OUTDIR, exist_ok=True)

MEASURES = ("gate_bounty", "fresh", "unseen", "shape")
SCALES = {"gate_bounty": 7.0, "fresh": 1.0, "unseen": 1.0, "shape": 100.0}


# ------------------------------------------------------------------ weights
def target_shapes_from(policy):
    """The target net's weight arrays, in a fixed order: params first,
    then shape_params (prefixed so the keys are unique)."""
    shapes = [(k, v.shape) for k, v in policy.params.items()]
    shapes += [(("shape_" + k), v.shape) for k, v in policy.shape_params.items()]
    return shapes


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


def build_context(base_net_weights, gen, prev_best=None, prev_mean=None):
    """The mutator's context: an 81-dim vector. The first slots carry
    the patient's per-array stats (std, then mean — normalized) and
    recent arena info (previous generation's best and mean fitness,
    and the generation number). The rest are zeros. The encoder is
    frozen initially, so the context mostly matters once more layers
    are unfrozen."""
    ctx = np.zeros(81)
    keys = sorted(base_net_weights.keys())
    stds = np.array([float(np.std(base_net_weights[k])) for k in keys])
    means = np.array([float(np.mean(base_net_weights[k])) for k in keys])
    # Normalize the stats so they are O(1).
    ctx[0:len(stds)] = stds / 0.1
    ctx[16:16 + len(means)] = means / 0.1
    ctx[32] = float(prev_best) if prev_best is not None else 0.0
    ctx[33] = float(prev_mean) if prev_mean is not None else 0.0
    ctx[34] = float(gen)
    return ctx


# ------------------------------------------------------------------ evaluation
def mean_cross(runs):
    """Mean of each task measure across all rounds of all runs."""
    out = {}
    for key in MEASURES:
        vals = [x["cross"][key] for r in runs for x in r["rounds"]]
        out[key] = float(st.mean(vals)) if vals else 0.0
    return out


def eval_member(task):
    """Evaluate one sample: a latent z decoded into a delta, applied
    to the FIXED patient base weights, and the mutated net runs the
    loop on the member's (line, seed) pairs. The trained net weights
    are DISCARDED after evaluation — only the mutator learns. Returns
    the member's mean task scores and its latent (for the update)."""
    member_id = task["member_id"]
    z = task["z"]
    mu = task["mu"]
    logstd = task["logstd"]
    mutator_state = task["mutator_state"]
    base_net_weights = task["base_net_weights"]
    shapes = task["shapes"]
    lines = task["lines"]
    seeds = task["seeds"]
    probes = task["probes"]
    tag = task["tag"]
    # Rebuild the mutator from its state (so the worker has the same
    # decoder and distribution) and apply this member's latent.
    mut = GaussianDeltaMutator(shapes, latent_dim=MUT_LATENT,
                               hidden=MUT_HIDDEN, seed=0, scale=MUT_SCALE)
    mut.set_state(mutator_state)
    if z is None:
        # Incumbent: no delta (z = 0).
        mutated_net_weights = {k: np.array(v, dtype=float, copy=True)
                               for k, v in base_net_weights.items()}
    else:
        mutated_net_weights = mut.apply_delta(base_net_weights, z)
    policy = policy_from_weights(mutated_net_weights, seed=task.get("seed", 0))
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
        "z": None if z is None else [float(x) for x in z],
        "mu": [float(x) for x in mu],
        "logstd": [float(x) for x in logstd],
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

    # The current net is the patient: its base weights are FIXED (a fresh
    # EditPolicy) and never change. Only the mutator learns.
    base_policy = EditPolicy(seed=BASE_SEED)
    base_net_weights = get_weights(base_policy)
    shapes = target_shapes_from(base_policy)
    # ONE mutator (not a population of mutators). Its distribution is
    # updated by REINFORCE each generation.
    mut = GaussianDeltaMutator(shapes, latent_dim=MUT_LATENT,
                               hidden=MUT_HIDDEN, seed=BASE_SEED,
                               scale=MUT_SCALE, lr=MUT_LR, kl_coef=MUT_KL)
    refs = GaussianDeltaMutator.ref_scales_of(base_net_weights)
    mut.build_decoder(refs)
    results = {"version": "v3_gaussian", "pop": POP, "gens": GENS, "rounds": ROUNDS,
               "lines": LINES, "seeds": SEEDS, "workers": WORKERS,
               "mut_latent": MUT_LATENT, "mut_hidden": MUT_HIDDEN,
               "mut_scale": MUT_SCALE, "mut_lr": MUT_LR, "mut_kl": MUT_KL,
               "measures": list(MEASURES), "generations": []}

    prev_best = None
    prev_mean = None
    for gen in range(1, GENS + 1):
        print(f"\n=== arena v3 generation {gen}/{GENS} (pop {POP}, rounds {ROUNDS}, "
              f"lines {LINES}, seeds {SEEDS}, "
              f"mutator latent {MUT_LATENT} hidden {MUT_HIDDEN} scale {MUT_SCALE} "
              f"lr {MUT_LR} kl {MUT_KL}) ===", flush=True)
        tag = f"arena_v3_g{gen}_"
        # Random baseline once, shared across members.
        print("  random baseline ...", flush=True)
        rand_scores = eval_random(LINES, SEEDS, probes, tag)
        print(f"    random: gate={rand_scores['gate_bounty']:.3f} fresh={rand_scores['fresh']:.3f} "
              f"unseen={rand_scores['unseen']:.3f} shape={rand_scores['shape']:.1f}", flush=True)

        # Sample the population from the ONE mutator. Member 0 is the
        # incumbent (z = 0, no delta). The rest are antithetic pairs
        # around the mutator's current mean.
        ctx = build_context(base_net_weights, gen, prev_best, prev_mean)
        mu, logstd = mut.forward(ctx)
        print(f"  mutator: mu={np.round(mu, 3).tolist()} "
              f"sigma={np.round(np.exp(logstd), 3).tolist()}", flush=True)
        member_specs = [(0, None, mu, logstd)]  # incumbent, no delta
        sample_rng = np.random.default_rng(2000 + gen * 100)
        remaining = POP - 1
        while remaining > 0:
            (z_plus, mu_s, logstd_s), (z_minus, _, _) = mut.sample(
                ctx, sample_rng, antithetic=True)
            member_specs.append((len(member_specs), z_plus, mu_s, logstd_s))
            remaining -= 1
            if remaining > 0:
                member_specs.append((len(member_specs), z_minus, mu_s, logstd_s))
                remaining -= 1
        mutator_state = mut.get_state()
        tasks = []
        for m_id, z, mu_s, logstd_s in member_specs:
            tasks.append({"member_id": m_id, "z": z, "mu": mu_s,
                          "logstd": logstd_s, "mutator_state": mutator_state,
                          "base_net_weights": base_net_weights,
                          "shapes": shapes, "lines": LINES, "seeds": SEEDS,
                          "probes": probes, "tag": tag,
                          "seed": BASE_SEED + m_id})

        # Evaluate members (parallel or serial).
        if WORKERS > 1:
            import multiprocessing as mp
            with mp.Pool(processes=min(WORKERS, POP)) as pool:
                member_results = pool.map(eval_member, tasks)
        else:
            member_results = [eval_member(t) for t in tasks]

        # Fitness and advantages. The incumbent (z=None) is scored but
        # NOT used to update the mutator (it has no sampled latent).
        scored = []
        for mr in member_results:
            f, margins = fitness(mr["scores"], rand_scores)
            scored.append({"member_id": mr["member_id"], "fitness": f, "margins": margins,
                           "scores": {k: round(v, 3) for k, v in mr["scores"].items()},
                           "secs": mr["secs"],
                           "z": mr["z"], "mu": mr["mu"], "logstd": mr["logstd"]})
            kind = "incumbent (no delta)" if mr["z"] is None else "sample"
            print(f"  member {mr['member_id']} ({kind}): fitness={f:+.4f} "
                  f"(gate {margins['gate_bounty']:+.3f}, fresh {margins['fresh']:+.3f}, "
                  f"unseen {margins['unseen']:+.3f}, shape {margins['shape']:+.3f}) "
                  f"[{mr['secs']}s]", flush=True)
        sampled = [s for s in scored if s["z"] is not None]
        fitnesses = [s["fitness"] for s in sampled]
        advs = mut.advantages(fitnesses)
        # REINFORCE update on the mutator (output biases only).
        samples = [(np.array(s["z"]), np.array(s["mu"]),
                    np.array(s["logstd"]), a)
                   for s, a in zip(sampled, advs)]
        upd = mut.update_delta(samples)
        best = max(scored, key=lambda d: d["fitness"])
        best_sampled = max(sampled, key=lambda d: d["fitness"]) if sampled else best
        beats = best_sampled["fitness"] > 0
        print(f"  best sampled: member {best_sampled['member_id']} "
              f"fitness={best_sampled['fitness']:+.4f} "
              f"{'BEATS RANDOM' if beats else 'does NOT beat random (null)'}", flush=True)
        print(f"  mutator update: loss={upd['loss']:.4f} n={upd['n']} "
              f"grad_norm={upd['grad_norm']:.4f}", flush=True)
        mu_after, logstd_after = mut.forward(ctx)
        print(f"  mutator after update: mu={np.round(mu_after, 3).tolist()} "
              f"sigma={np.round(np.exp(logstd_after), 3).tolist()}", flush=True)
        prev_best = best_sampled["fitness"]
        prev_mean = float(st.mean(fitnesses)) if fitnesses else 0.0

        # Save the mutator's state and the generation's results.
        mut_path = os.path.join(OUTDIR, f"arena_v3_gen{gen}_mutator.npz")
        mut.save(mut_path)
        gen_rec = {"gen": gen, "random": {k: round(v, 3) for k, v in rand_scores.items()},
                   "members": scored, "best_sampled": best_sampled["member_id"],
                   "best_fitness": best_sampled["fitness"],
                   "beats_random": beats,
                   "mutator_update": {k: upd[k] for k in ("loss", "n", "grad_norm")},
                   "mu_after": [round(float(x), 4) for x in mu_after],
                   "logstd_after": [round(float(x), 4) for x in logstd_after],
                   "mutator_weights": mut_path}
        results["generations"].append(gen_rec)
        json.dump(results, open(os.path.join(OUTDIR, "arena_v3_results.json"), "w"), indent=2)

    print(f"\n=== arena v3 done: {GENS} generations ===", flush=True)
    for g in results["generations"]:
        print(f"  gen {g['gen']}: best sampled member {g['best_sampled']} "
              f"fitness={g['best_fitness']:+.4f} "
              f"{'BEATS RANDOM' if g['beats_random'] else 'null'}", flush=True)
    print(f"results: {os.path.join(OUTDIR, 'arena_v3_results.json')}", flush=True)
    return results


if __name__ == "__main__":
    run_arena()
