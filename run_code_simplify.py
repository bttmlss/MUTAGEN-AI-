#!/usr/bin/env python3
"""run_code_simplify: the Coding D loop (Stages 4, 5, 7, 8).

Two populations, Pareto selection, no weights (Adrian's non-negotiables):

  Champion archive — the Pareto frontier of behavior-preserving
  candidates. A candidate enters iff its vector is not dominated by
  any current champion and is not already present. The original
  (bloated) program is the initial champion and is never discarded.

  Bridge archive — temporary expansions. A candidate enters iff it
  (1) preserves behavior and scope, (2) stays within the AST growth
  limit (default: node count <= 1.5x the best champion's node count),
  and (3) creates at least one NEW simplification opportunity: some
  simplification move that had zero sites on its parent now has >= 1
  site on it. A bridge is not an improvement, it is a temporary
  search path. It survives two generations; if it produces no
  champion in that horizon it is discarded. The engine retains the
  original champion throughout and never sacrifices its best result
  to explore.

Selection is Pareto on the four-metric vector (N, L, B, D) — there is
no weighted score in V1, so there is nothing to game by trading one
metric against another.

Usage:
  python3 run_code_simplify.py            # small default experiment
  CDS_ROUNDS=6 CDS_SEEDS=11 CDS_ARMS=D8 python3 run_code_simplify.py
"""
import json
import os
import random
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import node_count, render
from code_bloat import (ALL_FAMILIES, FAMILIES, HELD_OUT_FAMILIES,
                        clean_programs, generate_challenge)
from code_complexity import complexity_vector, dominates, format_vector
from code_simplify_bank import SimplifyBank
from code_simplify_eval import (branch_coverage_inputs, verify_candidate)
from code_simplify_moves import (ALL_MOVE_NAMES, G_MOVE_NAMES,
                                 NEW_MOVE_NAMES, SIMPLIFY_MOVE_NAMES,
                                 count_sites, move_results)

DEFAULT_ROUNDS = int(os.environ.get("CDS_ROUNDS", "4"))
DEFAULT_SEEDS = [int(s) for s in os.environ.get("CDS_SEEDS", "11").split(",")]
DEFAULT_ARMS = os.environ.get("CDS_ARMS", "D8").split(",")
GROWTH_LIMIT = float(os.environ.get("CDS_GROWTH", "1.5"))
HORIZON = int(os.environ.get("CDS_HORIZON", "2"))


# ---------------------------------------------------------------- the loop


def _best_champion(champions):
    """The champion with the smallest node count (tie-break: smallest
    L+B+D, then smallest depth)."""
    return min(champions,
               key=lambda e: (e["vector"][0],
                              e["vector"][1] + e["vector"][2] + e["vector"][3],
                              e["vector"][3]))


def _dominating_champion(champions, original_vec):
    """Among champions that Pareto-dominate the original, the one with
    the smallest node count. None when no champion dominates the
    original (the run did not achieve a Pareto improvement)."""
    dom = [e for e in champions if dominates(e["vector"], original_vec)]
    return _best_champion(dom) if dom else None


def simplify_program(bloated, seed=0, rounds=6, moves=None,
                     growth_limit=GROWTH_LIMIT, horizon=HORIZON,
                     extra_inputs=None, held_out=None, verbose=False):
    """Run the champion+bridge loop on ONE bloated program.

    Returns a result dict: original vector, final champion (and
    whether it Pareto-dominates the original), archive sizes, bridge
    statistics (created / paid off / detour rate), behavior/scope pass
    rates over all candidates, per-move application records (for the
    macro bank), and the full round history."""
    moves = list(moves) if moves is not None else list(ALL_MOVE_NAMES)
    extra_inputs = extra_inputs if extra_inputs is not None \
        else branch_coverage_inputs(bloated)
    rng = random.Random(seed)
    _ = rng  # moves are enumerated exhaustively; the seed is recorded
    # for reproducibility of any future randomized choice.
    original_vec = complexity_vector(bloated)
    champions = [{"id": 0, "tree": bloated, "vector": original_vec,
                  "move": None, "parent": None, "bridge_ancestor": None,
                  "generation": 0}]
    bridges = []
    next_id = 1
    n_candidates = 0
    n_verified = 0
    n_beh_fail = 0
    n_scope_fail = 0
    move_records = []   # (move, before_vec, after_vec, beh_ok, scope_ok)
    bridges_created = 0
    bridges_paid_off = set()
    history = []
    for r in range(1, rounds + 1):
        new_champions = 0
        new_bridges = 0
        # Every archive member is a parent this round.
        parents = list(champions) + list(bridges)
        bridge_ids = {b["id"] for b in bridges}
        for parent in parents:
            parent_sites = {m: count_sites(parent["tree"], m)
                            for m in SIMPLIFY_MOVE_NAMES}
            for move in moves:
                try:
                    results = move_results(parent["tree"], move)
                except Exception:
                    continue
                for cand in results:
                    n_candidates += 1
                    ok, why = verify_candidate(bloated, cand,
                                               extra_inputs, held_out)
                    beh_ok = "scope:" not in (why or "")
                    if not ok:
                        if beh_ok:
                            n_beh_fail += 1
                        else:
                            n_scope_fail += 1
                    else:
                        n_verified += 1
                    vec = complexity_vector(cand)
                    move_records.append((move, parent["vector"], vec,
                                         ok and beh_ok, ok))
                    if not ok:
                        continue
                    if any(c["vector"] == vec for c in champions):
                        continue  # same vector already in the archive
                    if any(dominates(c["vector"], vec)
                           for c in champions):
                        # Dominated by a champion: bridge candidate?
                        best_n = _best_champion(champions)["vector"][0]
                        if node_count(cand) > growth_limit * best_n:
                            continue
                        cand_sites = {m: count_sites(cand, m)
                                      for m in SIMPLIFY_MOVE_NAMES}
                        opens = any(parent_sites[m] == 0
                                    and cand_sites[m] >= 1
                                    for m in SIMPLIFY_MOVE_NAMES)
                        if not opens:
                            continue
                        ancestor = parent["id"] \
                            if parent["id"] in bridge_ids \
                            else parent.get("bridge_ancestor")
                        bridges.append({
                            "id": next_id, "tree": cand, "vector": vec,
                            "move": move, "parent": parent["id"],
                            "bridge_ancestor": ancestor,
                            "generation": r, "age": 0,
                            "paid_off": False})
                        next_id += 1
                        bridges_created += 1
                        new_bridges += 1
                        continue
                    # Not dominated and not a duplicate: champion.
                    ancestor = parent["id"] \
                        if parent["id"] in bridge_ids \
                        else parent.get("bridge_ancestor")
                    champions.append({
                        "id": next_id, "tree": cand, "vector": vec,
                        "move": move, "parent": parent["id"],
                        "bridge_ancestor": ancestor,
                        "generation": r})
                    next_id += 1
                    new_champions += 1
                    if ancestor is not None:
                        bridges_paid_off.add(ancestor)
                        for b in bridges:
                            if b["id"] == ancestor:
                                b["paid_off"] = True
                    # Prune champions this candidate dominates. The
                    # original (id 0) is pinned and never pruned: the
                    # engine retains it throughout and never sacrifices
                    # its best result to explore.
                    champions = [c for c in champions
                                 if c["id"] == 0 or c["vector"] == vec
                                 or not dominates(vec, c["vector"])]
        # Age the bridges; discard those past the horizon.
        survivors = []
        for b in bridges:
            b["age"] += 1
            if b["age"] <= horizon:
                survivors.append(b)
        bridges = survivors
        history.append({"round": r, "champions": len(champions),
                        "bridges": len(bridges),
                        "new_champions": new_champions,
                        "new_bridges": new_bridges,
                        "candidates": n_candidates})
        if verbose:
            print(f"  round {r}: champions={len(champions)} "
                  f"bridges={len(bridges)} +{new_champions}/+{new_bridges}",
                  flush=True)
        if new_champions == 0 and new_bridges == 0:
            break  # fixpoint: no move fires anywhere anymore
    final = _dominating_champion(champions, original_vec)
    best = _best_champion(champions)
    return {
        "original_vector": original_vec,
        "final_champion_vector": final["vector"] if final else None,
        "final_champion": render(final["tree"]) if final else None,
        "pareto_improved": final is not None,
        "best_vector": best["vector"],
        "best_program": render(best["tree"]),
        "n_champions": len(champions),
        "n_bridges": len(bridges),
        "bridges_created": bridges_created,
        "bridges_paid_off": len(bridges_paid_off),
        "detour_rate": (len(bridges_paid_off) / bridges_created
                        if bridges_created else 0.0),
        "candidates": n_candidates,
        "verified": n_verified,
        "behavior_failures": n_beh_fail,
        "scope_failures": n_scope_fail,
        "move_records": move_records,
        "history": history,
        "rounds_run": len(history),
    }


def random_control(bloated, seed=0, steps=24, moves=None,
                   extra_inputs=None):
    """Random mutation control: a random walk that accepts any
    behavior/scope-preserving candidate, with no Pareto selection and
    no bridges. Reports the best (smallest-N) vector seen. If this
    reaches the same reduction as the D loop, the search is not doing
    the work — the moves are."""
    moves = list(moves) if moves is not None else list(ALL_MOVE_NAMES)
    extra_inputs = extra_inputs if extra_inputs is not None \
        else branch_coverage_inputs(bloated)
    rng = random.Random(seed)
    original_vec = complexity_vector(bloated)
    cur, cur_vec = bloated, original_vec
    best_vec, best_prog = original_vec, bloated
    n_tried = n_ok = 0
    for _ in range(steps):
        move = rng.choice(moves)
        try:
            results = move_results(cur, move)
        except Exception:
            continue
        if not results:
            continue
        cand = rng.choice(results)
        n_tried += 1
        ok, _ = verify_candidate(bloated, cand, extra_inputs)
        if not ok:
            continue
        n_ok += 1
        cur, cur_vec = cand, complexity_vector(cand)
        if cur_vec[0] < best_vec[0]:
            best_vec, best_prog = cur_vec, cur
    return {"original_vector": original_vec, "best_vector": best_vec,
            "best_program": render(best_prog), "tried": n_tried,
            "accepted": n_ok,
            "pareto_improved": dominates(best_vec, original_vec)}


# ---------------------------------------------------------------- experiment


def _run_arm(arm, challenges, rounds, growth_limit, horizon, seed):
    """Run one arm over a list of challenges.
    challenges: [(program_id, family, bloated, clean)]. Returns the
    per-challenge results and the move records for banking."""
    moves = {"D8": list(ALL_MOVE_NAMES),
             "D4": list(G_MOVE_NAMES),
             "random": list(ALL_MOVE_NAMES)}[arm]
    per = []
    records = []
    for pid, family, bloated, _clean in challenges:
        if arm == "random":
            r = random_control(bloated, seed=seed, steps=rounds * 4,
                               moves=moves)
            r["program_id"] = pid
            r["family"] = family
            per.append(r)
            continue
        r = simplify_program(bloated, seed=seed, rounds=rounds,
                             moves=moves, growth_limit=growth_limit,
                             horizon=horizon)
        r["program_id"] = pid
        r["family"] = family
        per.append(r)
        for (move, before, after, beh_ok, scope_ok) in r["move_records"]:
            if move in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                        "IDENTITY_REDUCE", "BRANCH_FOLD"):
                records.append((move, before, after, beh_ok, scope_ok,
                                family, pid))
    return per, records


def run_experiment(seeds=DEFAULT_SEEDS, rounds=DEFAULT_ROUNDS,
                   families=("identity", "branch", "binding", "mixed"),
                   held_out_families=("heldout_deep_nest",
                                      "heldout_const_branch",
                                      "heldout_unused"),
                   arms=DEFAULT_ARMS, clean_names=("C1", "C2", "C3", "C4"),
                   growth_limit=GROWTH_LIMIT, horizon=HORIZON,
                   verbose=False):
    """Stage 7 (experimental comparison) + Stage 8 (held-out
    evaluation). Runs each arm over bloated programs from the training
    families, banks macros from the D8 arm's move records, then
    verifies the banked moves on held-out families.

    Arms: "D8" (D loop, all 8 moves), "D4" (D loop, G moves only),
    "random" (random mutation control). The Engine G baseline
    (run_engine_g.py as-is) is a separate engine; its published
    code_score is the reference for "existing coding capability",
    not re-run here."""
    t0 = time.time()
    bank = SimplifyBank()
    results = {"seeds": list(seeds), "rounds": rounds,
               "families": list(families),
               "held_out_families": list(held_out_families),
               "arms": list(arms), "growth_limit": growth_limit,
               "horizon": horizon, "per_arm": {}, "bank": None,
               "secs": 0.0}
    for arm in arms:
        arm_per = []
        arm_records = []
        for seed in seeds:
            challenges = []
            for family in families:
                for cname in clean_names:
                    pid = f"{family}/{cname}/s{seed}"
                    bloated, clean = generate_challenge(cname, family,
                                                        seed)
                    challenges.append((pid, family, bloated, clean))
            per, records = _run_arm(arm, challenges, rounds,
                                    growth_limit, horizon, seed)
            arm_per.extend(per)
            arm_records.extend(records)
        # Banking uses the D8 arm's records (the full vocabulary).
        if arm == "D8":
            for rec in arm_records:
                bank.record_application(*rec)
            # Held-out verification for each banked-move candidate.
            for seed in seeds:
                for family in held_out_families:
                    for cname in clean_names:
                        pid = f"{family}/{cname}/s{seed}"
                        bloated, _clean = generate_challenge(
                            cname, family, seed)
                        for move in ("REMOVE_UNUSED", "DEDUP_LET",
                                     "CONSTANT_FOLD", "IDENTITY_REDUCE",
                                     "BRANCH_FOLD"):
                            try:
                                outs = move_results(bloated, move)
                            except Exception:
                                continue
                            if not outs:
                                continue
                            ok_all = True
                            for cand in outs:
                                ok, _ = verify_candidate(
                                    bloated, cand,
                                    branch_coverage_inputs(bloated))
                                if not ok or not dominates(
                                        complexity_vector(cand),
                                        complexity_vector(bloated)):
                                    ok_all = False
                                    break
                            bank.record_held_out(move, pid, ok_all)
            for move in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                         "IDENTITY_REDUCE", "BRANCH_FOLD"):
                bank.bank(move)
        results["per_arm"][arm] = _summarize_arm(arm, arm_per)
        results["per_arm"][arm]["detail"] = [
            {k: v for k, v in r.items() if k != "move_records"}
            for r in arm_per]
    results["bank"] = bank.snapshot()
    results["secs"] = round(time.time() - t0, 1)
    return results


def _summarize_arm(arm, per):
    n = len(per)
    improved = [r for r in per if r.get("pareto_improved")]
    n_red = [r["original_vector"][0] - r["best_vector"][0]
             for r in per]
    beh_fail = sum(r.get("behavior_failures", 0) for r in per)
    scope_fail = sum(r.get("scope_failures", 0) for r in per)
    detours = [r.get("detour_rate", 0.0) for r in per
               if "detour_rate" in r]
    worst = {}
    for r in per:
        fam = r["family"]
        red = r["original_vector"][0] - r["best_vector"][0]
        worst[fam] = max(worst.get(fam, 0), red)
    return {"arm": arm, "challenges": n,
            "pareto_improved": f"{len(improved)}/{n}",
            "mean_node_reduction": round(sum(n_red) / max(1, n), 2),
            "worst_family_reduction": worst,
            "behavior_failures": beh_fail,
            "scope_failures": scope_fail,
            "mean_detour_rate": round(sum(detours) / max(1, len(detours)), 3)
                                if detours else None}


def main():
    print("Coding D — experimental comparison (Stages 7+8)", flush=True)
    print(f"rounds={DEFAULT_ROUNDS} seeds={DEFAULT_SEEDS} "
          f"arms={DEFAULT_ARMS} growth={GROWTH_LIMIT} horizon={HORIZON}",
          flush=True)
    res = run_experiment(verbose=True)
    for arm, s in res["per_arm"].items():
        print(f"[{arm}] challenges={s['challenges']} "
              f"pareto_improved={s['pareto_improved']} "
              f"mean_node_reduction={s['mean_node_reduction']} "
              f"worst_family={s['worst_family_reduction']} "
              f"beh_fail={s['behavior_failures']} "
              f"scope_fail={s['scope_failures']} "
              f"detour={s['mean_detour_rate']}", flush=True)
    print("bank:", {k: (v["successes"], v["failures"], v["banked"])
                    for k, v in res["bank"].items()}, flush=True)
    print(f"({res['secs']}s)", flush=True)
    json.dump(res, open(os.path.join(HERE, "code_simplify_results.json"),
                        "w"), indent=1)
    print("wrote code_simplify_results.json", flush=True)


if __name__ == "__main__":
    main()
