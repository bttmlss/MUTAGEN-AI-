"""Sweep the wired-up layer-1 flow to gather data: many arena generations.

Stage one (loop_until_pass) is deterministic from SEED_M0, so it runs
once up front and its champion is recorded. The arena then runs for
`generations` generations, each with a fresh arena seed, carrying the
live net forward in memory and on disk (live_net.npz): a unique variant
win copies its weights into the live net and saves them, so later
generations start from the evolved net. A tie races checkpoint vs
scorched earth; a race win names a sequence, so no weights move.

Run: python3 run_layer1_sweep.py [generations]
Writes: layer1_sweep_results.json
"""
import json
import random
import sys
import time

from layer1_repeat_round import loop_until_pass
from mutation import SEED_M0
from net_arena import _score_picker, load_live_net, stage_arena
from net_picks_move import MovePickerPolicy
from run_design_b import build_probes

OUT_PATH = "layer1_sweep_results.json"


def run_sweep(generations=30, scale=0.27, stop_column=False,
              stop_cap_scale=1.0):
    probes = build_probes()
    parent = tuple(SEED_M0)
    t0 = time.perf_counter()

    print("stage one (once): loop_until_pass from SEED_M0")
    log = loop_until_pass(parent, probes, rounds=8)
    champion = None
    for info in log:
        if info.get("champion"):
            champion = info["champion"]
    print(f"  champion: {champion}")

    live_net = load_live_net()
    if live_net is None:
        # One fresh live net (seed 11) for the whole sweep, so the early
        # generations measure the same net until the first win saves an
        # evolved one. Passing None would re-randomize it every generation.
        live_net = MovePickerPolicy(seed=11)
        print("  live net: fresh (seed 11)")
    else:
        print("  live net: loaded from a previous run")

    gens = []
    for gen in range(generations):
        seed = 11 + gen
        arena = stage_arena(variants=16, trials=1, seed=seed, scale=scale,
                            live_net=live_net, stop_column=stop_column,
                            stop_cap_scale=stop_cap_scale)
        # stage_arena mutates the passed live net in place on a win and
        # saves it, so the same object carries the evolution forward.
        # What does the live net pick greedily now?
        pick_score, pick_seq = _score_picker(
            live_net, parent, probes, random.Random(seed))
        row = {
            "gen": gen,
            "seed": seed,
            "live_last": arena["last"],
            "floor": arena["floor"],
            "variant_bests": [v["best"] for v in arena["variants"]],
            "variant_slopes": [v["slope"] for v in arena["variants"]],
            "variant_bar_pass": [v["bar_pass"] for v in arena["variants"]],
            "variant_keys": [list(v["qkey"]) for v in arena["variants"]],
            "variant_evens": [v["even"] for v in arena["variants"]],
            "variant_seqs": [v["seq"] for v in arena["variants"]],
            "live_qkey": list(arena["last_qkey"]),
            "bar_min": arena["bar_min"],
            "written": arena["written"],
            "written_seq": arena.get("written_seq"),
            "winner_even": arena.get("winner_even"),
            "macro_prune": arena.get("macro_prune"),
            "race_path": arena["race"]["path"] if arena.get("race") else None,
            "tied_variants": arena.get("tied_variants"),
            "live_updated": arena["live_updated"],
            "fitback": arena.get("fitback"),
            "live_pick_score": pick_score,
            "live_pick_seq": pick_seq,
        }
        # Was this write-back decided by QUALITY, not repeats? True
        # when the written variant beat another variant that had
        # strictly MORE repeats -- under the old repeats-first
        # ranking that variant would have won; under the gate design
        # repeats do not rank, so the shorter / more even pick wins.
        # (Replaces the old length/color tie-break flags: with the
        # quality key, beating a higher-repeat pick on quality IS
        # the tie-break that matters.)
        row["quality_win"] = False
        if isinstance(arena["written"], int):
            w = arena["variants"][arena["written"] - 1]
            row["quality_win"] = any(
                v["best"] > w["best"]
                for v in arena["variants"] if v is not w)
        gens.append(row)
        fb = arena.get("fitback")
        fb_s = (f" fitback {fb['verdict']}: {fb['reason']}"
                if fb is not None else "")
        win_s = ""
        if isinstance(arena["written"], int):
            w = arena["variants"][arena["written"] - 1]
            win_s = (f" winner {w['best']} reps len {len(w['seq'])}"
                     f" even {w['even']}"
                     f"{' QUALITY-WIN' if row['quality_win'] else ''}")
        if arena.get("macro_prune") is not None:
            mp = arena["macro_prune"]
            win_s += (f" PRUNED len {len(mp['from'])}->{len(mp['to'])}")
        print(f"gen {gen:2d} seed {seed}: live {arena['last']} floor {arena['floor']} "
              f"variants {row['variant_bests']} written {arena['written']} "
              f"race {row['race_path']} updated {arena['live_updated']} "
              f"pick {pick_score} {pick_seq}{win_s}{fb_s}")

    payload = {
        "champion": champion,
        "generations": gens,
        "n_unique_wins": sum(1 for g in gens
                             if isinstance(g["written"], int)),
        "n_race_wins": sum(1 for g in gens if g["race_path"] is not None),
        "n_live_updates": sum(1 for g in gens if g["live_updated"]),
        "n_quality_wins": sum(1 for g in gens if g["quality_win"]),
        "n_macro_prunes": sum(1 for g in gens if g.get("macro_prune")),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {OUT_PATH}")
    print(f"unique wins: {payload['n_unique_wins']}, "
          f"race wins: {payload['n_race_wins']}, "
          f"live updates: {payload['n_live_updates']}, "
          f"quality wins (beat a higher-repeat pick): "
          f"{payload['n_quality_wins']}, "
          f"macro prunes: {payload['n_macro_prunes']}")
    return payload


if __name__ == "__main__":
    run_sweep(int(sys.argv[1]) if len(sys.argv) > 1 else 30,
              float(sys.argv[2]) if len(sys.argv) > 2 else 0.27)
