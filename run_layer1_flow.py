"""Run the layer-1 flow end to end: stage-one loop + net arena.

Wired up 2026-11-13 (Muse, Adrian's "can you wire it up").
New file, lives in the layer1-flow tree (a copy of Grok's cuatro tree +
the macro_leave unpacking fix). The signed-base tree (restart/) is untouched.

Stage one: loop_until_pass -- the live net picks moves, spawn point-edits
the parent, the inception sandbox scores, ties go to the widest color
spread, a field tie races checkpoint vs scorched earth.
Outer layer: stage_arena -- nudged copies of the live net run stage-one
tournaments; a copy is written back only when it is the unique winner,
above a random picker, above the live net's last score, AND its pick
passes the fit-back check (fitback_pick.py, fourth condition, wired
2026-11-13, Adrian's "build it"). A race winner is held to the same
fourth condition. stage_arena only NAMES the winner; it writes no
weights anywhere.
live_commit is a different outer design and is not used here.

Run: python3 run_layer1_flow.py
Writes: layer1_flow_results.json
"""
import json
import time

from layer1_repeat_round import loop_until_pass
from mutation import SEED_M0
from net_arena import load_live_net, stage_arena
from run_design_b import build_probes

OUT_PATH = "layer1_flow_results.json"


def run_flow(rounds=8, variants=16, trials=3, seed=11, scale=0.27,
             stop_column=False, stop_cap_scale=1.0):
    probes = build_probes()
    t0 = time.perf_counter()

    print(f"stage one: loop_until_pass from {list(SEED_M0)}, {rounds} rounds")
    log = loop_until_pass(tuple(SEED_M0), probes, rounds=rounds)
    champion = None
    for info in log:
        if info.get("champion"):
            champion = info["champion"]
    last = log[-1] if log else {}
    print(f"  rounds run: {len(log)}")
    print(f"  champion: {champion}")
    print(f"  stopped: passed={last.get('passed')}, via={last.get('via')}")

    print(f"outer layer: stage_arena, {variants} variants, {trials} trials")
    live_net = load_live_net()
    if live_net is not None:
        print("  live net loaded from a previous run")
    else:
        print("  live net fresh (no save yet)")
    arena = stage_arena(variants=variants, trials=trials, seed=seed, scale=scale,
                        live_net=live_net, stop_column=stop_column,
                        stop_cap_scale=stop_cap_scale)
    print(f"  live net last score: {arena['last']}")
    print(f"  random floor: {arena['floor']}")
    print(f"  written back: {arena['written']}")
    if arena.get("fitback") is not None:
        fb = arena["fitback"]
        print(f"  fit-back: {fb['verdict']}: {fb['reason']}")
        print(f"    pick checked: {fb['seq']}")
    if arena.get("live_updated"):
        print(f"  live net UPDATED and saved to {arena['live_net_path']}")
    else:
        print("  live net unchanged")
    if arena.get("macro_prune") is not None:
        mp = arena["macro_prune"]
        print(f"  macro prune: {mp['from']} -> {mp['to']} ({mp['path']})")
    if arena.get("tied_variants"):
        print(f"  tied variants: {arena['tied_variants']}")
    if arena.get("race"):
        race = arena["race"]
        print(f"  race: path={race.get('path')}, "
              f"checkpoint {race.get('checkpoint_s')}s in "
              f"{race.get('checkpoint_steps')} steps, "
              f"scorched {race.get('scorched_s')}s in "
              f"{race.get('scorched_rounds')} rounds")

    payload = {
        "champion": champion,
        "loop_rounds": len(log),
        "loop": log,
        "arena": arena,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {OUT_PATH}")
    return payload


if __name__ == "__main__":
    run_flow()
