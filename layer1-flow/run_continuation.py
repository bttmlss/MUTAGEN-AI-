#!/usr/bin/env python3
"""Mutagen continuation: 3 more full micro -> macro rounds, continuing
the lineage from the demo champion.

Authorized 2026-11-03 ("if there's nothing wrong, keep 'er goin").
Each round = full micro sandbox (A-Doctor parallel variants, B-Doctor
survival by forward+alive) -> macro real time (survivors drop in as
macro B, champions mutated and re-competed, 1 winner) -> loop-back
(winner becomes the next round's base).

Numbering: the demo's "Round 2 micro" was a loop-back demonstration
only (micro, no macro), so these are fresh full rounds C1, C2, C3.
C1's base is the demo champion M0~v7~m1; each round's winner becomes
the next round's base. Fresh rng seeds per round (1001, 2001, 3001) --
fresh randomness, never a replay of the demo (demo used 101, 303).

Rules (unchanged from the build): NO exams, NO training pool, NO
separate rivalry, no fines, no got-beat, no interest. Bounty = count
only (1 per complex transformation that moves forward and doesn't
kill); the ledger is a progress record, not a verdict. Yardstick =
forward + alive, using the build's stated operational definitions;
they are NOT redefined here. No jackpot or snack-money declaration is
made here; that judgment is Adrian's, after a few cycles.

Stop conditions: a round stalls at cap in micro (no survivors) or
macro (no winner) -> stop the run and report. A kill pattern that
stops the lineage is covered by the same stall logic (no survivors
means no continuation); kill counts are reported per round as data.

Outputs (NEW files only -- the demo's verified outputs are never
touched): continuation_results.json, continuation_report.md,
CONTINUATION_DONE marker. Log goes to continuation.log via the
launcher's redirect. Always writes results, even on failure, so a
waiter never hangs.
"""

import json
import os
import random
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ledger import ProgressRecord
from mutation import DONOR_D0, MutationFunction, seed_probe_clones
from trials import macro_run, micro_run

DEMO_RESULTS = os.path.join(HERE, "demo_results.json")
RESULTS = os.path.join(HERE, "continuation_results.json")
REPORT = os.path.join(HERE, "continuation_report.md")
DONE = os.path.join(HERE, "CONTINUATION_DONE")

MICRO_K = 12
MICRO_MAX_ATTEMPTS = 3
MACRO_K = 8
MACRO_MAX_ATTEMPTS = 2
ROUND_SEEDS = [(1, 1001), (2, 2001), (3, 3001)]


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _kill_count(attempts):
    """Kills visible in exposed attempt tests. Macro loop-back batches
    expose survivors only (no test lists); a loop-back survivor passed,
    hence was not killed, so exposed counts are a floor, not a total."""
    n = 0
    for att in attempts:
        for t in att.get("tests", []):
            if t.get("kill"):
                n += 1
    return n


def main():
    with open(DEMO_RESULTS) as f:
        demo = json.load(f)
    assert demo["champion"] == "M0~v7~m1", \
        f"unexpected demo champion: {demo['champion']!r}"
    demo_total = demo["total_bounty_count"]
    base = MutationFunction(seq=tuple(demo["champion_seq"]),
                            label=demo["champion"])
    probe = seed_probe_clones()["E0"]
    print(f"Continuation base: {base.label} seq={list(base.seq)}", flush=True)
    print(f"Demo total bounty (carried): {demo_total}", flush=True)
    print(f"Probe: E0 (fixed detector input, same as demo; not a pool)",
          flush=True)

    record = ProgressRecord()
    rounds = []
    status = "running"
    stop_reason = None
    for round_no, seed in ROUND_SEEDS:
        rng = random.Random(seed)
        rbase_label = base.label
        rbase_seq = list(base.seq)
        print(f"=== Continuation round C{round_no}: base={rbase_label} "
              f"seed={seed} ===", flush=True)
        micro_rec, survivors = micro_run(
            base, probe, rng, record, k=MICRO_K,
            max_attempts=MICRO_MAX_ATTEMPTS, donor_seq=DONOR_D0,
            stage=f"c{round_no}_micro")
        micro_kills = _kill_count(micro_rec["attempts"])
        print(f"  micro: attempts={len(micro_rec['attempts'])} "
              f"survivors={len(micro_rec['survivors'])} "
              f"bounty={micro_rec['bounty_count']} "
              f"kills={micro_kills} stalled={micro_rec['stalled']}",
              flush=True)
        round_doc = {
            "round": f"C{round_no}",
            "seed": seed,
            "base": rbase_label,
            "base_seq": rbase_seq,
            "micro": {
                "attempts": len(micro_rec["attempts"]),
                "survivors": micro_rec["survivors"],
                "survivor_count": len(micro_rec["survivors"]),
                "bounty_count": micro_rec["bounty_count"],
                "kills": micro_kills,
                "stalled": micro_rec["stalled"],
                "fails": micro_rec["fails"],
                "record": micro_rec,
            },
        }
        if micro_rec["stalled"]:
            status = "stopped_stall"
            stop_reason = (f"Round C{round_no} micro stalled at cap "
                           f"(no survivors after {MICRO_MAX_ATTEMPTS} "
                           f"attempts)")
            rounds.append(round_doc)
            break
        macro_rec, winner = macro_run(
            survivors, base, probe, rng, record, k=MACRO_K,
            max_attempts=MACRO_MAX_ATTEMPTS, stage=f"c{round_no}_macro")
        macro_kills = _kill_count(macro_rec["attempts"])
        print(f"  macro: attempts={len(macro_rec['attempts'])} "
              f"winner={macro_rec['winner']} "
              f"bounty={macro_rec['bounty_count']} "
              f"kills={macro_kills} stalled={macro_rec['stalled']}",
              flush=True)
        round_doc["macro"] = {
            "attempts": len(macro_rec["attempts"]),
            "winner": macro_rec["winner"],
            "winner_seq": macro_rec["winner_seq"],
            "bounty_count": macro_rec["bounty_count"],
            "kills": macro_kills,
            "stalled": macro_rec["stalled"],
            "fails": macro_rec["fails"],
            "key_link_equal": macro_rec["key_link"]["equal"],
            "record": macro_rec,
        }
        if winner is None:
            status = "stopped_stall"
            stop_reason = (f"Round C{round_no} macro stalled at cap "
                           f"(no winner after {MACRO_MAX_ATTEMPTS} "
                           f"attempts)")
            rounds.append(round_doc)
            break
        round_doc["winner"] = winner.label
        round_doc["winner_seq"] = list(winner.seq)
        round_doc["next_base"] = winner.label
        rounds.append(round_doc)
        # Loop-back: winner becomes the next round's base.
        base = winner
        print(f"  loop-back: next base={base.label}", flush=True)
        _write_doc(rounds, record, demo_total, "running", None)
    else:
        status = "completed"
        stop_reason = None

    cont_total = record.total_bounty()
    doc = _build_doc(rounds, record, demo_total, status, stop_reason)
    atomic_json(RESULTS, doc)
    _write_report(doc)
    with open(DONE, "w") as f:
        f.write(status + "\n")
    print(f"CONTINUATION done status={status} "
          f"continuation bounty={cont_total} "
          f"combined bounty={demo_total + cont_total}", flush=True)
    return 0


def _build_doc(rounds, record, demo_total, status, stop_reason):
    cont_total = record.total_bounty()
    return {
        "starting_base": "M0~v7~m1",
        "starting_base_seq": ["EXPAND_POW", "DISTRIBUTE", "FACTOR",
                              "COLLECT", "DISTRIBUTE", "DISTRIBUTE",
                              "COLLECT", "COMBINE_POW"],
        "demo_total_bounty": demo_total,
        "rounds": rounds,
        "rounds_completed": sum(1 for r in rounds if "winner" in r),
        "continuation_bounty_total": cont_total,
        "combined_bounty_total": demo_total + cont_total,
        "parameters": {
            "micro_k": MICRO_K,
            "micro_max_attempts": MICRO_MAX_ATTEMPTS,
            "macro_k": MACRO_K,
            "macro_max_attempts": MACRO_MAX_ATTEMPTS,
            "donor": list(DONOR_D0),
            "probe": "E0",
            "seeds": {f"C{n}": s for n, s in ROUND_SEEDS},
        },
        "progress_record": record.to_json(),
        "status": status,
        "stop_reason": stop_reason,
    }


def _write_doc(rounds, record, demo_total, status, stop_reason):
    atomic_json(RESULTS, _build_doc(rounds, record, demo_total, status,
                                    stop_reason))


def _write_report(doc):
    lines = []
    lines.append("# Mutagen continuation: 3 rounds from the demo champion")
    lines.append("")
    lines.append(f"Starting base: {doc['starting_base']} "
                 f"seq={doc['starting_base_seq']}")
    lines.append(f"Demo total bounty carried: {doc['demo_total_bounty']}")
    lines.append(f"Parameters: micro k={doc['parameters']['micro_k']} "
                 f"max_attempts={doc['parameters']['micro_max_attempts']}, "
                 f"macro k={doc['parameters']['macro_k']} "
                 f"max_attempts={doc['parameters']['macro_max_attempts']}, "
                 f"donor={doc['parameters']['donor']}, probe=E0, "
                 f"seeds={doc['parameters']['seeds']}")
    lines.append("")
    for r in doc["rounds"]:
        lines.append(f"## Round {r['round']} (seed {r['seed']}, "
                     f"base {r['base']})")
        m = r["micro"]
        lines.append(f"Micro: {m['attempts']} attempt(s), "
                     f"survivors={m['survivor_count']} {m['survivors']}, "
                     f"bounty={m['bounty_count']}, kills={m['kills']}, "
                     f"stalled={m['stalled']}")
        if "macro" in r:
            mc = r["macro"]
            lines.append(f"Macro: {mc['attempts']} attempt(s), "
                         f"winner={mc['winner']} seq={mc['winner_seq']}, "
                         f"bounty={mc['bounty_count']}, "
                         f"kills={mc['kills']}, stalled={mc['stalled']}, "
                         f"key_link_equal={mc['key_link_equal']}")
        if "winner" in r:
            lines.append(f"Loop-back: next base={r['next_base']}")
        lines.append("")
    lines.append(f"Rounds completed: {doc['rounds_completed']} of 3")
    lines.append(f"Continuation bounty total: "
                 f"{doc['continuation_bounty_total']}")
    lines.append(f"Combined bounty total (demo + continuation): "
                 f"{doc['combined_bounty_total']}")
    lines.append(f"Status: {doc['status']}")
    if doc["stop_reason"]:
        lines.append(f"Stop reason: {doc['stop_reason']}")
    lines.append("")
    lines.append("No rivalry, no verdict, no jackpot or snack-money "
                 "declaration is made here; bounty is a count only and "
                 "the record is a trajectory, not a judgment.")
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        try:
            with open(DONE, "w") as f:
                f.write("failed\n")
        except Exception:
            pass
        sys.exit(1)
