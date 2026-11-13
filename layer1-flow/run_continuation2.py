#!/usr/bin/env python3
"""Mutagen continuation 2: 3 more full micro -> macro rounds (C4, C5,
C6), continuing the lineage from the C3 champion.

Authorized 2026-11-03 ("keep him going / let's continue") after the
C1-C3 continuation completed with no stalls, no kills, no dead end.
Each round = full micro sandbox (A-Doctor parallel variants, B-Doctor
survival by forward+alive) -> macro real time (survivors drop in as
macro B, champions mutated and re-competed, 1 winner) -> loop-back
(winner becomes the next round's base).

C4's base is the C3 champion M0~v7~m1~v11~m1~v5~m1~v9~m1; each
round's winner becomes the next round's base. Fresh rng seeds per
round (4001, 5001, 6001) -- fresh randomness, never a replay of the
demo (101, 303) or C1-C3 (1001, 2001, 3001).

Rules (unchanged from the build): NO exams, NO training pool, NO
separate rivalry, no fines, no got-beat, no interest. Bounty = count
only (1 per complex transformation that moves forward and doesn't
kill); the ledger is a progress record, not a verdict. Yardstick =
forward + alive, using the build's stated operational definitions;
they are NOT redefined here. No jackpot or snack-money declaration is
made here; that judgment is Adrian's.

Stop conditions: a round stalls at cap in micro (no survivors) or
macro (no winner) -> stop the run and report. A kill pattern that
stops the lineage is covered by the same stall logic; kill counts are
reported per round as data.

Outputs (NEW files only -- the demo's and C1-C3's verified outputs
are never touched): continuation2_results.json,
continuation2_report.md, continuation2_viz.json,
CONTINUATION2_DONE marker. Log goes to continuation2.log via the
launcher's redirect. Always writes results, even on failure, so a
waiter never hangs.

The viz file exists so a later step can build an animated
step-through from this run's REAL traces: per round it carries the
macro winner's name and full move sequence, the winner's complete
trace states on probe E0 in order (initial state first, then one
state per changing step), the move applied at each step, and the
round's totals. Trace states are exact strings from the run -- no
paraphrasing, no re-rendering into other notation.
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

PRIOR_RESULTS = os.path.join(HERE, "continuation_results.json")
RESULTS = os.path.join(HERE, "continuation2_results.json")
REPORT = os.path.join(HERE, "continuation2_report.md")
VIZ = os.path.join(HERE, "continuation2_viz.json")
DONE = os.path.join(HERE, "CONTINUATION2_DONE")

EXPECTED_BASE = "M0~v7~m1~v11~m1~v5~m1~v9~m1"

MICRO_K = 12
MICRO_MAX_ATTEMPTS = 3
MACRO_K = 8
MACRO_MAX_ATTEMPTS = 2
ROUND_SEEDS = [(4, 4001), (5, 5001), (6, 6001)]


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


def _winner_test(macro_rec, winner_label):
    """The macro test record for the winner (last match wins, so a
    loop-back second attempt's test is the one used)."""
    found = None
    for att in macro_rec["attempts"]:
        for t in att.get("tests", []):
            if t.get("variant") == winner_label:
                found = t
    return found


def _build_viz(doc):
    rounds = []
    for r in doc["rounds"]:
        entry = {
            "round": r["round"],
            "seed": r["seed"],
            "base": r["base"],
            "micro_survivors": r["micro"]["survivor_count"],
            "micro_bounty": r["micro"]["bounty_count"],
            "micro_kills": r["micro"]["kills"],
            "micro_stalled": r["micro"]["stalled"],
            "stalled": r["micro"]["stalled"],
            "winner": None,
            "winner_seq": None,
            "winner_trace_states": None,
            "winner_trace_moves": None,
            "winner_distinct_states": None,
            "winner_changing_steps": None,
            "trace_alignment_ok": None,
            "macro_bounty": None,
            "macro_kills": None,
            "macro_stalled": None,
            "round_bounty": None,
        }
        if "macro" in r:
            mc = r["macro"]
            entry["macro_bounty"] = mc["bounty_count"]
            entry["macro_kills"] = mc["kills"]
            entry["macro_stalled"] = mc["stalled"]
            entry["stalled"] = r["micro"]["stalled"] or mc["stalled"]
            entry["round_bounty"] = (r["micro"]["bounty_count"]
                                     + mc["bounty_count"])
            if "winner" in r:
                entry["winner"] = r["winner"]
                entry["winner_seq"] = r["winner_seq"]
                t = _winner_test(mc["record"], r["winner"])
                if t is not None:
                    trace = t.get("trace")
                    moves = [s.get("move") for s in t.get("steps", [])]
                    entry["winner_trace_states"] = trace
                    entry["winner_trace_moves"] = moves
                    entry["winner_distinct_states"] = t.get("distinct")
                    entry["winner_changing_steps"] = t.get(
                        "changing_steps")
                    entry["trace_alignment_ok"] = (
                        trace is not None and len(trace) == len(moves) + 1)
        rounds.append(entry)
    return {
        "starting_base": doc["starting_base"],
        "prior_combined_bounty_total": doc["prior_combined_bounty_total"],
        "continuation2_bounty_total": doc["continuation2_bounty_total"],
        "combined_bounty_total": doc["combined_bounty_total"],
        "probe": "E0",
        "note": ("Winner trace states are exact strings from the run, "
                 "initial state first, then one state per changing "
                 "step; winner_trace_moves[i] is the move that produced "
                 "winner_trace_states[i+1]."),
        "rounds": rounds,
        "status": doc["status"],
        "stop_reason": doc["stop_reason"],
    }


def main():
    with open(PRIOR_RESULTS) as f:
        prior = json.load(f)
    last = prior["rounds"][-1]
    assert last["macro"]["winner"] == EXPECTED_BASE, \
        f"unexpected C3 champion: {last['macro']['winner']!r}"
    prior_total = prior["combined_bounty_total"]
    assert prior_total == 79, f"unexpected prior total: {prior_total!r}"
    base = MutationFunction(seq=tuple(last["macro"]["winner_seq"]),
                            label=EXPECTED_BASE)
    probe = seed_probe_clones()["E0"]
    print(f"Continuation 2 base: {base.label} seq={list(base.seq)}",
          flush=True)
    print(f"Prior combined bounty carried: {prior_total} "
          f"(demo 24 + C1-C3 55)", flush=True)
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
        _write_doc(rounds, record, prior_total, "running", None)
    else:
        status = "completed"
        stop_reason = None

    cont_total = record.total_bounty()
    doc = _build_doc(rounds, record, prior_total, status, stop_reason)
    atomic_json(RESULTS, doc)
    atomic_json(VIZ, _build_viz(doc))
    _write_report(doc)
    with open(DONE, "w") as f:
        f.write(status + "\n")
    print(f"CONTINUATION2 done status={status} "
          f"continuation2 bounty={cont_total} "
          f"combined bounty={prior_total + cont_total}", flush=True)
    return 0


def _build_doc(rounds, record, prior_total, status, stop_reason):
    cont_total = record.total_bounty()
    return {
        "starting_base": EXPECTED_BASE,
        "starting_base_seq": rounds[0]["base_seq"] if rounds else None,
        "prior_combined_bounty_total": prior_total,
        "rounds": rounds,
        "rounds_completed": sum(1 for r in rounds if "winner" in r),
        "continuation2_bounty_total": cont_total,
        "combined_bounty_total": prior_total + cont_total,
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


def _write_doc(rounds, record, prior_total, status, stop_reason):
    doc = _build_doc(rounds, record, prior_total, status, stop_reason)
    atomic_json(RESULTS, doc)
    atomic_json(VIZ, _build_viz(doc))


def _write_report(doc):
    lines = []
    lines.append("# Mutagen continuation 2: 3 rounds from the C3 champion")
    lines.append("")
    lines.append(f"Starting base: {doc['starting_base']} "
                 f"seq={doc['starting_base_seq']}")
    lines.append(f"Prior combined bounty carried: "
                 f"{doc['prior_combined_bounty_total']} "
                 f"(demo 24 + C1-C3 55)")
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
    lines.append(f"Continuation 2 bounty total: "
                 f"{doc['continuation2_bounty_total']}")
    lines.append(f"Combined bounty total (prior 79 + continuation 2): "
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
