#!/usr/bin/env python3
"""Restart demo pass: ONE complete micro -> macro pass ending in
1 champion, with the loop-back to a next round demonstrated.

Structure (per the sketch, simplified 2026-11-03):
  Round 1, single lineage: MICRO (sandbox) -> MACRO (real time) ->
    1 champion. Micro survivors (micro C) drop into macro B (key
    link, asserted). Macro champions are mutated and re-competed;
    the winner is the 1 champion.
  Loop-back (C -> A success loop): Round 2 micro starts from the
    champion as its base. The loop connection is proven by
    assertion (Round 2 base IS the Round 1 champion) and by Round 2
    micro actually running.
  Progress record (count only): bounty = count of complex
    transformations that move forward and don't kill, accumulated
    across stages and rounds. NO rivalry, NO got-beat, NO fines, NO
    verdict -- the record is a trajectory, not a judgment.

No exams, no training pool. The only probe is the disclosed
synthetic clone E0 (E1/E2 appear only in smoke tests). No jackpot
or snack-money declaration is made here; that judgment is Adrian's
after a few cycles.
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import test_variant
from ledger import ProgressRecord
from mutation import (
    DONOR_D0,
    SEED_M0,
    MutationFunction,
    seed_probe_clones,
)
from trials import macro_run, micro_run

RESULTS = os.path.join(HERE, "demo_results.json")
REPORT = os.path.join(HERE, "demo_report.md")


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def main():
    probes = seed_probe_clones()
    probe = probes["E0"]
    m0 = MutationFunction(seq=SEED_M0, label="M0")
    m0_test = test_variant(m0, probe, 4242)
    assert m0_test["pass"], f"seed M0 must pass on E0: {m0_test}"

    record = ProgressRecord()
    rng = random.Random(101)
    micro_rec, survivors = micro_run(
        m0, probe, rng, record, k=12, max_attempts=3,
        donor_seq=DONOR_D0, stage="micro")
    assert not micro_rec["stalled"], "demo requires micro survivors"
    macro_rec, champion = macro_run(
        survivors, m0, probe, rng, record, k=8, max_attempts=2,
        stage="macro")
    assert champion is not None, "demo requires a macro champion"

    # Loop-back: Round 2 micro starts from the champion (same
    # progress record continues across rounds).
    rng2 = random.Random(303)
    r2_rec, r2_surv = micro_run(
        champion, probe, rng2, record, k=12, max_attempts=3,
        donor_seq=DONOR_D0, stage="round2_micro")
    assert r2_rec["base_seq"] == list(champion.seq), \
        "Round 2 base must BE the Round 1 champion"
    loop_proven = {
        "round2_base_label": champion.label,
        "round2_base_seq": list(champion.seq),
        "round2_micro_stalled": r2_rec["stalled"],
        "round2_micro_survivors": r2_rec["survivors"],
        "round2_micro_bounty_count": r2_rec["bounty_count"],
        "assertion": "Round 2 base == Round 1 champion (asserted in code)",
    }

    doc = {
        "seed_M0": list(SEED_M0),
        "seed_M0_test": m0_test,
        "probe": probe.label,
        "probe_rendered": probe.rendered(),
        "micro": micro_rec,
        "macro": macro_rec,
        "champion": champion.label,
        "champion_seq": list(champion.seq),
        "progress_record": record.to_json(),
        "total_bounty_count": record.total_bounty(),
        "loop_back": loop_proven,
        "round2_micro": r2_rec,
    }
    atomic_json(RESULTS, doc)

    lines = []
    lines.append("# Restart demo pass (micro -> macro -> 1 champion)")
    lines.append("")
    lines.append(f"Seed mutation function M0: {list(SEED_M0)}")
    lines.append(f"Probe clone E0: {probe.rendered()}")
    lines.append(f"M0 on E0: forward={m0_test['forward']}, "
                 f"kill={m0_test['kill']}, complex={m0_test['complex']}, "
                 f"bounty_count={m0_test['bounty']}")
    lines.append(f"M0 trace: {' -> '.join(m0_test['trace'])}")
    lines.append("")
    lines.append(f"Micro: {len(micro_rec['attempts'])} attempt(s), "
                 f"survivors={micro_rec['survivors']}, "
                 f"bounty_count={micro_rec['bounty_count']}, "
                 f"stalled={micro_rec['stalled']}")
    lines.append(f"Macro: winner={macro_rec['winner']} "
                 f"seq={macro_rec['winner_seq']}, "
                 f"bounty_count={macro_rec['bounty_count']}, "
                 f"stalled={macro_rec['stalled']}")
    lines.append(f"Champion (loop-back base): {champion.label} "
                 f"seq={list(champion.seq)}")
    lines.append(f"Round 2 micro from champion: stalled={r2_rec['stalled']}, "
                 f"survivors={r2_rec['survivors']}, "
                 f"bounty_count={r2_rec['bounty_count']}")
    lines.append(f"Progress record totals: {record.to_json()['counts']} "
                 f"(bounty count total: {record.total_bounty()})")
    lines.append("")
    lines.append("No rivalry, no verdict, no jackpot or snack-money "
                 "declaration is made here; bounty is a count only and "
                 "the record is a trajectory, not a judgment.")
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"DEMO micro survivors={len(micro_rec['survivors'])} "
          f"macro winner={macro_rec['winner']} "
          f"champion={champion.label} "
          f"round2 stalled={r2_rec['stalled']} "
          f"round2 survivors={len(r2_rec['survivors'])} "
          f"total bounty count={record.total_bounty()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
