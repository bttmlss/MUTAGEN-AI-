"""Verify the halfway-bar enforcement in _score_picker (net_arena.py).

For each of several nudged copies of the live net, compute the RAW repeat
count directly (sandbox_rate on the copy's greedy pick) and compare it to
what _score_picker returns. The rule (same as score_one in
layer1_repeat_round.py): out if the pick never ran or its repeat slope is
under BAR 0.50 -- a below-bar pick scores 0, an above-bar pick scores its
raw repeat count.
"""
import random
import sys

from inception_rate import N_SEQUENCES, sandbox_rate
from net_arena import _nudge, _score_picker, load_live_net
from net_picks_move import MovePickerPolicy, base_stats_of, build_sequence
from inception_rate import YARDSTICK
from net_arena import _AlgebraOnly
from mutation import SEED_M0
from run_design_b import build_probes

BAR = 0.50
probes = build_probes()
parent = tuple(SEED_M0)
live = load_live_net() or MovePickerPolicy(seed=11)

def raw_repeats(policy):
    stats = base_stats_of(parent, probes)
    seq, _ = build_sequence(_AlgebraOnly(policy), stats, YARDSTICK,
                            rng=random.Random(7), greedy=True)
    _distinct, detail = sandbox_rate(seq, probes)
    ran = sum(1 for x in detail if x["gate_pass"])
    repeats = sum(1 for x in detail if x["status"] == "copy")
    return seq, ran, repeats

fails = []
# The live net itself: 99, above the bar, must be unchanged.
s, seq = _score_picker(live, parent, probes, random.Random(11))
print(f"live net: _score_picker={s} (expect 99)")
if s != 99:
    fails.append("live net should score 99")

# Nudged copies at scale 2.0 (the scale that produced 37s and 3s): find
# below-bar and above-bar cases and check each against the raw count.
checked_below = checked_above = 0
for i in range(16):
    v, _d = _nudge(live, 11 + 1000 + i, scale=2.0)
    seq, ran, raw = raw_repeats(v)
    got, _ = _score_picker(v, parent, probes, random.Random(11 + 200 + i * 10))
    slope = raw / float(N_SEQUENCES)
    if ran == 0 or slope < BAR:
        checked_below += 1
        expect = 0
    else:
        checked_above += 1
        expect = raw
    status = "OK" if got == expect else "FAIL"
    print(f"variant {i + 1:2d}: raw={raw:3d} ran={ran:3d} slope={slope:.2f} "
          f"_score_picker={got:3d} expect={expect:3d} {status}")
    if got != expect:
        fails.append(f"variant {i + 1}: raw {raw}, got {got}, expect {expect}")

print(f"\nchecked below-bar: {checked_below}, above-bar: {checked_above}")
if fails:
    print("VERIFICATION FAILED:", fails)
    sys.exit(1)
if checked_below == 0:
    print("WARNING: no below-bar case was exercised")
    sys.exit(2)
print("BAR ENFORCEMENT VERIFIED")
