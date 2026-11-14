#!/usr/bin/env python3
"""Regenerate golden_new.json loops for the exp batch (2026-11-09).

VOCAB grew 37 -> 40 (EXP_MERGE, EXP_SPLIT, EXP_POW), so the RNG draws
in micro_run/macro_run changed and the two end-to-end loop records no
longer match the golden file. The 600 fixed-sequence traces are
unaffected (each trace's actions are chosen within one move's own
legal actions, which the new moves do not change) — this script
asserts they still reproduce exactly on all three paths and refuses
to write if any trace differs. Only the loops are rewritten.

Usage: python3 regen_golden_exp.py
Writes golden_new.json (backs the old one up to .before-exp).
"""
import json, os, random, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from moves import apply_sequence
from fastmoves import apply_sequence_fast
from mutation import seed_probe_clones, MutationFunction, SEED_M0, Clone
from detectors import assess_trace
from ledger import ProgressRecord
from trials import micro_run, macro_run
from test_lexicon import synthetic_probe

GOLD = os.path.join(HERE, "golden_new.json")
gold = json.load(open(GOLD))
probes = seed_probe_clones(); probes["SYNTH"] = Clone(synthetic_probe(), "SYNTH")

def same(tr, g):
    sa = list(tr["stopped_at"]) if tr["stopped_at"] else None
    return tr["rendered"] == g["rendered"] and tr["steps"] == g["steps"] and tr["stopped"] == g["stopped"] and sa == g["stopped_at"]

# 1. Traces: assert they reproduce EXACTLY on all three paths; refuse
#    to write if anything differs.
for g in gold["traces"]:
    eq = probes[g["probe"]].equation
    r = lambda: random.Random(g["seed"])
    for name, tr in (("slow", apply_sequence(eq, g["seq"], r())),
                     ("fast", apply_sequence_fast(eq, g["seq"], r())),
                     ("apply", MutationFunction(seq=tuple(g["seq"]), label="x").apply(probes[g["probe"]], r()))):
        a = assess_trace(tr, g["seq"])
        assert same(tr, g), f"trace {g['probe']} {g['seq']} ({name}): rendered/steps/stop changed"
        assert all(a[k] == v for k, v in g["assess"].items()), \
            f"trace {g['probe']} {g['seq']} ({name}): assess changed"
print(f"traces: all {len(gold['traces'])} reproduce exactly on slow/fast/apply")

# 2. Loops: re-run with test_opt.py's exact procedure and rewrite.
new_loops = {}
for pn in ("E0", "SYNTH"):
    rng = random.Random(4242); rec = ProgressRecord()
    base = MutationFunction(seq=SEED_M0, label="M0"); rounds = []
    for rr in range(1, 3):
        mr, surv = micro_run(base, probes[pn], rng, rec, k=12, max_attempts=3, stage=f"m{rr}")
        mac, champ = macro_run(surv, base, probes[pn], rng, rec, k=8, max_attempts=2, stage=f"M{rr}")
        rounds.append(dict(micro=json.dumps(mr, sort_keys=True, default=str), macro=json.dumps(mac, sort_keys=True, default=str),
                           champ=list(champ.seq) if champ else None))
        if champ is None: break
        base = champ
    new_loops[pn] = rounds
    changed = rounds != gold["loops"][pn]
    print(f"loop {pn}: {'CHANGED (rewriting)' if changed else 'unchanged'}; "
          f"champions: {[r['champ'] for r in rounds]}")

shutil.copy(GOLD, GOLD + ".before-exp")
gold["loops"] = new_loops
with open(GOLD, "w") as f:
    json.dump(gold, f, indent=1, sort_keys=True)
print("wrote golden_new.json (backup at golden_new.json.before-exp)")
