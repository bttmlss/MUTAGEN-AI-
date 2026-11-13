#!/usr/bin/env python3
"""Regenerate golden_new.json for the halved bounty prices (2026-11-09).

The bounty prices were halved by Adrian's call (complex 1 -> 0.5, simple
0.5 -> 0.25). The golden file encodes the OLD prices, so test_opt fails
on bounty only. This script updates ONLY bounty values and asserts that
nothing else differs; it refuses to write if any non-bounty field changed.

Usage: python3 regen_golden_bounty.py
Writes golden_new.json (backs the old one up to .before-bounty-halving).
"""
import json, os, random, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from moves import apply_sequence
from mutation import seed_probe_clones, Clone, MutationFunction, SEED_M0
from detectors import assess_trace
from ledger import ProgressRecord
from trials import micro_run, macro_run
from test_lexicon import synthetic_probe

GOLD = os.path.join(HERE, "golden_new.json")
gold = json.load(open(GOLD))
probes = seed_probe_clones(); probes["SYNTH"] = Clone(synthetic_probe(), "SYNTH")

# 1. Traces: update ONLY the bounty in each assess dict; assert the rest
#    is identical to the golden.
changed = 0
for g in gold["traces"]:
    eq = probes[g["probe"]].equation
    tr = apply_sequence(eq, g["seq"], random.Random(g["seed"]))
    a = assess_trace(tr, g["seq"])
    for k, v in g["assess"].items():
        if k == "bounty":
            if a[k] != v:
                g["assess"][k] = a[k]
                changed += 1
        else:
            assert a[k] == v, f"trace {g['probe']} {g['seq']}: non-bounty field {k} changed ({v} -> {a[k]})"
print(f"traces: updated bounty on {changed}/600")

# 2. Loops: recompute exactly as test_opt.py does, then diff against the
#    old loops and assert only bounty-valued leaves differ.
def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + str(k), a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                out.extend(diff(a[k], b[k], path + "/" + str(k)))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path + "/len", len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out.extend(diff(x, y, path + f"[{i}]"))
    else:
        if a != b:
            out.append((path, a, b))
    return out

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

all_diffs = []
for pn in ("E0", "SYNTH"):
    old = [{"micro": json.loads(r["micro"]), "macro": json.loads(r["macro"]), "champ": r["champ"]}
           for r in gold["loops"][pn]]
    new = [{"micro": json.loads(r["micro"]), "macro": json.loads(r["macro"]), "champ": r["champ"]}
           for r in new_loops[pn]]
    d = diff(old, new, pn)
    all_diffs.extend(d)
print(f"loops: {len(all_diffs)} differing leaves")
for path, old_v, new_v in all_diffs:
    print(f"  {path}: {old_v} -> {new_v}")
    # Every differing leaf must be a bounty value, halved.
    assert "bounty" in path.lower(), f"non-bounty loop field changed: {path}"
    assert isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)), f"non-numeric bounty change: {path}"
    assert new_v == old_v / 2, f"bounty not exactly halved at {path}: {old_v} -> {new_v}"
gold["loops"] = new_loops

shutil.copy(GOLD, GOLD + ".before-bounty-halving")
json.dump(gold, open(GOLD, "w"))
print("wrote", GOLD, "(backup:", GOLD + ".before-bounty-halving)")
