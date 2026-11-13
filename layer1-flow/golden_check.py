#!/usr/bin/env python3
"""golden_check.py <code_dir> <out.json>  -- fingerprint of behaviour:
 600 random traces (seeded) on E0/E1/E2/SYNTH via evaluate()-style path, assess values,
 verify_combo outputs, held_out outputs, and macro-phase evaluate dicts."""
import sys, os, json, random
d = os.path.abspath(sys.argv[1]); sys.path.insert(0, d); os.chdir(d)
from moves import VOCAB, apply_sequence
from fastmoves import apply_sequence_fast
from mutation import seed_probe_clones, Clone, SEED_M0
from detectors import assess_trace
from test_lexicon import synthetic_probe
import run_macro_bank as R
from macro_bank import verify_combo
probes = seed_probe_clones(); probes["SYNTH"] = Clone(synthetic_probe(), "SYNTH")
rng = random.Random(777); out = {"traces": [], "eval": [], "verify": []}
names = list(probes)
for i in range(600):
    pn = names[i % 4]; seq = [rng.choice(VOCAB) for _ in range(rng.randint(1, 8))]; sd = rng.randrange(10**6)
    tr = apply_sequence_fast(probes[pn].equation, seq, random.Random(sd), track_idx=True, hard_stop=True, render_states=False)
    a = assess_trace(tr, seq)
    out["traces"].append([pn, seq, sd, a["pass"], a["bounty"], a["kill"], a["kill_reason"], a["distinct"], a["changing_steps"], len(tr["states"])])
bp = R.build_probes()
for i in range(400):   # evaluate() on random seqs, each repeated 2x to exercise any cache
    seq = tuple(rng.choice(VOCAB) for _ in range(rng.randint(1, 6)))
    for _ in range(2):
        v = R.evaluate(seq, bp)
        out["eval"].append(json.dumps(v, sort_keys=True, default=str))
for i in range(60):
    combo = tuple(rng.choice([m for m in VOCAB if m not in __import__("moves").MACROS]) for _ in range(rng.randint(3, 8)))
    for _ in range(2):
        out["verify"].append(json.dumps(verify_combo(combo, bp), sort_keys=True))
json.dump(out, open(sys.argv[2], "w"))
print("traces", len(out["traces"]), "eval", len(out["eval"]), "verify", len(out["verify"]))
