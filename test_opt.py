#!/usr/bin/env python3
"""test_opt: proves the speed-ups change NO behavior.

golden_new.json was generated from the UNTOUCHED 2026-11-05 upload
(slow path, no new caches): 600 traces over the 16-item VOCAB on E0/E1/E2/SYNTH,
plus two end-to-end micro->macro loops (full records, serialized).
Checks: slow path, fast path and MutationFunction.apply all reproduce the golden
traces exactly (including the trace dict's key set); both loops reproduce
byte-for-byte; the original unit tests still pass.
"""
import json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from moves import apply_sequence
from fastmoves import apply_sequence_fast
from mutation import seed_probe_clones, MutationFunction, SEED_M0, Clone
from detectors import assess_trace
from ledger import ProgressRecord
from trials import micro_run, macro_run
from test_lexicon import synthetic_probe

gold = json.load(open(os.path.join(HERE, "golden_new.json")))
probes = seed_probe_clones(); probes["SYNTH"] = Clone(synthetic_probe(), "SYNTH")
res = []
def check(n, ok, d=""):
    res.append(ok); print(("PASS " if ok else "FAIL ") + n + (": " + d if d else ""), flush=True)

def same(tr, g):
    sa = list(tr["stopped_at"]) if tr["stopped_at"] else None
    return tr["rendered"] == g["rendered"] and tr["steps"] == g["steps"] and tr["stopped"] == g["stopped"] and sa == g["stopped_at"]

bad = {"slow": 0, "fast": 0, "apply": 0, "keys": 0}
for g in gold["traces"]:
    eq = probes[g["probe"]].equation
    r = lambda: random.Random(g["seed"])
    for name, tr in (("slow", apply_sequence(eq, g["seq"], r())),
                     ("fast", apply_sequence_fast(eq, g["seq"], r())),
                     ("apply", MutationFunction(seq=tuple(g["seq"]), label="x").apply(probes[g["probe"]], r()))):
        a = assess_trace(tr, g["seq"])
        ok = same(tr, g) and all(a[k] == v for k, v in g["assess"].items())
        bad[name] += 0 if ok else 1
        if set(tr) != {"states", "rendered", "steps", "stopped", "stopped_at"}:
            bad["keys"] += 1
n = len(gold["traces"])
check("golden_slow_path", bad["slow"] == 0, f"{n} traces, {bad['slow']} mismatches")
check("golden_fast_path", bad["fast"] == 0, f"{n} traces, {bad['fast']} mismatches")
check("golden_MutationFunction_apply", bad["apply"] == 0, f"{n} traces, {bad['apply']} mismatches")
check("trace_dict_keys_unchanged", bad["keys"] == 0)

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
    check(f"loop_{pn}_identical_to_golden", rounds == gold["loops"][pn])

for t in ("smoke.py", "test_lexicon.py"):
    out = subprocess.run([sys.executable, t], cwd=HERE, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    a, b = out.split()[1].split("/")[0], out.split()[1].split("/")[1]
    check(f"{t}", a == b, out)
fails = res.count(False); print(f"TEST_OPT {len(res)-fails}/{len(res)} passed"); sys.exit(1 if fails else 0)
