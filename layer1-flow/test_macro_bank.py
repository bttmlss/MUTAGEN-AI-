#!/usr/bin/env python3
"""test_macro_bank: unit tests + negative controls for the macro-bank build."""
import hashlib, json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fastmoves import apply_sequence_fast
from macro_bank import MacroBank, combo_ok_shape, mint, verify_combo
from moves import MACROS, expand_sequence
from mutation import Clone, seed_probe_clones
from expr import Add, Const, Mul, Var, normalize
import run_macro_bank as R

res = []
def check(n, ok, d=""):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + n + (": " + d if d else ""), flush=True)

probes = R.build_probes()
E = seed_probe_clones()

# 1. macro_fires: real firing vs not
tr = apply_sequence_fast(E["E0"].equation, ["MACRO2"], random.Random(1), track_idx=True)
check("macro_fires_true_when_all_singles_change", R.macro_fires(tr, ["MACRO2"]) == 1)
noPow = Clone(normalize(Add((Var("a"), Var("b")))), "NP")
tr = apply_sequence_fast(noPow.equation, ["MACRO2"], random.Random(1), track_idx=True)
check("macro_fires_false_when_it_cannot_fire", R.macro_fires(tr, ["MACRO2"]) == 0)

# 2. macro gate: a sequence with NO macro can never satisfy it (negative control)
v = R.evaluate(("EXPAND_POW", "DISTRIBUTE", "COLLECT"), probes)
check("no_macro_sequence_fails_macro_gate", v["macro_gate"] is False)
v2 = R.evaluate(("MACRO2", "COLLECT"), probes)
check("macro_sequence_can_fire_on_some_probes", any(v2["per"][p]["macro"] >= 1 for p in R.PROBE_ORDER))

# 3. bank install / uninstall / bit-identical expansion
before = dict(MACROS)
bank = MacroBank()
name = bank.add(("EXPAND_POW", "DISTRIBUTE", "FACTOR"), 2.0, 0.6, 1)
ok = name in MACROS and expand_sequence([name]) == ["EXPAND_POW", "DISTRIBUTE", "FACTOR"]
a = apply_sequence_fast(E["E0"].equation, [name], random.Random(9), render_states=True)
b = apply_sequence_fast(E["E0"].equation, ["EXPAND_POW", "DISTRIBUTE", "FACTOR"], random.Random(9), render_states=True)
check("banked_macro_installs_and_equals_its_expansion", ok and a["rendered"] == b["rendered"])
new_ok = bank.add(MACROS["MACRO2"] + ("COLLECT",), 1, 1, 1) is not None          # genuinely new combo: accepted
dup_stock = bank.add(MACROS["MACRO5"], 1, 1, 1) is None                        # same expansion as a stock macro: rejected
dup_bank = bank.add(("EXPAND_POW", "DISTRIBUTE", "FACTOR"), 1, 1, 1) is None   # already banked: rejected
check("bank_accepts_new_rejects_duplicates", new_ok and dup_stock and dup_bank)
bank.uninstall()
check("uninstall_restores_MACROS_exactly", dict(MACROS) == before)

# 4. shape rules (anti-padding) and negative controls for minting
check("shape_rejects_pure_padding", not combo_ok_shape(("ADD_CANCEL",) * 4))
check("shape_rejects_single_type_repeat", not combo_ok_shape(("DISTRIBUTE",) * 4))
check("shape_rejects_too_short", not combo_ok_shape(("EXPAND_POW", "DISTRIBUTE")))
check("shape_accepts_dense_structural", combo_ok_shape(("EXPAND_POW", "DISTRIBUTE", "FACTOR")))
dead = {"NP": noPow}
b2 = MacroBank()
check("mint_rejects_combo_that_never_fires", mint([("EXPAND_POW", "DISTRIBUTE", "FACTOR")], dead, b2, 1) == [] and not b2.entries)
b2.uninstall()
check("verify_punch_zero_when_nothing_fires", verify_combo(("EXPAND_POW", "DISTRIBUTE", "FACTOR"), dead)["punch"] == 0.0)

# 5. determinism
r1 = R.run("bank", 11, probes, R.held_out_probes()); r2 = R.run("bank", 11, probes, R.held_out_probes())
check("run_is_deterministic", json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True))
check("run_leaves_MACROS_clean", dict(MACROS) == before)

# 6. yardstick and move files untouched vs the 2026-11-05 upload
h = json.load(open(os.path.join(HERE, "golden_hashes_new.json")))
bad = [f for f, x in h.items() if hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() != x]
check("yardstick_and_move_files_byte_identical_to_upload", not bad, f"changed: {bad}")
fails = res.count(False); print(f"TEST_MACRO_BANK {len(res)-fails}/{len(res)} passed"); sys.exit(1 if fails else 0)
