#!/usr/bin/env python3
"""Restart smoke tests: every piece, including the FORWARD/KILL
negative controls the task requires. Each test returns (passed,
detail). The runner prints one line per test and writes
smoke_results.json (atomic). Exit code 0 iff all pass.
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import assess_trace, test_variant
from expr import (
    Add,
    Const,
    Mul,
    Pow,
    Var,
    normalize,
    preorder_nodes,
    render,
    validate,
)
from ledger import ProgressRecord
from moves import (
    VOCAB,
    apply_step,
    enumerate_legal_actions,
    expand_sequence,
    legal_names,
)
from mutation import (
    DONOR_D0,
    SEED_M0,
    MutationFunction,
    crossover,
    generate_batch,
    mutate,
    point_edit,
    seed_probe_clones,
)
from trials import macro_run, micro_run

RESULTS = os.path.join(HERE, "smoke_results.json")


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- expr


def t_normalize():
    e = normalize(Mul((Const(2), Const(3))))
    check(e == Const(6), f"2*3 should fold to 6, got {render(e)}")
    e2 = normalize(Add((Const(2), Const(3))))
    check(e2 == Const(5), f"2+3 should fold to 5, got {render(e2)}")
    # normalize must NOT cancel x + (-x) (that is COLLECT's job)
    e3 = normalize(Add((Var("dc"), Mul((Const(-1), Var("dc"))))))
    check(isinstance(e3, Add) and len(e3.terms) == 2,
          f"x + (-x) must survive normalize, got {render(e3)}")
    return "const folding ok; x + (-x) survives normalize (COLLECT cancels)"


# ---------------------------------------------------------------- moves


def t_distribute():
    e = Mul((Add((Var("dc"), Var("ng"))), Var("lift")))
    out = apply_step(e, ("DISTRIBUTE", 0, 0))
    check(out is not None and out != e, "DISTRIBUTE must change the equation")
    check("DISTRIBUTE" in legal_names(e), "DISTRIBUTE must be legal here")
    check(apply_step(Var("dc"), ("DISTRIBUTE", 0, 0)) is None,
          "DISTRIBUTE on a bare Var must be None")
    return f"{render(e)} -> {render(out)}"


def t_factor():
    e = Add((Mul((Var("lift"), Var("dc"))), Mul((Var("lift"), Var("ng")))))
    out = apply_step(e, ("FACTOR", 0, 0))
    check(out is not None and out != e, "FACTOR must change the equation")
    check(isinstance(out, Mul), f"FACTOR should produce a product, got {render(out)}")
    return f"{render(e)} -> {render(out)}"


def t_expand_pow():
    e = Pow(Add((Var("dc"), Var("ng"))), 2)
    out = apply_step(e, ("EXPAND_POW", 0, 0))
    check(out is not None and isinstance(out, Mul),
          f"EXPAND_POW should produce a product, got {render(out) if out else None}")
    return f"{render(e)} -> {render(out)}"


def t_combine_pow():
    e = Mul((Var("dc"), Var("dc")))
    out = apply_step(e, ("COMBINE_POW", 0, 0))
    check(out == Pow(Var("dc"), 2),
          f"COMBINE_POW should give dc^2, got {render(out) if out else None}")
    return f"{render(e)} -> {render(out)}"


def t_collect():
    e = Add((Mul((Const(2), Var("lift"), Var("dh"))),
             Mul((Const(-1), Var("lift"), Var("dh")))))
    out = apply_step(e, ("COLLECT", 0, 0))
    # normalize sorts Mul factors (dh < lift), so the collected term
    # is dh*lift, not lift*dh.
    check(out == normalize(Mul((Var("lift"), Var("dh")))),
          f"COLLECT should give dh*lift, got {render(out) if out else None}")
    # total cancellation -> Const(0) (the legal-move kill mechanism)
    e2 = Add((Var("dc"), Mul((Const(-1), Var("dc")))))
    out2 = apply_step(e2, ("COLLECT", 0, 0))
    check(out2 == Const(0),
          f"COLLECT on x + (-x) should give 0, got {render(out2) if out2 else None}")
    return "COLLECT collects and cancels (total cancel -> 0)"


def t_split_coeff():
    e = Mul((Const(3), Var("dc")))
    # p indexes the value list [1]; index 0 -> split value 1 -> (1, 2).
    out = apply_step(e, ("SPLIT_COEFF", 0, 0))
    check(out is not None and isinstance(out, Add) and len(out.terms) == 2,
          f"SPLIT_COEFF should split into 2 terms, got {render(out) if out else None}")
    return f"{render(e)} -> {render(out)}"


def t_add_cancel():
    e = Add((Var("dc"), Var("ng")))
    out = apply_step(e, ("ADD_CANCEL", 0, 0))
    check(out is not None and out != e, "ADD_CANCEL must change the equation")
    check(len(preorder_nodes(out)) > len(preorder_nodes(e)),
          "ADD_CANCEL must add structure")
    # the inserted pair is built from the equation's OWN symbols: it
    # must be cancelable by COLLECT back toward the original
    out2 = apply_step(out, ("COLLECT", 0, 0))
    check(out2 is not None, "COLLECT must apply after ADD_CANCEL")
    return f"{render(e)} -> {render(out)} -> COLLECT -> {render(out2)}"


def t_inapplicable():
    v = Var("dc")
    for move in ("DISTRIBUTE", "FACTOR", "EXPAND_POW", "COMBINE_POW",
                 "COLLECT", "SPLIT_COEFF", "ADD_CANCEL"):
        check(apply_step(v, (move, 0, 0)) is None,
              f"{move} on a bare Var must be None")
    check(enumerate_legal_actions(v) == [], "bare Var must have no actions")
    return "all 7 moves return None on a bare Var"


def t_macros():
    check(expand_sequence(["MACRO2"]) == ["EXPAND_POW", "DISTRIBUTE"],
          "MACRO2 must expand to EXPAND_POW, DISTRIBUTE")
    check(expand_sequence(["MACRO3"]) == ["EXPAND_POW", "DISTRIBUTE", "ADD_CANCEL"],
          "MACRO3 must expand to EXPAND_POW, DISTRIBUTE, ADD_CANCEL")
    check(expand_sequence(["COLLECT", "MACRO2"]) ==
          ["COLLECT", "EXPAND_POW", "DISTRIBUTE"], "mixed expansion order")
    return "MACRO2/MACRO3 expand to their singles in order"


def t_roundtrips():
    # Inputs must be normalized: the system always works with
    # normalized equations, and raw construction order (lift*dc) differs
    # from normalized order (dc*lift) as a Python object.
    e = normalize(Add((Mul((Var("lift"), Var("dc"))),
                       Mul((Var("lift"), Var("ng"))))))
    f = apply_step(e, ("FACTOR", 0, 0))
    back = apply_step(f, ("DISTRIBUTE", 0, 0))
    check(back == e, f"FACTOR then DISTRIBUTE must round-trip, got {render(back)}")
    p = Pow(Add((Var("dc"), Var("ng"))), 2)
    q = apply_step(p, ("EXPAND_POW", 0, 0))
    back2 = apply_step(q, ("COMBINE_POW", 0, 0))
    check(back2 == p, f"EXPAND_POW then COMBINE_POW must round-trip, got {render(back2)}")
    return "FACTOR<->DISTRIBUTE and EXPAND_POW<->COMBINE_POW round-trip"


# ---------------------------------------------------------------- detectors


def t_positive_control():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")
    t = test_variant(m0, probes["E0"], 12345)
    check(t["forward"], f"M0 must move forward: {t['forward_reason']}")
    check(not t["kill"], f"M0 must not kill: {t['kill_reason']}")
    check(t["complex"], f"M0 must be complex: {t['complex_reason']}")
    check(t["pass"] and t["bounty"] == 0.5, "M0 must pass and earn bounty count 0.5")
    check(t["distinct"] >= 4, f"M0 trace should have >= 4 states, got {t['distinct']}")
    return f"M0 trace: {' -> '.join(t['trace'])}"


def t_stall_empty():
    probes = seed_probe_clones()
    v = MutationFunction(seq=(), label="empty")
    t = test_variant(v, probes["E0"], 1)
    check(not t["forward"], "empty sequence must fail forward")
    check(not t["kill"], "empty sequence must NOT trigger kill (stall != kill)")
    check(not t["pass"] and t["bounty"] == 0, "empty sequence earns nothing")
    return f"empty: distinct={t['distinct']}, forward={t['forward']}, kill={t['kill']}"


def t_stall_no_move():
    probes = seed_probe_clones()
    v = MutationFunction(seq=("COMBINE_POW",), label="nomove")
    t = test_variant(v, probes["E0"], 1)
    check(t["stopped"], "inapplicable move must stop the trace")
    check(not t["forward"], "no-move variant must fail forward")
    check(not t["kill"], "no-move variant must NOT trigger kill (stall != kill)")
    return f"COMBINE_POW on E0: stopped={t['stopped_at']}, distinct={t['distinct']}"


def t_kill_collapse():
    ekill = normalize(Add((Var("dc"), Mul((Const(-1), Var("dc"))))))
    from mutation import Clone
    probe = Clone(ekill, "Ekill")
    v = MutationFunction(seq=("COLLECT",), label="killer")
    t = test_variant(v, probe, 1)
    check(t["kill"], f"total cancellation must trigger kill, got kill={t['kill']}")
    check("constant" in t["kill_reason"], f"kill reason must name collapse: {t['kill_reason']}")
    check(not t["pass"], "killing variant must not pass")
    return f"COLLECT on x + (-x): trace={' -> '.join(t['trace'])}; kill={t['kill_reason']}"


def t_kill_validator():
    bad_add = Add((Var("dc"),))
    ok, why = validate(bad_add)
    check(not ok, "single-term Add must be invalid")
    big = Add(tuple(Var(f"v{i}") for i in range(250)))
    ok2, why2 = validate(big)
    check(not ok2 and "large" in why2, f"oversize expr must be invalid: {why2}")
    deep = Var("dc")
    for _ in range(25):
        deep = Pow(deep, 2)
    ok3, why3 = validate(deep)
    check(not ok3 and "deep" in why3, f"over-deep expr must be invalid: {why3}")
    return "validator rejects malformed, oversize, and over-deep expressions"


def t_complex_2steps():
    probes = seed_probe_clones()
    v = MutationFunction(seq=("EXPAND_POW", "DISTRIBUTE"), label="twostep")
    t = test_variant(v, probes["E0"], 7)
    check(t["forward"], f"2-step variant must still move forward: {t['forward_reason']}")
    check(not t["complex"], f"2 changing steps must NOT be complex: {t['complex_reason']}")
    check(t["pass"] and t["bounty"] == 0.25,
          "forward but not complex must pass with count 0.25 (alive but simple)")
    return f"2-step: forward={t['forward']}, complex={t['complex']}, bounty={t['bounty']}"


def t_complex_1type():
    probes = seed_probe_clones()
    v = MutationFunction(seq=("DISTRIBUTE", "DISTRIBUTE", "DISTRIBUTE"), label="dist3")
    t = test_variant(v, probes["E1"], 7)
    check(t["forward"], f"3xDISTRIBUTE must move forward: {t['forward_reason']}")
    check(not t["complex"], f"1 type must NOT be complex: {t['complex_reason']}")
    check(t["pass"] and t["bounty"] == 0.25, "1-type survivor earns count 0.25")
    return f"3xDISTRIBUTE on E1: changing={t['changing_steps']}, complex={t['complex']}"


def t_determinism():
    probes = seed_probe_clones()
    v = MutationFunction(seq=("EXPAND_POW", "DISTRIBUTE", "COLLECT", "MACRO2"),
                         label="det")
    t1 = test_variant(v, probes["E0"], 999)
    t2 = test_variant(v, probes["E0"], 999)
    check(t1["trace"] == t2["trace"] and t1["steps"] == t2["steps"],
          "same variant + probe + seed must give identical traces")
    return "deterministic traces confirmed"


def t_probe_generality():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")
    for name in ("E1", "E2"):
        t = test_variant(m0, probes[name], 5)
        check(not t["kill"], f"M0 must not kill {name}: {t['kill_reason']}")
        check(legal_names(probes[name].equation),
              f"{name} must admit legal moves")
    return "M0 does not kill E1/E2; both admit legal moves"


def t_generation():
    rng = random.Random(42)
    batch = generate_batch(SEED_M0, DONOR_D0, rng, 12, "M0")
    check(len(batch) >= 8, f"batch should yield >= 8 variants, got {len(batch)}")
    seqs = [v.seq for v in batch]
    check(len(set(seqs)) == len(seqs), "batch variants must be distinct")
    check(all(s != SEED_M0 for s in seqs), "batch variants must differ from base")
    for v in batch:
        for item in v.seq:
            check(item in VOCAB,
                  f"variant item {item} outside vocabulary")
    m = mutate(SEED_M0, DONOR_D0, random.Random(3))
    check(isinstance(m, tuple) and len(m) >= 1, "mutate must return a sequence")
    c = crossover(SEED_M0, DONOR_D0, random.Random(4))
    check(isinstance(c, tuple) and len(c) >= 1, "crossover must return a sequence")
    return f"batch of {len(batch)} distinct variants; mutate/crossover valid"


# ---------------------------------------------------------------- ledger


def t_progress_record():
    # Count only: no money, no fines, no got-beat, no verdict.
    rec = ProgressRecord()
    rec.count("micro", "bounty", key=(1, "v0"))
    rec.count("micro", "bounty", key=(1, "v1"))
    rec.count("macro", "bounty", key=(1, "w0"))
    check(rec.total_bounty() == 3, f"bounty count must be 3, got {rec.total_bounty()}")
    check(rec.counts == {"bounty": 3}, f"counts must be bounty-only, got {rec.counts}")
    try:
        rec.count("micro", "bounty", key=(1, "v0"))
        raise AssertionError("duplicate progress entry must be refused")
    except ValueError:
        pass
    rec2 = ProgressRecord.from_json(rec.to_json())
    check(rec2.total_bounty() == 3 and len(rec2.entries) == 3,
          "progress record JSON round-trip must preserve counts and entries")
    return "count-only record: 3 bounty, duplicate refusal, JSON round-trip ok"


# ---------------------------------------------------------------- trials


def t_key_link():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")
    champs = [MutationFunction(seq=SEED_M0, label="champA"),
              MutationFunction(seq=("DISTRIBUTE", "COLLECT", "EXPAND_POW"),
                               label="champB")]
    rec = ProgressRecord()
    rec_out, winner = macro_run(champs, m0, probes["E0"], random.Random(11), rec)
    check(rec_out["key_link"]["equal"], "macro B input must equal micro survivors")
    check(rec_out["attempts"][0]["b_input"] == ["champA", "champB"],
          "attempt 1 B input must be exactly the champions")
    return f"key link holds; winner={rec_out['winner']}"


def t_micro_failure_loop():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")

    def dead_batch(base_seq, donor_seq, rng, k, label):
        return [MutationFunction(seq=("COMBINE_POW",), label=f"{label}~f{i}")
                for i in range(k)]

    rec = ProgressRecord()
    rec_out, surv = micro_run(m0, probes["E0"], random.Random(2), rec,
                              k=6, max_attempts=2, batch_fn=dead_batch)
    check(rec_out["stalled"] and rec_out["survivors"] == [] and surv == [],
          "micro with only failing variants must stall with no survivors")
    check(rec_out["fails"] == 2 and rec_out["bounty_count"] == 0,
          "2 fails must earn bounty count 0 (no fines exist anymore)")
    return "micro b->a loop stalls after max attempts, bounty count 0"


def t_macro_failure_loop():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")
    champs = [MutationFunction(seq=SEED_M0, label="champ0")]
    rec = ProgressRecord()
    rec_out, winner = macro_run(champs, m0, probes["E0"], random.Random(3), rec,
                                max_attempts=2,
                                mutate_fn=lambda seq, donor, rng: ("COMBINE_POW",))
    check(rec_out["stalled"] and rec_out["winner"] is None and winner is None,
          "macro with only failing mutations must stall with no winner")
    check(len(rec_out["attempts"]) == 2, "macro must use both attempts")
    check("loop_back_batch" in rec_out["attempts"][0],
          "failed macro attempt 1 must record the B->A loop-back batch")
    return "macro B->A loop stalls after max attempts"


TESTS = [
    ("normalize", t_normalize),
    ("move_distribute", t_distribute),
    ("move_factor", t_factor),
    ("move_expand_pow", t_expand_pow),
    ("move_combine_pow", t_combine_pow),
    ("move_collect", t_collect),
    ("move_split_coeff", t_split_coeff),
    ("move_add_cancel", t_add_cancel),
    ("moves_inapplicable", t_inapplicable),
    ("macro_expansion", t_macros),
    ("roundtrips", t_roundtrips),
    ("positive_control_M0", t_positive_control),
    ("stall_empty_sequence", t_stall_empty),
    ("stall_no_applicable_move", t_stall_no_move),
    ("kill_total_cancellation", t_kill_collapse),
    ("kill_validator", t_kill_validator),
    ("complex_boundary_2steps", t_complex_2steps),
    ("complex_boundary_1type", t_complex_1type),
    ("determinism", t_determinism),
    ("probe_generality", t_probe_generality),
    ("variant_generation", t_generation),
    ("progress_record", t_progress_record),
    ("key_link", t_key_link),
    ("micro_failure_loop", t_micro_failure_loop),
    ("macro_failure_loop", t_macro_failure_loop),
]


def main():
    results = []
    for name, fn in TESTS:
        try:
            detail = fn()
            results.append({"test": name, "passed": True, "detail": detail})
            print(f"PASS {name}: {detail}", flush=True)
        except Exception as exc:
            results.append({"test": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
    n_pass = sum(1 for r in results if r["passed"])
    doc = {"tests": results, "passed": n_pass, "total": len(results),
           "all_pass": n_pass == len(results)}
    atomic_json(RESULTS, doc)
    print(f"SMOKE {n_pass}/{len(results)} passed", flush=True)
    return 0 if doc["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
