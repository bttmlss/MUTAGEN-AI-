#!/usr/bin/env python3
"""Per-engine fit-back gate for Mutagen: math, code, calculus, physics.

Principle (Adrian): anywhere a model works on an equation, the product
should go back into the model. Each engine's champion goes back into
ITS OWN engine, judged on that engine's own probes and yardstick.

Built 2026-11-12 per fitback-per-engine-prompt-2026-11-12.md. NEW FILE
ONLY: nothing shipped is modified. fitback_gate.py is imported (the M0
check is reused, not duplicated); the loops are imported and their own
phase functions are called for the mini-runs.

Entry point
-----------
    fitback_engine_check(engine, candidate, **kw) -> (verdict, reason, report)

engine is "math" | "code" | "calculus" | "physics". candidate is a
move-list (tuple of move names, macros allowed for calc/phys). Verdict
is PASS or FAIL; reason names the first failing check. The same A/B/C
shape runs for every engine:

  A  same plugs      every item is a real move of that engine, and no
                     item is dead (never fires on any probe).
  B  same kind of    the final states are valid trees that still
     output          evaluate to finite numbers, and the candidate does
                     not blur apart probes the original kept apart
                     (calc/phys; not applicable to code, where two
                     bloated programs legitimately simplify to the
                     same clean one).
  C  still works     value / behavior preserved on fixed inputs; the
                     engine's own yardstick holds (calc: derivative
                     resolves + calc score; physics: dimensions + phys
                     score; code: behavior_ok + scope_ok); a short
                     mini-run of the engine's own loop with the
                     candidate as base does not get worse.

Verdict reasons (first failure wins; order is the order below):
  A, GATE, FITS_BUT_UNCHANGED, DEAD_MOVE, BLOATED, B1, B3, C2,
  C-DERIV, C-DIM, C-SCORE, C-BEHAVIOR, C-SCOPE, C3.
Math returns whatever fitback_gate._check_m0 returns (its reasons are
A, GATE, FITS_BUT_UNCHANGED, DEAD_MOVE, BLOATED, C2, C3).

HONEST LIMITS (also stated in the report):
  * No shipped move changes value or behavior (checked on every single
    move over the calc and physics probes, and on the 8 code moves),
    so the value/behavior tripwire can only be fired by a synthetic
    control (an injected `apply_fn`, or a patched evaluator for math).
    The tests say so on each such case.
  * Code has no move that grows a program on the code probes, so the
    code BLOATED control is also synthetic.
  * Dead-move is judged per ITEM (a macro counts as live if any of its
    moves fires on any probe at its position in the line).
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("PYTHONHASHSEED", "0")

import fitback_gate as _fg                               # noqa: E402
from code_eval import behavior_ok, eval_prog, scope_ok   # noqa: E402
from expr import Deriv, node_count, preorder_nodes       # noqa: E402
from fastmoves import apply_sequence_fast                # noqa: E402
from moves import VOCAB, expand_sequence                 # noqa: E402

ENGINES = ("math", "code", "calculus", "physics")

# Same bloat limit as the M0 slot (fitback_gate.BLOAT_FACTOR, 1.5x).
BLOAT_FACTOR = _fg.BLOAT_FACTOR
# Mini-run size and tolerance. Calc and physics scores live in [0, 1];
# 0.05 is the per-engine analogue of fitback_gate.GLOBAL_TOL (1.0 on a
# 0-8 bounty scale is ~12%; 0.05 on a 0-1 score is 5%, stricter).
MINI_ROUNDS = 2
MINI_SEED = 11
SCORE_TOL = 0.05
# Code probes: (clean program, family, seed). The first two are the
# shipped loop's own bloated bases (seeds 11, 22); the held-out is the
# loop's held-out program; C2/C3 add programs with other shapes.
CODE_PROBES = (("C1", "mixed", 11), ("C1", "mixed", 22),
               ("C1", "heldout_unused", 999),
               ("C2", "mixed", 11), ("C3", "mixed", 11))


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
def _fail_factory(report):
    def fail(reason, detail=""):
        report["checks"].append((reason, detail))
        return ("FAIL", reason, report)
    return fail


def _envs(tree):
    """Three fixed integer input vectors over the tree's variables
    (all 2; 1,2,3 cycling; -1,0,1,2 cycling). Fixed, so repeatable."""
    names = sorted({n.name for _, n in preorder_nodes(tree) if n._rank == 1})
    return [{v: 2 for v in names},
            {v: (i % 3) + 1 for i, v in enumerate(names)},
            {v: ((i + 1) % 4) - 1 for i, v in enumerate(names)}]


def _tree_ok(tree):
    return all(n._ok for _, n in preorder_nodes(tree))


def _has_deriv(tree):
    return any(isinstance(n, Deriv) for _, n in preorder_nodes(tree))


def _finite_everywhere(tree, start):
    """(ok, detail): tree evaluates to a finite number on the start
    tree's fixed inputs."""
    for env in _envs(start):
        try:
            v = eval_prog(tree, env)
        except Exception as e:  # noqa: BLE001 - any eval failure is B1
            return False, f"evaluation failed on {env}: {e!r}"
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return False, f"non-finite output on {env}: {v}"
    return True, ""


def _value_preserved(start, final):
    """(ok, detail): same value as the start on every fixed input."""
    for env in _envs(start):
        v0 = eval_prog(start, env)
        v1 = eval_prog(final, env)
        if abs(v0 - v1) > 1e-9:
            return False, f"value changed on {env}: {v0} -> {v1}"
    return True, ""


def resolve_line(items, bank_combos=None):
    """Expand bank names (CRUNCH<n>, CALC<n>, PHYS<n>) through the
    run's bank snapshot ({name: {"combo": [...]}}); leave everything
    else as is. Returns a tuple of items. A bank name with no combo is
    left in place (the check then fails it at A)."""
    out = []
    for it in items:
        if bank_combos and it in bank_combos:
            out.extend(bank_combos[it]["combo"])
        else:
            out.append(it)
    return tuple(out)


# --------------------------------------------------------------------------
# Engine specs (lazy, cached)
# --------------------------------------------------------------------------
_SPECS = {}


def _spec(engine):
    if engine in _SPECS:
        return _SPECS[engine]
    if engine == "calculus":
        from calc_abc_tournament import CHAMP22
        from run_engine_e import (CALC_ORDER, CALC_SEEDS, build_calc7,
                                  evaluate_calc)
        probes = build_calc7()
        sp = {"name": "calculus", "probes": probes, "order": list(CALC_ORDER),
              "seeds": CALC_SEEDS, "expected": None,
              "base": tuple(CHAMP22),
              "evaluate": lambda seq: evaluate_calc(seq, probes),
              "score_key": "calc_score"}
    elif engine == "physics":
        from phys_abc_tournament import phys_base_for_seed
        from run_engine_p import (PHYS_ORDER, PHYS_SEEDS, build_phys7,
                                  evaluate_phys)
        probes, expected = build_phys7()
        sp = {"name": "physics", "probes": probes, "order": list(PHYS_ORDER),
              "seeds": PHYS_SEEDS, "expected": expected,
              "base": tuple(phys_base_for_seed(MINI_SEED, probes, expected)),
              "evaluate": lambda seq: evaluate_phys(seq, probes, expected),
              "score_key": "phys_score"}
    else:
        raise ValueError(f"no move-list spec for engine {engine!r}")
    _SPECS[engine] = sp
    return sp


def default_orig(engine):
    """The loop's own starting base line for the engine: calc CHAMP22,
    physics Engine P's seed-11 champion, math BASES['m0'], code () (the
    unmodified bloated program)."""
    if engine == "math":
        return tuple(_fg.BASES["m0"])
    if engine == "code":
        return ()
    return _spec(engine)["base"]


def _apply_moves(spec, seq, label):
    """Apply a calc/phys move-list to one probe the way the engine's own
    evaluation does (skip illegal, hard stop). Returns (final_tree,
    applied_item_indexes)."""
    eq = spec["probes"][label].equation
    tr = apply_sequence_fast(eq, list(seq), random.Random(spec["seeds"][label]),
                             track_idx=True, illegal="skip", hard_stop=True,
                             render_states=False)
    return tr["states"][-1], {s["idx"] for s in tr["steps"]}


# --------------------------------------------------------------------------
# Calculus and physics: one shared move-list check
# --------------------------------------------------------------------------
def _check_moves_engine(engine, candidate, orig=None, apply_fn=None,
                        mini_fn=None, mini_seed=MINI_SEED):
    spec = _spec(engine)
    apply_fn = apply_fn or _apply_moves
    cand = tuple(candidate)
    orig = tuple(orig) if orig is not None else spec["base"]
    report = {"slot": engine, "checks": []}
    fail = _fail_factory(report)
    order, probes = spec["order"], spec["probes"]

    # ---- A: same plugs -- every item is a real move of this engine ----
    if not cand:
        return fail("A", "empty move-list")
    bad = [m for m in cand if m not in VOCAB]
    if bad:
        return fail("A", f"not a move of this engine: {sorted(set(bad))}")
    report["checks"].append(("A", "pass"))

    # ---- GATE: the engine's own forward + alive, on every probe ----
    ev_c = spec["evaluate"](cand)
    ev_o = spec["evaluate"](orig)
    if not all(ev_o["per"][p]["pass"] for p in order):
        return fail("GATE", "original base fails forward+alive on a probe "
                            "(harness fault)")
    failed = [p for p in order if not ev_c["per"][p]["pass"]]
    if failed:
        return fail("GATE", f"forward+alive rejects this list on "
                            f"{','.join(failed)}; fit-back does not run on it")
    report["checks"].append(("GATE", "pass"))

    if cand == orig:
        return fail("FITS_BUT_UNCHANGED", "candidate list is the original")

    fin_c, applied = {}, {}
    fin_o = {}
    for p in order:
        fin_c[p], applied[p] = apply_fn(spec, cand, p)
        fin_o[p], _ = _apply_moves(spec, orig, p)

    # ---- A (live): no item that never fires on any probe ----
    dead = [i for i in range(len(cand))
            if not any(i in applied[p] for p in order)]
    if dead:
        return fail("DEAD_MOVE", "items that fire on no probe: "
                    + ", ".join(f"#{i} {cand[i]}" for i in dead))
    # ---- BLOATED: final nodes over BLOAT_FACTOR x the start, per probe ----
    for p in order:
        start_n = node_count(probes[p].equation)
        final_n = node_count(fin_c[p])
        if final_n > BLOAT_FACTOR * start_n:
            return fail("BLOATED", f"{p}: final {final_n} nodes is over "
                                   f"{BLOAT_FACTOR}x the starting {start_n}")
    report["checks"].append(("A-live/BLOATED", "pass"))

    # ---- B: same kind of output ----
    for p in order:
        if not _tree_ok(fin_c[p]):
            return fail("B1", f"{p}: final state has an invalid node")
        ok, why = _finite_everywhere(fin_c[p], probes[p].equation)
        if not ok:
            return fail("B1", f"{p}: {why}")
    for i, p in enumerate(order):
        for q in order[i + 1:]:
            if fin_o[p] != fin_o[q] and fin_c[p] == fin_c[q]:
                return fail("B3", f"candidate blurs {p} and {q}, which the "
                                  "original kept apart")
    report["checks"].append(("B", "pass"))

    # ---- C: the engine still works ----
    for p in order:                                   # value preserved
        ok, why = _value_preserved(probes[p].equation, fin_c[p])
        if not ok:
            return fail("C2", f"{p}: {why}")
    for p in order:                                   # derivative resolves
        if _has_deriv(probes[p].equation) and _has_deriv(fin_c[p]):
            return fail("C-DERIV", f"{p}: a derivative is still unresolved "
                                   "(scoring by dodging the derivative)")
    if engine == "physics":                           # dimensions hold
        from run_engine_p import dimension_of
        for p in order:
            if dimension_of(fin_c[p]) != spec["expected"][p]:
                return fail("C-DIM", f"{p}: final dimension is not the "
                                     "expected one")
    key = spec["score_key"]
    if ev_c[key] < ev_o[key] - 1e-9:                  # yardstick not worse
        return fail("C-SCORE", f"{key} {ev_c[key]:.3f} fell below the "
                               f"original's {ev_o[key]:.3f}")
    report["checks"].append(("C1-C2", f"pass ({key} {ev_c[key]:.3f} vs "
                                      f"{ev_o[key]:.3f})"))

    # ---- C3: short mini-run of this engine's loop with candidate as base ----
    mini_fn = mini_fn or (_mini_run_calc if engine == "calculus"
                          else _mini_run_phys)
    ok, detail = mini_fn(cand, orig, seed=mini_seed)
    if not ok:
        return fail("C3", detail)
    report["checks"].append(("C3", detail))
    return ("PASS", "all parts pass", report)


def _compare_scores(c_scores, o_scores, label):
    if not c_scores:
        return False, "mini-run produced no champion"
    if not o_scores:
        return False, "original mini-run produced no champion (harness fault)"
    mc, mo = sum(c_scores) / len(c_scores), sum(o_scores) / len(o_scores)
    if mc < mo - SCORE_TOL:
        return False, (f"mini-run mean champion {label} {mc:.3f} fell below "
                       f"the original's {mo:.3f} by more than {SCORE_TOL}")
    return True, f"mini-run mean {label} {mc:.3f} vs original {mo:.3f}"


def _mini_run_calc(cand, orig, rounds=MINI_ROUNDS, seed=MINI_SEED):
    """calc_loop's own phases (micro -> crunch -> macro -> advance), run
    for a few rounds from a given base. Mean champion calc_score."""
    import calc_loop as cl
    from calc_marketplace import CalcMarketplace
    from run_engine_e import DiverseCalcBank, build_calc7
    probes = build_calc7()

    def run(base):
        market = CalcMarketplace()
        bank = DiverseCalcBank(cap=8, prefix="CALC")
        bank.probes = probes
        rng = random.Random(seed)
        base = tuple(base)
        scores = []
        try:
            for rno in range(1, rounds + 1):
                _, mc = cl.micro_phase(base, probes, rng, rno, bank, market)
                if mc is not None:
                    cl.crunch_calc_champ(mc, probes, bank, rno)
                mbase = tuple(mc["seq"]) if mc is not None else base
                _, mac, _ = cl.macro_phase(probes, bank, market, mbase)
                champ = mac if mac is not None else mc
                if champ is not None:
                    scores.append(champ["calc_score"])
                    base = ((mac["seq"][0],) if mac is not None
                            else tuple(mc["seq"]))
        finally:
            bank.uninstall()
        return scores

    return _compare_scores(run(cand), run(orig), "calc_score")


def _mini_run_phys(cand, orig, rounds=MINI_ROUNDS, seed=MINI_SEED):
    """phys_loop's own phases, a few rounds from a given base. Mean
    champion phys_score."""
    import phys_loop as pl
    from phys_abc_tournament import phys_complexity_vector
    from phys_marketplace import PhysMarketplace
    from run_engine_p import DiversePhysBank, build_phys7
    probes, expected = build_phys7()

    def run(base):
        market = PhysMarketplace()
        bank = DiversePhysBank(cap=pl.BANK_CAP, prefix="PHYS")
        bank.probes = probes
        rng = random.Random(seed)
        base = tuple(base)
        scores = []
        try:
            for rno in range(1, rounds + 1):
                _, mc = pl.micro_phase(base, probes, expected, rng, rno,
                                       market)
                if mc is None:
                    fat, fat_vec = base, phys_complexity_vector(
                        base, probes, expected)
                else:
                    pl.crunch_phys_micro_champ(mc, probes, bank, rno)
                    fat, fat_vec = tuple(mc["seq"]), mc["vector"]
                _, mac, _ = pl.macro_phase(probes, expected, bank, market,
                                           fat, fat_vec)
                champ = mac if mac is not None else mc
                if champ is not None:
                    scores.append(champ["phys_score"])
                    base = ((mac["seq"][0],) if mac is not None
                            else tuple(mc["seq"]))
        finally:
            bank.uninstall()
        return scores

    return _compare_scores(run(cand), run(orig), "phys_score")


# --------------------------------------------------------------------------
# Code
# --------------------------------------------------------------------------
_CODE_CACHE = {}


def _code_probes():
    if "p" not in _CODE_CACHE:
        from code_bloat import generate_challenge
        _CODE_CACHE["p"] = {
            f"{c}/{f}/s{s}": generate_challenge(c, f, s)[0]
            for c, f, s in CODE_PROBES}
    return _CODE_CACHE["p"]


def _apply_code(prog, seq):
    """Deterministic first-result application with skip: a move with no
    site on this program is skipped (not applied). Returns (final,
    applied_item_indexes)."""
    from code_simplify_moves import move_results
    cur, applied = prog, set()
    for i, move in enumerate(seq):
        try:
            outs = move_results(cur, move)
        except Exception:  # noqa: BLE001 - a move that raises has no site
            continue
        if outs:
            cur = outs[0]
            applied.add(i)
    return cur, applied


def _check_code(candidate, orig=None, apply_fn=None, mini_fn=None,
                mini_seed=MINI_SEED):
    from code_simplify_moves import ALL_MOVE_NAMES
    apply_fn = apply_fn or _apply_code
    cand = tuple(candidate)
    report = {"slot": "code", "checks": []}
    fail = _fail_factory(report)
    progs = _code_probes()

    # ---- A: every item is one of the 8 code moves ----
    if not cand:
        return fail("A", "empty move-list")
    bad = [m for m in cand if m not in ALL_MOVE_NAMES]
    if bad:
        return fail("A", f"not a replayable code move: {sorted(set(bad))}")
    report["checks"].append(("A", "pass"))

    fin, applied = {}, {}
    for name, prog in progs.items():
        fin[name], applied[name] = apply_fn(prog, cand)
    dead = [i for i in range(len(cand))
            if not any(i in applied[n] for n in progs)]
    if dead:
        return fail("DEAD_MOVE", "items that fire on no probe: "
                    + ", ".join(f"#{i} {cand[i]}" for i in dead))
    for name, prog in progs.items():
        s, f = node_count(prog), node_count(fin[name])
        if f > BLOAT_FACTOR * s:
            return fail("BLOATED", f"{name}: final {f} nodes is over "
                                   f"{BLOAT_FACTOR}x the starting {s}")
    report["checks"].append(("A-live/BLOATED", "pass"))

    # ---- B: valid trees that still evaluate to finite numbers ----
    for name, prog in progs.items():
        if not _tree_ok(fin[name]):
            return fail("B1", f"{name}: final program has an invalid node")
        ok, why = _finite_everywhere(fin[name], prog)
        if not ok:
            return fail("B1", f"{name}: {why}")
    report["checks"].append(("B", "pass"))

    # ---- C: behavior_ok and scope_ok on every probe ----
    for name, prog in progs.items():
        ok, why = behavior_ok(prog, fin[name])
        if not ok:
            return fail("C-BEHAVIOR", f"{name}: {why}")
    for name in progs:
        ok, why = scope_ok(fin[name])
        if not ok:
            return fail("C-SCOPE", f"{name}: {why}")
    report["checks"].append(("C-behavior/scope", "pass"))

    # ---- C3: short mini-run of the code loop with candidate as base ----
    mini_fn = mini_fn or _mini_run_code
    ok, detail = mini_fn(cand, seed=mini_seed)
    if not ok:
        return fail("C3", detail)
    report["checks"].append(("C3", detail))
    return ("PASS", "all parts pass", report)


def _mini_run_code(cand, rounds=MINI_ROUNDS, seed=MINI_SEED):
    """code_loop's own phases from a program: the unmodified bloated
    program (original) vs the program with the candidate applied. Lean
    yardstick: final node count after the mini-run must not be larger."""
    import code_loop as cl
    from code_bloat import generate_challenge
    from code_complexity import complexity_vector
    from code_marketplace import CodeMarketplace
    base0 = generate_challenge("C1", "mixed", seed)[0]
    held = generate_challenge("C1", "heldout_unused", 999)[0]
    start, _ = _apply_code(base0, cand)

    def run(base):
        market, bank = CodeMarketplace(), cl.CodeLoopBank(cap=8, prefix="CRUNCH")
        rng = random.Random(seed)
        for rno in range(1, rounds + 1):
            _, mc, _ = cl.micro_phase(base, rng, rno, bank, market)
            if mc is not None:
                cl.crunch_micro_champ(mc, base, held, bank, rno)
            _, mac, _ = cl.macro_phase(base, bank, market)
            champ = mac if mac is not None else mc
            if champ is not None:
                base = champ["prog"]
        return complexity_vector(base)[0]

    n_orig, n_cand = run(base0), run(start)
    if n_cand > n_orig:
        return False, (f"mini-run final size {n_cand} nodes is larger than "
                       f"the original's {n_orig}")
    return True, f"mini-run final size {n_cand} nodes vs original {n_orig}"


# --------------------------------------------------------------------------
# Math: the existing M0 slot, lifted into the per-engine shape
# --------------------------------------------------------------------------
def _check_math(candidate, orig=None, **_unused):
    """Reuses fitback_gate._check_m0 (imported, not duplicated). That
    check is hard-wired to BASES['m0'] as the original, so `orig` is
    accepted for a uniform signature but must be None or the m0 base."""
    if orig is not None and tuple(orig) != tuple(_fg.BASES["m0"]):
        raise ValueError("the reused M0 check judges against BASES['m0'] "
                         "only; it cannot take another original")
    verdict, reason, report = _fg._check_m0(tuple(candidate))
    report["engine"] = "math"
    return verdict, reason, report


# --------------------------------------------------------------------------
# Diagnostic: the live part of a line
# --------------------------------------------------------------------------
def prune_dead(engine, candidate):
    """The candidate with its dead items (items that fire on no probe)
    removed. Under the skip policy calc/physics/code use, a skipped item
    changes nothing and consumes no randomness, so the pruned list walks
    the SAME trajectory on every probe: this is the line's live part.
    Math stops at a dead move instead of skipping it, so pruning is not
    defined there. Returns a tuple."""
    cand = tuple(candidate)
    if engine == "math":
        raise ValueError("pruning is defined for skip-policy engines only")
    if engine == "code":
        applied = [_apply_code(p, cand)[1] for p in _code_probes().values()]
    else:
        sp = _spec(engine)
        applied = [_apply_moves(sp, cand, p)[1] for p in sp["order"]]
    return tuple(m for i, m in enumerate(cand)
                 if any(i in a for a in applied))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def fitback_engine_check(engine, candidate, orig=None, apply_fn=None,
                         mini_fn=None, mini_seed=MINI_SEED):
    """Check a candidate move-list against its own engine's fit-back
    slot. Returns (verdict, reason, report). apply_fn / mini_fn are
    test hooks (synthetic controls); leave them out for real use."""
    if engine == "math":
        return _check_math(candidate, orig)
    if engine == "code":
        return _check_code(candidate, orig, apply_fn, mini_fn, mini_seed)
    if engine in ("calculus", "physics"):
        return _check_moves_engine(engine, candidate, orig, apply_fn,
                                   mini_fn, mini_seed)
    raise ValueError(f"unknown engine: {engine!r}")
