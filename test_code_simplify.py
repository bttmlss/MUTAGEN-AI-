#!/usr/bin/env python3
"""test_code_simplify: independent correctness tests for Coding D.

Covers all eight build stages. Independent of the loop (it does not
import run_code_simplify for the unit tests; the end-to-end tests at
the bottom do run the loop). Run: python3 test_code_simplify.py

Stages:
  1  complexity evaluator — four metrics independently verified
  2  four new moves + exact BRANCH_FOLD — every rewrite and guard
  3  correctness integration — behavior and scope preserved
  4  champion and bridge archives — expansions can lead to reductions
  5  Pareto selection — no weighted-score gaming
  6  macro bank — preconditions are executable
  7  experimental comparison — G baseline, D variants, random control
  8  held-out evaluation — generalization across unseen families
"""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import (Add, Call, Const, IfPos, Let, Mul, Pow, Var, node_count,
                  normalize, preorder_nodes, render)
from code_bloat import (ALL_FAMILIES, FAMILIES, HELD_OUT_FAMILIES, bloat,
                        clean_programs, generate_challenge)
from code_complexity import (complexity_vector, dominates, pareto_frontier)
from code_eval import behavior_ok, scope_ok
from code_simplify_bank import (MOVE_RULES, SimplifyBank, apply_move_rules,
                                apply_rule)
from code_simplify_eval import (branch_coverage_inputs, exhaustive_check,
                                verify_candidate, verify_equivalence)
from code_simplify_moves import (ALL_MOVE_NAMES, G_MOVE_NAMES,
                                 NEW_MOVE_NAMES, branch_fold, constant_fold,
                                 count_sites, dedup_let, g_move_results,
                                 identity_reduce, is_total, move_results,
                                 remove_unused, rename_bound_var)
from run_code_simplify import random_control, run_experiment, simplify_program

res = []


def check(n, ok, d=""):
    res.append(ok)
    print(("PASS " if ok else "FAIL ") + n + (": " + d if d else ""),
          flush=True)


def X(name="x"):
    return Var(name)


# ---------------------------------------------------------------- Stage 1


def test_stage1():
    # Hand-counted trees.
    t1 = Add((X(), Const(1)))                    # N=3 L=0 B=0 D=2
    check("s1_add_metrics", complexity_vector(t1) == (3, 0, 0, 2),
          str(complexity_vector(t1)))
    t2 = Let("a", Add((X(), Const(1))),
             Mul((Var("a"), Const(2))))         # N=7 L=1 B=0 D=3
    check("s1_let_metrics", complexity_vector(t2) == (7, 1, 0, 3),
          str(complexity_vector(t2)))
    t3 = IfPos(X(), Const(1), Const(2))          # N=4 L=0 B=1 D=2
    check("s1_ifpos_metrics", complexity_vector(t3) == (4, 0, 1, 2),
          str(complexity_vector(t3)))
    # The proposal's example: bloated vs simple (x+2)*3.
    bloated = Let("a", Add((X(), Const(2))),
                  Let("b", Mul((Var("a"), Const(3))),
                      Let("c", Add((X(), Const(2))),
                          Let("d", Add((Var("b"), Const(0))),
                              IfPos(Var("c"), Var("d"), Var("d"))))))
    simple = Mul((Add((X(), Const(2))), Const(3)))
    vb, vs = complexity_vector(bloated), complexity_vector(simple)
    check("s1_example_vectors", vb == (20, 4, 1, 6) and vs == (5, 0, 0, 3),
          f"bloated={vb} simple={vs}")
    check("s1_example_dominated", dominates(vs, vb))
    bok, _ = behavior_ok(bloated, simple)
    check("s1_example_behavior", bok)
    # dominates: strict, antisymmetric, ties dominate neither.
    check("s1_dom_strict", dominates((1, 1, 1, 1), (2, 2, 2, 2)))
    check("s1_dom_tradeoff", not dominates((1, 2, 1, 1), (2, 1, 1, 1)))
    check("s1_dom_tie", not dominates((1, 1, 1, 1), (1, 1, 1, 1)))
    check("s1_dom_worse", not dominates((2, 1, 1, 1), (1, 2, 2, 2)))
    # Transitivity.
    a, b, c = (1, 1, 1, 1), (2, 2, 1, 1), (3, 3, 2, 2)
    check("s1_dom_transitive",
          dominates(a, b) and dominates(b, c) and dominates(a, c))
    # Frontier.
    check("s1_frontier_dominated",
          pareto_frontier([(1, 2, 1, 1), (2, 1, 1, 1), (3, 3, 3, 3),
                           (1, 1, 1, 1)]) == [(1, 1, 1, 1)])
    check("s1_frontier_tradeoff",
          sorted(pareto_frontier([(1, 2, 1, 1), (2, 1, 1, 1)]))
          == [(1, 2, 1, 1), (2, 1, 1, 1)])
    check("s1_frontier_dupes",
          pareto_frontier([(1, 1, 1, 1), (1, 1, 1, 1)]) == [(1, 1, 1, 1)])


# ---------------------------------------------------------------- Stage 2


def test_stage2():
    # REMOVE_UNUSED: fires on an unused Let, not when used, not when
    # the value can raise (exp).
    unused = Let("a", Add((X(), Const(1))), Var("y"))
    r = remove_unused(unused)
    check("s2_remove_unused_fires", len(r) == 1 and r[0] == Var("y"),
          render(r[0]) if r else "no result")
    used = Let("a", Add((X(), Const(1))), Add((Var("a"), Const(1))))
    check("s2_remove_unused_used", remove_unused(used) == [])
    raising = Let("a", Call("exp", (X(),)), Var("y"))
    check("s2_remove_unused_exp", remove_unused(raising) == [])
    check("s2_is_total_exp", not is_total(Call("exp", (X(),))))
    check("s2_is_total_float", not is_total(Call("float", (X(),))))
    check("s2_is_total_minmax", is_total(Call("min", (X(), Const(1)))) and
          is_total(Add((X(), Const(1)))))
    # DEDUP_LET: fires on identical nested values.
    e = Add((X(), Const(1)))
    dup = Let("a", e, Let("b", e, Add((Var("a"), Var("b")))))
    r = dedup_let(dup)
    want = Let("a", e, Let("b", Var("a"), Add((Var("a"), Var("b")))))
    check("s2_dedup_fires", len(r) == 1 and r[0] == want,
          render(r[0]) if r else "no result")
    # ... not when the two expressions differ.
    diff = Let("a", e, Let("b", Add((X(), Const(2))),
                           Add((Var("a"), Var("b")))))
    check("s2_dedup_differs", dedup_let(diff) == [])
    # ... the CAPTURE case: the inner value mentions x, so the two
    # values mean different things (inner x = outer binding, outer x
    # = whatever x means further out). A naive e1 == e2 check would
    # rewrite this wrongly; the guard must refuse.
    cap = Let("x", Add((X(), Const(1))),
              Let("y", Add((X(), Const(1))), Var("y")))
    check("s2_dedup_capture_guard", dedup_let(cap) == [])
    # Confirm the naive rewrite WOULD be wrong here (the finding the
    # guard protects against): evaluate both forms at x=5.
    from code_eval import eval_prog
    naive = Let("x", Add((X(), Const(1))),
                Let("y", Var("x"), Var("y")))
    check("s2_dedup_capture_real",
          eval_prog(cap, {"x": 5, "y": 0}) == 7 and
          eval_prog(naive, {"x": 5, "y": 0}) == 6)
    # ... the y == x shadowing case: the value must not mention x
    # (else the capture guard correctly refuses), so use e = y+1.
    # Rename the inner binding to a fresh name, then the rewrite
    # fires, and the result is scope-valid and behavior-preserving.
    e2 = Add((Var("y"), Const(1)))
    shadow = Let("x", e2, Let("x", e2, Add((Var("x"), Const(1)))))
    r = dedup_let(shadow)
    ok = len(r) == 1 and scope_ok(r[0])[0] and \
        behavior_ok(shadow, r[0])[0]
    check("s2_dedup_shadow_rename", ok,
          render(r[0]) if r else "no result")
    # rename_bound_var itself: renaming a binding leaves the value
    # alone (its names refer outward) and renames the body's free
    # occurrences, but not those under a nested rebinding.
    t = Let("a", Add((X(), Const(1))),
            Let("b", Var("a"), Add((Var("a"), Var("b")))))
    rn = rename_bound_var(t, "a", "w")
    want_rn = Let("w", Add((X(), Const(1))),
                  Let("b", Var("w"), Add((Var("w"), Var("b")))))
    check("s2_rename_bound", rn == want_rn, render(rn))
    # CONSTANT_FOLD: fires on Add/Mul of two constants.
    check("s2_constfold_add",
          constant_fold(Add((Const(2), Const(3)))) == [Const(5)])
    check("s2_constfold_mul",
          constant_fold(Mul((Const(2), Const(3)))) == [Const(6)])
    check("s2_constfold_nosite",
          constant_fold(Add((X(), Const(3)))) == [])
    # ... and on a bloated program (const_split must produce an
    # unfolded constant expression for it to fold). If it never
    # fires, that is a finding, not a silent no-op.
    fired = False
    for seed in range(20):
        bloated, _ = generate_challenge("C1", "identity", seed)
        if constant_fold(bloated):
            fired = True
            break
    check("s2_constfold_fires_on_bloat", fired)
    # IDENTITY_REDUCE: fires on +0 / *1, not on +1 / *0.
    check("s2_identity_add",
          identity_reduce(Add((X(), Const(0)))) == [X()])
    check("s2_identity_add_left",
          identity_reduce(Add((Const(0), X()))) == [X()])
    check("s2_identity_mul",
          identity_reduce(Mul((X(), Const(1)))) == [X()])
    check("s2_identity_no_add1",
          identity_reduce(Add((X(), Const(1)))) == [])
    check("s2_identity_no_mul0",
          identity_reduce(Mul((X(), Const(0)))) == [])
    # BRANCH_FOLD: fires on equal branches (canonical form), not on
    # different branches. The result is the branch in canonical
    # (normalized) form, matching the shipped G move.
    check("s2_branchfold_fires",
          branch_fold(IfPos(X(), Add((X(), Const(1))),
                             Add((X(), Const(1))))) ==
          [normalize(Add((X(), Const(1))))])
    check("s2_branchfold_differs",
          branch_fold(IfPos(X(), Add((X(), Const(1))),
                             Add((X(), Const(2))))) == [])
    # Canonical-order fold: then-branch built in a different term
    # order than the else-branch, same normalized form.
    t_order = IfPos(X(),
                    normalize(Add((Mul((Const(2), X())), Pow(X(), 2)))),
                    normalize(Add((Pow(X(), 2), Mul((Const(2), X()))))))
    r = branch_fold(t_order)
    check("s2_branchfold_canonical", len(r) == 1 and
          r[0] == normalize(Add((Mul((Const(2), X())), Pow(X(), 2)))),
          render(r[0]) if r else "no result")
    # Every new move preserves behavior and scope on its test programs.
    cases = [
        ("remove_unused", remove_unused(unused), unused),
        ("dedup", dedup_let(dup), dup),
        ("constfold", constant_fold(Add((Const(2), Const(3)))),
         Add((Const(2), Const(3)))),
        ("identity", identity_reduce(Add((X(), Const(0)))),
         Add((X(), Const(0)))),
        ("branchfold", branch_fold(IfPos(X(), Add((X(), Const(1))),
                                         Add((X(), Const(1))))),
         IfPos(X(), Add((X(), Const(1))), Add((X(), Const(1))))),
    ]
    all_ok = True
    for name, outs, orig in cases:
        for o in outs:
            bok, _ = behavior_ok(orig, o)
            sok, _ = scope_ok(o)
            if not (bok and sok):
                all_ok = False
    check("s2_moves_preserve", all_ok)
    # G moves are reused, not reimplemented: they exist in moves.py
    # and produce results through apply_step.
    g = Let("a", Add((X(), Const(1))), Add((Var("a"), Const(1))))
    check("s2_g_inline_reused", len(g_move_results(g, "INLINE_LET")) == 1)
    check("s2_g_names", set(G_MOVE_NAMES) ==
          {"INLINE_LET", "EXTRACT_CSE", "BRANCH_HOIST", "BRANCH_FOLD"})
    check("s2_new_names", set(NEW_MOVE_NAMES) ==
          {"REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD", "IDENTITY_REDUCE"})
    check("s2_no_flatten", "FLATTEN_BINDINGS" not in ALL_MOVE_NAMES)


# ---------------------------------------------------------------- Stage 3


def test_stage3():
    # A behavior-breaking candidate is rejected.
    orig = Add((X(), Const(1)))
    bad = Add((X(), Const(2)))
    ok, why = verify_equivalence(orig, bad)
    check("s3_behavior_reject", not ok, why or "")
    # A scope-breaking candidate is rejected (dangling t0).
    dangling = Add((Var("t0"), Const(1)))
    ok, why = verify_candidate(orig, dangling)
    check("s3_scope_reject", not ok, why or "")
    # A shadowing Let is rejected by scope_ok.
    shadow = Let("a", Const(1), Let("a", Const(2), Var("a")))
    check("s3_shadow_reject", not scope_ok(shadow)[0])
    # exhaustive_check agrees with behavior_ok on equivalent and on
    # differing programs.
    eq1 = Mul((Add((X(), Const(2))), Const(3)))
    eq2 = Add((Mul((X(), Const(3))), Const(6)))
    ok1, _ = exhaustive_check(eq1, eq2)
    ok2, _ = behavior_ok(eq1, eq2)
    check("s3_exhaustive_agrees_eq", ok1 and ok2)
    ok3, _ = exhaustive_check(eq1, bad)
    check("s3_exhaustive_agrees_diff", not ok3)
    # Branch-coverage inputs extend the standard vectors.
    extra = branch_coverage_inputs()
    check("s3_branch_inputs", len(extra) >= 20 and
          all(set(e) == {"x", "y", "a", "b", "c", "z"} for e in extra),
          f"{len(extra)} vectors")
    # Bloat preserves behavior and scope (the generator's own check,
    # re-verified here on every family and clean program).
    all_ok = True
    for fam in list(FAMILIES) + list(HELD_OUT_FAMILIES):
        for cname in clean_programs():
            bloated, clean = generate_challenge(cname, fam, 11)
            bok, _ = behavior_ok(clean, bloated)
            sok, _ = scope_ok(bloated)
            if not (bok and sok):
                all_ok = False
    check("s3_bloat_preserves", all_ok)
    # Bloating never improves the vector (Pareto-worse or equal).
    worse_ok = True
    for fam in FAMILIES:
        for cname in clean_programs():
            bloated, clean = generate_challenge(cname, fam, 11)
            vb, vc = complexity_vector(bloated), complexity_vector(clean)
            if dominates(vb, vc):
                worse_ok = False
    check("s3_bloat_worsens", worse_ok)
    # The generator is deterministic given a seed.
    b1, _ = generate_challenge("C1", "mixed", 7)
    b2, _ = generate_challenge("C1", "mixed", 7)
    check("s3_bloat_deterministic", b1 == b2)


# ---------------------------------------------------------------- Stage 4


def test_stage4():
    # The bridge payoff (verified case: identity/C4/seed 22). The
    # bloated program is Mul(IfPos(x, a+b, Add(Add(a,0), -b)), 1).
    # Two IDENTITY_REDUCE candidates both dominate the original, but
    # the second is dominated by the first (worse depth) — so it is
    # kept as a BRIDGE, because removing the Add(a,0) wrap exposes a
    # BRANCH_HOIST site the parent did not have: the common term `a`
    # was buried inside the nested Add(a,0), so the branches shared
    # no top-level term. BRANCH_HOIST then fires from the bridge and
    # produces a champion. The expansion led to a later reduction.
    bloated, _ = generate_challenge("C4", "identity", 22)
    r = simplify_program(bloated, seed=22, rounds=6)
    check("s4_bridge_created", r["bridges_created"] >= 1,
          f"created={r['bridges_created']}")
    check("s4_bridge_paid_off", r["bridges_paid_off"] >= 1,
          f"paid_off={r['bridges_paid_off']} detour={r['detour_rate']:.2f}")
    check("s4_bridge_pareto", r["pareto_improved"] and
          r["final_champion_vector"] == (8, 0, 1, 4),
          f"{r['original_vector']} -> {r['final_champion_vector']}")
    # The champion is never lost: the best vector never regresses
    # past the original (it dominates it or equals it).
    check("s4_champion_kept",
          dominates(r["best_vector"], r["original_vector"]) or
          r["best_vector"] == r["original_vector"],
          f"{r['original_vector']} -> {r['best_vector']}")
    # A bridge that produces no improvement within two generations is
    # discarded (it ages out). On a small duplicated expression the
    # CSE bridges cannot pay off, so some must have been discarded:
    # created exceeds the number left at the end.
    small = Mul((Add((X(), Const(1))), Const(2)))
    prog2 = Let("a", small, Add((small, Var("a"))))
    r2 = simplify_program(prog2, seed=11, rounds=6)
    check("s4_bridge_discarded",
          r2["bridges_created"] >= 1 and r2["bridges_paid_off"] == 0
          and r2["bridges_created"] > r2["n_bridges"],
          f"created={r2['bridges_created']} paid={r2['bridges_paid_off']} "
          f"left={r2['n_bridges']}")


# ---------------------------------------------------------------- Stage 5


def test_stage5():
    # No weighted score anywhere: the loop's final champion must be a
    # genuine Pareto improvement (dominates the original), never a
    # trade-off that a weighted score could have smuggled in.
    ok_all = True
    for fam in ("identity", "branch", "binding", "mixed"):
        for cname in ("C1", "C2", "C3"):
            bloated, _ = generate_challenge(cname, fam, 11)
            r = simplify_program(bloated, seed=11, rounds=4)
            if r["pareto_improved"] and not dominates(
                    r["final_champion_vector"], r["original_vector"]):
                ok_all = False
    check("s5_pareto_no_gaming", ok_all)
    # A trade-off (better N, worse L) is NOT a Pareto improvement and
    # is not reported as the final champion.
    from code_simplify_moves import count_sites as _cs  # noqa: F401
    check("s5_tradeoff_not_pareto",
          not dominates((5, 2, 0, 3), (7, 1, 0, 3)))


# ---------------------------------------------------------------- Stage 6


def test_stage6():
    # A banked macro's preconditions are executable: the bank's rules
    # reproduce the move functions' results on test programs.
    cases = [
        ("REMOVE_UNUSED",
         Let("a", Add((X(), Const(1))), Var("y"))),
        ("DEDUP_LET",
         Let("a", Add((X(), Const(1))),
             Let("b", Add((X(), Const(1))),
                 Add((Var("a"), Var("b")))))),
        ("CONSTANT_FOLD", Add((Const(2), Const(3)))),
        ("CONSTANT_FOLD", Mul((Const(2), Const(3)))),
        ("IDENTITY_REDUCE", Add((X(), Const(0)))),
        ("IDENTITY_REDUCE", Mul((X(), Const(1)))),
        ("BRANCH_FOLD", IfPos(X(), Add((X(), Const(1))),
                              Add((X(), Const(1))))),
    ]
    all_ok = True
    for name, prog in cases:
        rule_outs = sorted(map(render, apply_move_rules(name, prog)))
        move_outs = sorted(map(render, move_results(prog, name)))
        if rule_outs != move_outs:
            all_ok = False
    check("s6_rules_executable", all_ok)
    # A macro that fails held-out verification is not banked.
    bank = SimplifyBank(min_programs=1)
    bank.record_application("REMOVE_UNUSED", (10, 1, 0, 3), (8, 0, 0, 3),
                            True, True, "identity", "p1")
    bank.record_held_out("REMOVE_UNUSED", "h1", False)
    ok, why = bank.bank("REMOVE_UNUSED")
    check("s6_heldout_blocks", not ok, why or "")
    # ... and one that passes held-out, with enough programs, banks.
    bank2 = SimplifyBank(min_programs=2)
    bank2.record_application("REMOVE_UNUSED", (10, 1, 0, 3), (8, 0, 0, 3),
                             True, True, "identity", "p1")
    bank2.record_application("REMOVE_UNUSED", (12, 1, 0, 3), (9, 0, 0, 3),
                             True, True, "identity", "p2")
    bank2.record_held_out("REMOVE_UNUSED", "h1", True)
    ok, why = bank2.bank("REMOVE_UNUSED")
    check("s6_banks_when_qualified", ok, why or "")
    # A macro's recorded reduction matches a re-measurement.
    mr = bank2.mean_reduction("REMOVE_UNUSED")
    wr = bank2.worst_reduction("REMOVE_UNUSED")
    check("s6_reduction_matches",
          mr is not None and abs(mr["N"] - 2.5) < 1e-9 and wr == 2,
          f"mean={mr} worst={wr}")
    # A failed verification attempt blocks banking.
    bank3 = SimplifyBank(min_programs=1)
    bank3.record_application("DEDUP_LET", (10, 2, 0, 3), (9, 2, 0, 3),
                             True, True, "binding", "p1")
    bank3.record_application("DEDUP_LET", (10, 2, 0, 3), (9, 2, 0, 3),
                             False, True, "binding", "p2")
    bank3.record_held_out("DEDUP_LET", "h1", True)
    ok, _ = bank3.bank("DEDUP_LET")
    check("s6_failure_blocks", not ok)
    # The bank stores the JSON rules, not descriptions.
    check("s6_rules_are_json",
          all(isinstance(r, dict) and set(r) >= {"name", "pattern",
                                                 "guards", "rewrite"}
              for rules in MOVE_RULES.values() for r in rules))


# ---------------------------------------------------------------- Stages 7+8


def test_stage78():
    # End-to-end: the loop on one bloated program reaches a
    # behavior-preserving champion that Pareto-dominates the original.
    bloated, clean = generate_challenge("C1", "mixed", 11)
    r = simplify_program(bloated, seed=11, rounds=6)
    check("s7_e2e_pareto", r["pareto_improved"],
          f"{r['original_vector']} -> {r['final_champion_vector']}")
    check("s7_e2e_no_beh_fail", r["behavior_failures"] == 0)
    check("s7_e2e_no_scope_fail", r["scope_failures"] == 0)
    # The D8 arm beats the random control on node reduction.
    res = run_experiment(seeds=[11], rounds=4, arms=["D8", "random"],
                         clean_names=("C1", "C2"), verbose=False)
    d8 = res["per_arm"]["D8"]
    rnd = res["per_arm"]["random"]
    check("s7_d8_beats_random",
          d8["mean_node_reduction"] >= rnd["mean_node_reduction"],
          f"D8={d8['mean_node_reduction']} random={rnd['mean_node_reduction']}")
    check("s7_d8_all_pareto", d8["pareto_improved"] == f"{d8['challenges']}/{d8['challenges']}",
          d8["pareto_improved"])
    # Held-out: the bank was exercised on unseen families.
    check("s8_heldout_ran",
          any(v["held_out"] for v in res["bank"].values()),
          str({k: len(v["held_out"]) for k, v in res["bank"].items()}))


def main():
    test_stage1()
    test_stage2()
    test_stage3()
    test_stage4()
    test_stage5()
    test_stage6()
    test_stage78()
    fails = res.count(False)
    print(f"TEST_CODE_SIMPLIFY {len(res) - fails}/{len(res)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
