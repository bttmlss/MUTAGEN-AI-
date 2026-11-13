#!/usr/bin/env python3
"""test_phys_grade: tests for phys_grade.py. Run:
PYTHONHASHSEED=0 python3 test_phys_grade.py
Prints PASS/FAIL per test. Exit code 0 iff all pass."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import Add, Const, Deriv, Mul, Pow, Var
from phys_abc_tournament import ENGINE_P_SEED_BASE
from phys_grade import (dup_factors, dup_terms, grade_sequence, head_to_head,
                        numeric_check, pick_winner, rank_by_grade, sample_env)
from run_engine_p import DIM, PHYS_ORDER, build_phys7

FAILURES = []
PROBES, EXPECTED = build_phys7()

# Three real gate-passing sequences for seed 11 (found by phys_grade.main):
# the first two share Engine P's champion prefix. Their final trees differ.
PREFIX = ("MACRO6", "MACRO8", "DERIV_EXPAND", "MACRO3", "MACRO13", "MACRO6",
          "MACRO14")
SEQ_BEST = PREFIX + ("DISTRIBUTE", "COMBINE_POW")        # fully collected
SEQ_CHAMP = PREFIX + ("MACRO6", "MACRO3", "COLLECT")     # Engine P champion
SEQ_MESSY = PREFIX + ("EXPAND_POW", "MACRO6", "MACRO3", "FACTOR",
                      "DISTRIBUTE", "COMBINE_POW")       # cancelling terms left


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


G_BEST = grade_sequence(SEQ_BEST, PROBES, EXPECTED)
G_CHAMP = grade_sequence(SEQ_CHAMP, PROBES, EXPECTED)
G_MESSY = grade_sequence(SEQ_MESSY, PROBES, EXPECTED)


# ------------------------------------------------------------ numeric check


def t1_variables_get_distinct_dimension_consistent_values():
    env = sample_env(0)
    check("t1a_every_variable_distinct", len(set(env.values())) == len(env),
          f"{len(env)} variables, {len(set(env.values()))} distinct values")
    check("t1b_same_dimension_variables_differ",
          env["x0"] != env["x"] and env["v0"] != env["v"],
          f"x0={env['x0']:.4f} x={env['x']:.4f}")
    # scaling the units must scale each variable by its dimension monomial
    ref, sc = sample_env(0, (1.0, 1.0, 1.0)), sample_env(0)
    mu, lu, tu = 2.5, 1.7, 0.6
    ok = all(abs(sc[n] - ref[n] * mu ** d[0] * lu ** d[1] * tu ** d[2]) < 1e-12
             for n, d in DIM.items())
    check("t1c_values_follow_dimension", ok)


def t2_numeric_check_catches_wrong_value_and_wrong_units():
    v0, a, t, x0 = Var("v0"), Var("a"), Var("t"), Var("x0")
    orig = Add((v0, Mul((a, t)), Mul((a, t))))
    good = Add((v0, Mul((Const(2), a, t))))
    bad = Add((v0, Mul((a, t))))          # lost one a*t: dimension fine, number wrong
    check("t2a_equal_rewrite_passes", numeric_check(orig, good, (0, 1, -1)) == (True, True))
    vo, uo = numeric_check(orig, bad, (0, 1, -1))
    check("t2b_wrong_number_fails", vo is False, f"value_ok={vo}")
    # same number, wrong units: x0 is a length, claim it is a time
    vw, uw = numeric_check(x0, x0, (0, 0, 1))
    check("t2c_right_number_wrong_units_fails", vw is True and uw is False,
          f"value_ok={vw} units_ok={uw}")


def t3_derivatives_evaluated_independently_of_the_move():
    t, a, v0, x0 = Var("t"), Var("a"), Var("v0"), Var("x0")
    pos = Add((x0, Mul((v0, t)), Mul((a, Pow(t, 2)))))
    d1 = Deriv("t", pos)
    d2 = Deriv("t", Deriv("t", pos))
    right1 = Add((v0, Mul((Const(2), a, t))))
    wrong1 = Add((v0, Mul((a, t))))
    check("t3a_first_derivative", numeric_check(d1, right1, (0, 1, -1)) == (True, True))
    check("t3b_wrong_derivative_fails", numeric_check(d1, wrong1, (0, 1, -1))[0] is False)
    check("t3c_second_derivative",
          numeric_check(d2, Mul((Const(2), a)), (0, 1, -2)) == (True, True))


# ----------------------------------------------------------------- structure


def t4_structure_counters():
    v0, t, a, m = Var("v0"), Var("t"), Var("a"), Var("m")
    check("t4a_dup_terms_counts_like_terms",
          dup_terms(Add((Mul((v0, t)), Mul((Const(2), v0, t)), a))) == 1)
    check("t4b_dup_factors_counts_t_t", dup_factors(Mul((a, t, t))) == 1)
    check("t4c_dup_factors_sees_t_times_t_squared",
          dup_factors(Mul((t, Pow(t, 2)))) == 1)
    check("t4d_collected_has_none",
          dup_terms(Add((v0, Mul((Const(2), a, t))))) == 0 and
          dup_factors(Mul((m, Pow(v0, 2)))) == 0)


# ------------------------------------------------------------- grade / rank


def t5_two_gate_passers_have_different_grades():
    both = G_BEST["gate"] and G_CHAMP["gate"]
    check("t5a_both_pass_gate", both)
    check("t5b_phys_score_cannot_tell_them_apart",
          G_BEST["phys_score"] == 1.0 and G_CHAMP["phys_score"] == 1.0,
          f"{G_BEST['phys_score']} vs {G_CHAMP['phys_score']}")
    check("t5c_grades_differ", G_BEST["grade"] != G_CHAMP["grade"],
          f"{G_BEST['grade']} vs {G_CHAMP['grade']}")
    check("t5d_numeric_and_dimension_survive_in_both",
          G_BEST["numeric_ok"] and G_CHAMP["numeric_ok"])
    check("t5e_better_tree_has_better_grade", G_BEST["grade"] > G_CHAMP["grade"],
          f"dup_factors {G_BEST['dup_factors']} vs {G_CHAMP['dup_factors']}")


def t6_ranking_picks_the_better_one_in_any_order():
    w1 = pick_winner([G_CHAMP, G_BEST])
    w2 = pick_winner([G_BEST, G_CHAMP])
    check("t6a_winner_is_better_grade",
          w1["status"] == "winner" and w1["winner"]["seq"] == SEQ_BEST,
          w1["status"])
    check("t6b_order_independent", w2["winner"]["seq"] == SEQ_BEST)
    hh = head_to_head(G_CHAMP, G_BEST)
    check("t6c_head_to_head", hh is not None and hh["seq"] == SEQ_BEST)
    check("t6d_rank_order",
          [g["seq"] for g in rank_by_grade([G_MESSY, G_CHAMP, G_BEST])] ==
          [SEQ_BEST, SEQ_CHAMP, SEQ_MESSY])


def t7_grade_sees_what_phys_score_and_length_miss():
    check("t7a_messy_passes_gate_with_phys_score_1",
          G_MESSY["gate"] and G_MESSY["phys_score"] == 1.0)
    check("t7b_messy_value_and_units_still_right", G_MESSY["numeric_ok"])
    check("t7c_messy_loses_on_uncollected_terms",
          G_MESSY["dup_terms"] > 0 and G_MESSY["grade"] < G_CHAMP["grade"],
          f"dup_terms={G_MESSY['dup_terms']}")
    check("t7d_grade_is_not_sequence_length",
          len(G_CHAMP["seq"]) > len(G_BEST["seq"]) and
          G_BEST["grade"] > G_CHAMP["grade"],
          f"len {len(G_BEST['seq'])} beats len {len(G_CHAMP['seq'])}")


def t8_gate_stays_the_bouncer():
    bad = grade_sequence(ENGINE_P_SEED_BASE, PROBES, EXPECTED)
    check("t8a_seed_base_fails_gate_and_gets_no_grade",
          bad["gate"] is False and bad["grade"] is None)
    check("t8b_non_passer_not_ranked", rank_by_grade([bad]) == [])


def t9_stall_and_tie_are_reported_not_invented():
    bad = grade_sequence(ENGINE_P_SEED_BASE, PROBES, EXPECTED)
    st = pick_winner([bad, bad])
    check("t9a_all_fail_is_stalled", st["status"] == "stalled" and st["winner"] is None)
    # SEQ_BEST and a longer sequence with the same final trees tie
    twin = grade_sequence(SEQ_BEST + ("COLLECT",), PROBES, EXPECTED)
    if twin["gate"] and twin["grade"] == G_BEST["grade"]:
        tie = pick_winner([G_BEST, twin])
        check("t9b_equal_grades_tie_no_winner",
              tie["status"] == "tie" and tie["winner"] is None)
    else:
        check("t9b_equal_grades_tie_no_winner (twin not equal; skipped)", True)
    one = pick_winner([G_BEST, G_BEST])
    check("t9c_duplicates_are_one_passer", one["passers"] == 1 and one["status"] == "winner")
    # a numeric failure among passers must lose, tuple order is decisive
    fake_lo = {"seq": ("x",), "gate": True, "grade": (6, 0, 0, 40)}
    fake_hi = {"seq": ("y",), "gate": True, "grade": (7, -5, -5, 0)}
    check("t9d_numeric_failure_outranks_everything_else",
          pick_winner([fake_lo, fake_hi])["winner"]["seq"] == ("y",))


if __name__ == "__main__":
    for fn in (t1_variables_get_distinct_dimension_consistent_values,
               t2_numeric_check_catches_wrong_value_and_wrong_units,
               t3_derivatives_evaluated_independently_of_the_move,
               t4_structure_counters,
               t5_two_gate_passers_have_different_grades,
               t6_ranking_picks_the_better_one_in_any_order,
               t7_grade_sees_what_phys_score_and_length_miss,
               t8_gate_stays_the_bouncer,
               t9_stall_and_tie_are_reported_not_invented):
        fn()
    print()
    print(f"{'ALL PASS' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)}")
    sys.exit(1 if FAILURES else 0)
