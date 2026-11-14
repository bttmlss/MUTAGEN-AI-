#!/usr/bin/env python3
"""Tests for the single-net prediction machine (2026-11-08).

Covers:
  1. Shape prediction output form (4-axis mean + spread, before mutation runs, shape learning)
  2. Rubric grading (1-10 per axis, product of four axes, diagram example 1,890, max 10,000)
  3. Percentile-band scoring (68 / 95 / 99.7 empirical rule bands, capturing vs missing)
  4. Token color IDs (one edit = one unit, banked macro = one unit, rubric position, brightness = pred accuracy)
  5. Single-net arm runs with no A/B/C split and records per-round predictions, bands, and rewards
"""
import json, os, random, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

import run_two_engine_fresh_bank as FB
import run_net_engine as NE
from moves import MACROS, expand_sequence
from net_policy import EditPolicy, build_pstate, N_LEARN, STATE_DIM
from net_tokens import (TokenBook, Provenance, CLASS_HUE, token_class,
                        unit_token_name, count_units)
from scorer_rubric import (AXES, MAX_COMBINED_GRADE, axis_grade, combined_grade,
                           rubric_shading, grade_unit, grade_sequence,
                           actual_distribution, score_shape_prediction)

PASS = []


def ok(name, cond, info=""):
    PASS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


def test_shape_prediction_form():
    probes = FB.build_probes()
    bloated = NE.build_bloated(probes)
    bank = FB.DiverseFreshBank(cap=8, prefix="FRESH")
    book, prov = TokenBook(), Provenance()
    try:
        seq = FB.BASES["m0"]
        sg = NE.shared_grid(seq, probes, bloated)
        ps = build_pstate(seq, [0.5] * N_LEARN, bank, probes, book, shared=sg)
        pol = EditPolicy(seed=7)
        pred = pol.predict_shape(ps, rows=[0, 1, 2, 3])

        has_keys = (
            isinstance(pred, dict)
            and "mean" in pred and "spread" in pred
            and "mean_vector" in pred and "spread_vector" in pred
            and all(k in pred["mean"] for k in AXES)
            and all(k in pred["spread"] for k in AXES)
            and len(pred["mean_vector"]) == 4
            and len(pred["spread_vector"]) == 4
        )
        ok("shape prediction output form has 4-axis mean and spread", has_keys)

        in_bounds = (
            all(1.0 <= pred["mean"][k] <= 10.0 for k in AXES)
            and all(pred["spread"][k] > 0.0 for k in AXES)
        )
        ok("predicted 4-axis means in [1, 10] and spreads > 0", in_bounds,
           f"mean={pred['mean_vector']} spread={pred['spread_vector']}")

        # Verify NetProposer predicts shape BEFORE scorer runs on children
        nprng = np.random.default_rng(42)
        prop = NE.NetProposer(pol, nprng, bank, probes, book, prov, "test")
        props = prop.propose(seq, 6, [0.5] * N_LEARN, "r1:base", 1)
        ok("NetProposer records pre-mutation shape prediction for batch",
           "r1:base" in prop.predictions and len(props) == 6 and "predicted_shape" in props[0][1])

        # Verify shape head learns toward target actual distribution
        target_units = [[8, 9, 7, 6], [8, 8, 7, 6], [9, 9, 7, 7], [8, 9, 8, 6]]
        act = actual_distribution(target_units)
        l0 = pol.update_shape([(ps, [0, 1, 2, 3], act)])["shape_loss"]
        for _ in range(25):
            l_last = pol.update_shape([(ps, [0, 1, 2, 3], act)])["shape_loss"]
        ok("shape prediction head learns toward actual distribution", l_last < l0,
           f"loss {l0:.4f} -> {l_last:.4f}")
    finally:
        bank.uninstall()


def test_rubric_grading():
    ok("axis_grade maps [0, 1] onto 1..10",
       axis_grade(0.0) == 1 and axis_grade(1.0) == 10 and 1 <= axis_grade(0.5) <= 10)

    # Diagram example: A7 * B9 * C5 * D6 = 1,890
    ex = combined_grade({"A": 7, "B": 9, "C": 5, "D": 6})
    ok("combined_grade product matches times-table diagram example (7*9*5*6 = 1890)",
       ex == 1890, f"got {ex}")

    g_min = grade_unit({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})
    g_max = grade_unit({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0})
    ok("combined_grade bounds: min=1 and max=10,000",
       g_min["combined"] == 1 and g_max["combined"] == MAX_COMBINED_GRADE == 10000)

    ok("rubric_shading darker for higher grades",
       rubric_shading(1) < rubric_shading(1890) < rubric_shading(10000) == 1.0)

    probes = FB.build_probes()
    bloated = NE.build_bloated(probes)
    srng = random.Random(42)
    A = FB.draw_shapes_by_block(srng, FB.TRAIN_BLOCKS, 2, set(), FB.TRAIN_POOL)
    scorer = NE.Scorer(A, probes)
    seq = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
    sg = NE.shared_grid(seq, probes, bloated)
    gr = grade_sequence(seq, probes, bloated, scorer, shared=sg)
    ok("grade_sequence grades real sequence on all 4 axes (1..10) and product (1..10,000)",
       all(1 <= gr["axes"][k] <= 10 for k in AXES) and 1 <= gr["combined"] <= 10000,
       f"axes={gr['axes']} combined={gr['combined']}")


def test_percentile_band_scoring():
    units = [
        {"axes": {"A": 7, "B": 8, "C": 6, "D": 5}, "vector": [7, 8, 6, 5], "combined": 1680},
        {"axes": {"A": 8, "B": 8, "C": 6, "D": 6}, "vector": [8, 8, 6, 6], "combined": 2304},
        {"axes": {"A": 7, "B": 9, "C": 7, "D": 5}, "vector": [7, 9, 7, 5], "combined": 2205},
        {"axes": {"A": 6, "B": 7, "C": 5, "D": 4}, "vector": [6, 7, 5, 4], "combined": 840},
    ]
    act = actual_distribution(units)

    # Near-perfect guess (within 1 SD -> 99.7% band, reward 0.997)
    pred_997 = {"mean": act["mean"], "spread": {k: max(0.8, act["spread"][k]) for k in AXES}}
    sc_997 = score_shape_prediction(pred_997, act)
    ok("percentile scoring: matching shape hits 99.7 band with reward 0.997",
       sc_997["band"] == 99.7 and abs(sc_997["reward"] - 0.997) < 1e-9,
       f"band={sc_997['band']} z={sc_997['z_score']}")

    # 2 SD guess -> 95% band, reward 0.95
    pred_95 = {"mean": {k: act["mean"][k] + 1.4 for k in AXES}, "spread": {k: 1.0 for k in AXES}}
    sc_95 = score_shape_prediction(pred_95, act)
    ok("percentile scoring: 2-SD guess hits 95 band with reward 0.95",
       sc_95["band"] == 95 and abs(sc_95["reward"] - 0.95) < 1e-9,
       f"band={sc_95['band']} z={sc_95['z_score']}")

    # 3 SD guess -> 68% band, reward 0.68
    pred_68 = {"mean": {k: act["mean"][k] + 2.4 for k in AXES}, "spread": {k: 1.0 for k in AXES}}
    sc_68 = score_shape_prediction(pred_68, act)
    ok("percentile scoring: 3-SD guess hits 68 band with reward 0.68",
       sc_68["band"] == 68 and abs(sc_68["reward"] - 0.68) < 1e-9,
       f"band={sc_68['band']} z={sc_68['z_score']}")

    # Miss (> 3 SD) -> band 0, reward 0.0
    pred_miss = {"mean": {k: 1.0 for k in AXES}, "spread": {k: 0.6 for k in AXES}}
    sc_miss = score_shape_prediction(pred_miss, act)
    ok("percentile scoring: far-off guess misses (band 0, reward 0.0)",
       sc_miss["band"] == 0 and sc_miss["reward"] == 0.0,
       f"band={sc_miss['band']} z={sc_miss['z_score']}")

    ok("percentile scoring: capturing guess scores strictly higher than non-capturing",
       sc_997["reward"] > sc_95["reward"] > sc_68["reward"] > sc_miss["reward"])


def test_token_color_ids_and_units():
    book, prov = TokenBook(), Provenance()
    prov.root(("EXPAND_POW", "DISTRIBUTE"))

    # Install a banked macro that expands to 3 moves
    MACROS["FRESH_UNIT_TEST"] = ("FACTOR", "COLLECT", "DISTRIBUTE")
    try:
        expanded_len = len(expand_sequence(["FRESH_UNIT_TEST"]))
        edit_single = ("insert", 1, -1, "COLLECT")
        edit_banked = ("insert", 2, -1, "FRESH_UNIT_TEST")

        eid1 = book.next_id("net", 1)
        eid2 = book.next_id("net", 1)
        u1 = book.register_unit(eid1, edit_single, ("EXPAND_POW", "COLLECT", "DISTRIBUTE"))
        u2 = book.register_unit(eid2, edit_banked, ("EXPAND_POW", "COLLECT", "FRESH_UNIT_TEST"))

        ok("one edit = one unit with unique color ID",
           eid1 != eid2 and u1["unit_count"] == 1 and u1["hex"].startswith("#"))

        ok("banked macro proposed as edit counts as ONE unit, not its component edits",
           expanded_len == 3 and u2["unit_count"] == 1 and count_units([edit_single, edit_banked]) == 2
           and unit_token_name(edit_banked) == "FRESH_UNIT_TEST" and u2["class"] == "BANK")

        rub1 = grade_unit({"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6})
        rub2 = grade_unit({"A": 0.3, "B": 0.2, "C": 0.4, "D": 0.1})
        for _ in range(8):
            book.record_unit_rubric(eid1, edit_single, rub1, pred_accuracy=+0.45, kind="UNIVERSAL")
            book.record_unit_rubric(eid2, edit_banked, rub2, pred_accuracy=-0.35, kind="BREAKS")

        c1, info1 = book.colour("COLLECT")
        c2, info2 = book.colour("FRESH_UNIT_TEST")
        ok("token color ID carries 4-axis rubric position",
           book.units[eid1]["rubric"]["combined"] == rub1["combined"]
           and info1["rubric_position"] is not None
           and info1["rubric_position"]["axes"] == {k: float(rub1["axes"][k]) for k in AXES})

        ok("brightness tracks prediction accuracy while hue = class and saturation = confidence",
           info1["brightness"] > info2["brightness"]
           and info1["prediction_accuracy"] > 0 > info2["prediction_accuracy"]
           and info1["class"] == "COLLECT" and info2["class"] == "BANK"
           and abs(info1["confidence"] - 8 / (8 + 5.0)) < 1e-3)
    finally:
        MACROS.pop("FRESH_UNIT_TEST", None)


def test_single_net_arm_no_abc():
    probes = FB.build_probes()
    NE.ROUNDS, NE.PROBE_EVERY = 3, 0
    NE.OUTDIR = tempfile.mkdtemp()

    # Verify abc_layer is retired and arm='abc' is rejected
    abc_retired = not os.path.exists(os.path.join(HERE, "abc_layer.py"))
    abc_rejected = False
    try:
        NE.run_line("abc", "m0", 11, probes)
    except ValueError:
        abc_rejected = True
    ok("ABC layer retired: abc_layer.py absent and arm='abc' rejected", abc_retired and abc_rejected)

    r, pol = NE.run_line("net", "m0", 11, probes, tag="unit_")
    ok("single-net arm returns single EditPolicy (no A/B policy tuple or mode split)",
       isinstance(pol, EditPolicy) and not hasattr(pol, "mode"))

    rounds = r["rounds"]
    all_have_pred = all(
        "predicted_shape" in x and "actual_distribution" in x
        and x["band_hit"] in (0, 68, 95, 99.7)
        and x["reward"] in (0.0, 0.68, 0.95, 0.997)
        for x in rounds
    )
    ok("every round records predicted_shape, actual_distribution, band_hit, and reward",
       len(rounds) == 3 and all_have_pred,
       f"bands={[x['band_hit'] for x in rounds]} rewards={[x['reward'] for x in rounds]}")

    led_path = os.path.join(NE.OUTDIR, "unit_net_m0_11.ledger.jsonl")
    with open(led_path) as fh:
        led_rows = [json.loads(line) for line in fh]
    ok("single-net trains on prediction accuracy and writes rubric grades to ledger",
       len(led_rows) > 0 and "rubric_axes" in led_rows[0] and "pred_acc" in led_rows[0]
       and float(np.abs(pol.params["v"]).sum()) > 0)


if __name__ == "__main__":
    test_shape_prediction_form()
    test_rubric_grading()
    test_percentile_band_scoring()
    test_token_color_ids_and_units()
    test_single_net_arm_no_abc()
    bad = [n for n, c in PASS if not c]
    print(f"\n{len(PASS) - len(bad)}/{len(PASS)} passed")
    sys.exit(1 if bad else 0)