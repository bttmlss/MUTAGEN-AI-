#!/usr/bin/env python3
"""scorer_rubric: 4-axis times-table grading rubric and empirical-rule percentile scoring.

Each strip is an axis graded 1 to 10:
  A: bounty   (gate bounty / 7)
  B: transfer (fresh family + gate transfer score)
  C: shape    (balanced shape fitness / 100)
  D: shrink   (bloated probe shrink)

Combined grade = A * B * C * D (product of the four axis grades, 1 to 10,000;
darker = higher grade, like a 10x10 times table).

The net predicts the 4-axis Gaussian shape (mean vector + per-axis spread) of its
proposed units BEFORE the mutation runs through the machine. The predicted shape
is scored against the actual distribution of the units' 4-axis grades as a WHOLE
using the empirical-rule percentile bands (68 / 95 / 99.7). The percentile band
the guess achieves is the reward (0.68, 0.95, 0.997, or 0.0).
"""
import math
import random
import numpy as np

import run_macro_bank as RMB
from run_macro_bank import PROBE_ORDER
from expr import node_count
from fastmoves import apply_sequence_fast
from shape_fitness import mean_shape_fitness

AXES = ("A", "B", "C", "D")
MAX_AXIS_GRADE = 10
MIN_AXIS_GRADE = 1
MAX_COMBINED_GRADE = 10000  # 10 x 10 x 10 x 10

BAND_REWARDS = {
    99.7: 0.997,
    95: 0.95,
    68: 0.68,
    0: 0.0,
}


def score_four_strips(seq, probes, bloated, scorer, shared=None):
    """Computes raw scores across all four strips for a sequence, reusing the
    3n-dim shared grid (A[0:n], C[n:2n], D[2n:3n], n = probe count) when provided:
      A: Gate bounty / n (0..1)
      B: Fresh shape transfer score R_B (clamped to 0..1 for rubric grading)
      C: Mean balanced shape-fitness / 100.0 (0..1)
      D: Mean shrink on bloated gate probes (-1..1)
    """
    seq = tuple(seq)
    info = scorer.info(seq)
    s_B = float(info["R"])
    kills = int(info["kills"])
    cells = info["cells"]

    n = len(PROBE_ORDER)
    if shared is not None:
        sh = np.asarray(shared, dtype=float)
        s_A = float(np.mean(sh[0:n]))
        s_C = float(np.mean(sh[n:2 * n]))
        s_D = float(np.mean(sh[2 * n:3 * n]))
    else:
        ev = RMB.evaluate(seq, probes)
        s_A = float(ev["bounty"]) / n
        _, _, per_c = mean_shape_fitness(seq, probes, "BALANCED")
        s_C = float(sum(per_c.values()) / len(per_c)) / 100.0
        shrinks = []
        for name in PROBE_ORDER:
            b = bloated[name]
            tr = apply_sequence_fast(
                b["eq"], list(seq), random.Random(777),
                track_idx=True, illegal="skip", hard_stop=True, render_states=False
            )
            shrinks.append((b["nodes_bloated"] - node_count(tr["states"][-1])) / b["nodes_bloated"])
        s_D = float(sum(shrinks) / len(shrinks))

    return {
        "A": s_A,
        "B": s_B,
        "C": s_C,
        "D": s_D,
        "kills": kills,
        "cells": cells,
    }


def axis_grade(val):
    """Grades a normalized strip value in [0, 1] onto the 1..10 rubric scale."""
    clamped = max(0.0, min(1.0, float(val)))
    g = int(round(1.0 + 9.0 * clamped))
    return max(MIN_AXIS_GRADE, min(MAX_AXIS_GRADE, g))


def combined_grade(grades):
    """Product of the four axis grades (A * B * C * D), range 1..10,000."""
    if isinstance(grades, dict):
        vals = [grades[k] for k in AXES]
    else:
        vals = list(grades)
    if len(vals) != 4:
        raise ValueError(f"Expected 4 axis grades, got {len(vals)}")
    prod = 1
    for v in vals:
        gv = max(MIN_AXIS_GRADE, min(MAX_AXIS_GRADE, int(round(float(v)))))
        prod *= gv
    return int(prod)


def rubric_shading(combined):
    """Shading intensity in [0.0001, 1.0]: darker = higher grade on the times table."""
    return round(float(combined) / float(MAX_COMBINED_GRADE), 4)


def grade_unit(strip_scores):
    """Grades a single proposed unit on the 4-axis rubric (1..10 per axis,
    product combined grade up to 10,000)."""
    if isinstance(strip_scores, dict):
        raw = {k: float(strip_scores[k]) for k in AXES}
    else:
        seq_vals = list(strip_scores)
        raw = {k: float(seq_vals[i]) for i, k in enumerate(AXES)}
    axes = {k: axis_grade(raw[k]) for k in AXES}
    vec = [axes[k] for k in AXES]
    comb = combined_grade(vec)
    return {
        "axes": axes,
        "vector": vec,
        "combined": comb,
        "shading": rubric_shading(comb),
    }


def grade_sequence(seq, probes, bloated, scorer, shared=None):
    """Scores a sequence on all four strips and grades it on the 4-axis rubric."""
    strips = score_four_strips(seq, probes, bloated, scorer, shared=shared)
    rub = grade_unit(strips)
    rub["raw_strips"] = {k: round(strips[k], 4) for k in AXES}
    rub["kills"] = strips["kills"]
    return rub


def _extract_unit_matrix(unit_grades):
    """Converts a list of unit grade dicts or 4-vectors into an (N, 4) float array."""
    rows = []
    for u in unit_grades:
        if isinstance(u, dict):
            if "vector" in u:
                rows.append([float(x) for x in u["vector"]])
            elif "axes" in u:
                rows.append([float(u["axes"][k]) for k in AXES])
            else:
                rows.append([float(u[k]) for k in AXES])
        else:
            rows.append([float(x) for x in u])
    if not rows:
        return np.zeros((0, 4), dtype=float)
    return np.asarray(rows, dtype=float)


def actual_distribution(unit_grades):
    """Summarizes the actual distribution of the proposed units' 4-axis grades
    laid out on the rubric."""
    mat = _extract_unit_matrix(unit_grades)
    n = len(mat)
    if n == 0:
        zeros = {k: 0.0 for k in AXES}
        return {
            "mean": zeros,
            "spread": zeros,
            "mean_vector": [0.0, 0.0, 0.0, 0.0],
            "spread_vector": [0.0, 0.0, 0.0, 0.0],
            "mean_combined": 0.0,
            "max_combined": 0,
            "best_unit_idx": None,
            "n_units": 0,
            "units": [],
        }
    mean_vec = mat.mean(axis=0)
    spread_vec = mat.std(axis=0)
    combs = [combined_grade(row) for row in mat]
    best_idx = max(range(n), key=lambda i: (combs[i], float(mat[i].sum())))
    return {
        "mean": {k: round(float(mean_vec[i]), 4) for i, k in enumerate(AXES)},
        "spread": {k: round(float(spread_vec[i]), 4) for i, k in enumerate(AXES)},
        "mean_vector": [round(float(x), 4) for x in mean_vec],
        "spread_vector": [round(float(x), 4) for x in spread_vec],
        "mean_combined": round(float(np.mean(combs)), 2),
        "max_combined": int(max(combs)),
        "best_unit_idx": int(best_idx),
        "n_units": int(n),
        "units": [[int(round(x)) for x in row] for row in mat],
    }


def _parse_predicted_shape(pred_shape):
    """Extracts (mean_vec, spread_vec) as 4-dim float arrays from pred_shape."""
    if isinstance(pred_shape, dict):
        m = pred_shape.get("mean", pred_shape.get("mean_vector"))
        s = pred_shape.get("spread", pred_shape.get("spread_vector"))
        if isinstance(m, dict):
            m_vec = np.array([float(m[k]) for k in AXES], dtype=float)
        else:
            m_vec = np.asarray(m, dtype=float)
        if isinstance(s, dict):
            s_vec = np.array([float(s[k]) for k in AXES], dtype=float)
        else:
            s_vec = np.asarray(s, dtype=float)
    else:
        m_vec, s_vec = pred_shape
        m_vec = np.asarray(m_vec, dtype=float)
        s_vec = np.asarray(s_vec, dtype=float)
    return m_vec, np.maximum(s_vec, 0.25)


def band_from_z(z):
    """Maps a standardized error z to the empirical-rule percentile band (99.7, 95, 68, or 0)
    and its corresponding reward (0.997, 0.95, 0.68, or 0.0).
      - z <= 1.0 (within 1 SD): 99.7% band (near-perfect guess, reward 0.997)
      - z <= 2.0 (within 2 SD): 95% band   (better guess, reward 0.95)
      - z <= 3.0 (within 3 SD): 68% band   (decent guess, reward 0.68)
      - z >  3.0 (outside 3 SD): 0 band    (miss, reward 0.0)
    """
    z = float(z)
    if z <= 1.0:
        return 99.7, BAND_REWARDS[99.7]
    if z <= 2.0:
        return 95, BAND_REWARDS[95]
    if z <= 3.0:
        return 68, BAND_REWARDS[68]
    return 0, BAND_REWARDS[0]


def score_shape_prediction(pred_shape, actual_dist):
    """Scores a predicted 4-axis Gaussian shape (mean + spread) against the actual
    distribution of unit grades as a WHOLE, all at once, by empirical-rule
    percentile bands (68 / 95 / 99.7).

    Returns a dict with:
      - band: 99.7, 95, 68, or 0
      - reward: 0.997, 0.95, 0.68, or 0.0 (the percentile band achieved IS the reward)
      - z_score: whole-distribution standardized error across all 4 axes
      - axis_z: per-axis standardized error dict
      - frac_within_1sd, frac_within_2sd, frac_within_3sd: fraction of units within 1/2/3 SD
      - unit_accuracies: per-unit prediction accuracy scores for REINFORCE & token ledger
      - unit_bands: per-unit band hits
    """
    mu_pred, sd_pred = _parse_predicted_shape(pred_shape)
    if isinstance(actual_dist, dict) and "units" in actual_dist:
        mat = _extract_unit_matrix(actual_dist["units"])
        mu_act = np.array(
            [actual_dist["mean"][k] for k in AXES] if isinstance(actual_dist.get("mean"), dict)
            else actual_dist["mean_vector"],
            dtype=float,
        )
        sd_act = np.array(
            [actual_dist["spread"][k] for k in AXES] if isinstance(actual_dist.get("spread"), dict)
            else actual_dist["spread_vector"],
            dtype=float,
        )
    else:
        mat = _extract_unit_matrix(actual_dist)
        if len(mat) == 0:
            return {
                "band": 0, "reward": 0.0, "z_score": 99.0,
                "axis_z": {k: 99.0 for k in AXES},
                "frac_within_1sd": 0.0, "frac_within_2sd": 0.0, "frac_within_3sd": 0.0,
                "unit_accuracies": [], "unit_bands": [],
            }
        mu_act = mat.mean(axis=0)
        sd_act = mat.std(axis=0)

    # Effective scale per axis prevents trivial spread inflation or collapse
    eff_scale = np.maximum(sd_pred, 0.35)
    z_mean = np.abs(mu_pred - mu_act) / eff_scale
    z_spread = np.abs(sd_pred - sd_act) / np.maximum(np.maximum(sd_pred, sd_act), 0.5)
    axis_z_vec = np.sqrt(z_mean ** 2 + 0.25 * (z_spread ** 2))
    z_whole = float(np.sqrt(np.mean(axis_z_vec ** 2)))

    band, reward = band_from_z(z_whole)

    # Per-unit standardized distance to the predicted 4-axis Gaussian
    if len(mat) > 0:
        unit_z_mat = (mat - mu_pred[None, :]) / eff_scale[None, :]
        unit_z = np.sqrt(np.mean(unit_z_mat ** 2, axis=1) + 0.15 * float(np.mean(z_spread ** 2)))
        f1 = float(np.mean(unit_z <= 1.0))
        f2 = float(np.mean(unit_z <= 2.0))
        f3 = float(np.mean(unit_z <= 3.0))
        unit_bands = []
        unit_accs = []
        for uz in unit_z:
            ub, ur = band_from_z(float(uz))
            unit_bands.append(ub)
            # Combine whole-distribution band reward with unit-level Gaussian accuracy
            # so REINFORCE and token ledger differentiate which units matched the predicted shape
            u_acc = 0.5 * reward + 0.5 * (ur + 0.05 * math.exp(-0.5 * float(uz) * float(uz)))
            unit_accs.append(round(float(u_acc), 6))
    else:
        f1 = f2 = f3 = 0.0
        unit_bands, unit_accs = [], []

    return {
        "band": band,
        "reward": float(reward),
        "z_score": round(z_whole, 4),
        "axis_z": {k: round(float(axis_z_vec[i]), 4) for i, k in enumerate(AXES)},
        "frac_within_1sd": round(f1, 4),
        "frac_within_2sd": round(f2, 4),
        "frac_within_3sd": round(f3, 4),
        "unit_accuracies": unit_accs,
        "unit_bands": unit_bands,
    }
