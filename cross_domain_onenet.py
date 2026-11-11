#!/usr/bin/env python3
"""cross_domain_onenet: the ONE-NET hypothesis test (Adrian's
question, 2026-11-11: "maybe the micro and macro nets are
confused").

Collapse the two-net system (Net_micro + Net_macro, one per
marketplace, combined = average of both + 0.10 synergy bonus) into
ONE net and see what happens. The v2 loops, marketplaces, gates,
bounties, and recording rules are FIXED — this is a NET-ARCHITECTURE
test only.

EVIDENCE THE NETS ARE CONFUSED (the motivation, all measured):
  (1) the Issue 1 diagnosis (Claude's six-issues package, verified
      Nov 11) found Net_micro's lean head is wrong-signed (~ -0.2)
      on macro tournaments it never trains on — the averaging drags
      the combined down;
  (2) the nets cross-predict each other's tournament types (the
      dissociation tables show net_micro_on_macro and
      net_macro_on_micro);
  (3) on five seeds (multiseed v2, Nov 11) the macro net is BETTER
      than the micro net on physics (0.5789 vs 0.35) yet the
      combined physics lean is anti-predictive (skill -0.2692) —
      the nets disagree and the combination is worse than either
      alone.

THE FIVE-SEED TWO-NET BASELINE TO BEAT (multiseed v2):
  pooled 0.4609 (n=128), corrected chance 0.4544, margin +0.0065,
  skill +0.0076 (dead chance); per-domain math 0.3846, code 0.7333,
  calculus 0.25, physics 0.4359; math macro skill +0.0667
  (chance), physics macro skill -0.2692; zero-shot pooled 0.4035
  (->math 0.282, ->code 0.7556, ->calculus 0.1833, ->physics
  0.3932); banks math max 2/8, code 1/8, calculus 8/8 every seed,
  physics 3/8.

WHAT THE ONE NET IS:
  A SINGLE PriceFeatCrossDomainPolicy (the shipped 16-dim policy,
  imported — not redefined), trained on ALL tournaments (micro AND
  macro, both types, all four domains) and predicting BOTH types.
  NO averaging across nets, NO synergy bonus — the single net's
  prediction IS the combined prediction. Feature vector stays
  16-dim (10 base + 6 price features, features 10-15 live from
  each domain's own market); binary target (measured-best) is
  unchanged.

TRAINING RULE (documented choice): the IDENTICAL shipped rule as
  the two-net system — binary REINFORCE inherited from
  CrossDomainPolicy.train via PriceFeatCrossDomainPolicy: reward 1
  if the greedy pick is the measured-best else 0, baseline FIXED
  at chance 1/3, two updates per record (fat head against
  measured_best_fat, lean head against measured_best_lean), lr
  0.1, hidden 16 tanh, two output heads sharing the hidden layer.
  The Issue-1 fix route (listwise cross-entropy on the
  measured-best label, 3 epochs/record, own-net routing) was
  verified Nov 11 but its adoption is PENDING Adrian's call — and
  the five-seed two-net baseline was produced with shipped
  REINFORCE. Switching learner AND architecture at once would
  confound the test (a change in the numbers could be the learner,
  not the one net), so the learner stays REINFORCE. The
  own-net-scores-its-own-type routing is VACUOUS for one net: the
  single net scores both types, so there is no routing decision
  and no "never trains on this type" gap by construction.

HOW THE RUN USES THE SHIPPED v2 CYCLE (the one structural
  deviation, stated plainly): run_cross_domain_4d_loop_cycle takes
  (policy_micro, policy_macro) and is NOT modified. run_cycle_onenet
  passes THE SAME policy object as both arguments. Inside that
  cycle:
    - both MarketFourDomainPredictors wrap the same policy with
      identical market/bank wiring, so their scores are identical
      (predict is a pure read) — the average of a score with
      itself IS that score, so `combined` equals the single net's
      prediction exactly;
    - every train call (micro records via policy_micro.train,
      macro records via policy_macro.train) trains the SAME net,
      so the single net trains on BOTH tournament types;
    - the +0.10 synergy bonus still fires (both slots always
      agree, trivially) — but it is PROVABLY WINNER-NEUTRAL: it
      adds 0.10 to the candidate that already has the highest
      combined score among the eligible, so the argmax cannot
      change, and the recorded winner and accuracy are exactly the
      single net's top pick and its accuracy. The test suite
      proves this (brute-force over random score vectors, and
      agreement of the pure tournament below), and
      verify_single_net_records re-proves it on every tournament
      of the real run.
  The pure single-predictor tournament run_tournament_onenet (no
  averaging code at all, no synergy step) exists alongside, and
  the tests prove it yields IDENTICAL winners, accuracies, and
  train records to the shared-policy path on the same inputs.
  Record shape is UNCHANGED: the tournament dicts carry the same
  keys, with the two pred_* slot pairs both filled from the single
  net (so _serialize_record / _summarize / build_strips_4d compute
  identically); the dissociation fields collapse by construction
  (accuracy_micro == accuracy_macro == accuracy) and
  synergy_rate reads 1.0 in the reused-cycle path — an artifact of
  the shared-policy wiring, NOT evidence of agreement between two
  nets. The pure tournament reports agreement None and synergy
  False.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cross_domain_4d_market import (MarketFourDomainPolicy,
                                    MarketFourDomainPredictor)
from cross_domain_4d_loop_v2 import run_cross_domain_4d_loop_cycle
from cross_domain_pricefeat import (N_FEATURES, N_PRICE_FEATURES,
                                    PriceFeatCrossDomainPolicy)

# The single net IS the shipped pricefeat policy (17-dim input: 16
# features + yardstick bit). Aliased, not redefined — same weights
# shape, same binary REINFORCE rule, same two heads.
OneNetPolicy = PriceFeatCrossDomainPolicy
OneNetPredictor = MarketFourDomainPredictor
ONENET_POLICY_INPUT_DIM = 17  # 16 features + yardstick bit
ONENET_SEED = 11  # the micro net's init seed in the two-net baseline
# (the macro net's seed-22 init has no counterpart in a one-net
# system: there is only one init to choose).


# ---------------------------------------------------------------- pure one-net tournament


def run_tournament_onenet(predictor, evaluate_fn, measured_best_fn,
                          domain, base, candidates, yardstick,
                          label=""):
    """A tournament with ONE predictor and NO averaging / NO synergy
    step. Verbatim _run_tournament from cross_domain_4d_loop_v2
    with the second predictor removed: the single net's scores ARE
    the combined scores, combined_scored == combined, the winner is
    the single net's top-ranked ELIGIBLE candidate, and the train
    record carries BOTH measured-bests (fat and lean) exactly as
    the two-net tournament does. Record shape is identical to
    _run_tournament's output (same keys), with both pred_* slot
    pairs filled from the single net so _serialize_record /
    _summarize compute identically; agreement is None (no second
    net to agree with) and synergy_bonus_applied is False."""
    assert yardstick in ("fat", "lean")
    key = "pred_fat" if yardstick == "fat" else "pred_lean"
    yb = 0 if yardstick == "fat" else 1
    reset = getattr(predictor, "reset", None)
    if callable(reset):
        reset()
    base_context = None
    if hasattr(predictor, "base_context"):
        base_context = predictor.base_context(base)
    preds = [predictor.predict(c, base, base_context)
             for c in candidates]
    evals = [evaluate_fn(c, base, yardstick, label=f"{label}-{i}")
             for i, c in enumerate(candidates)]
    eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
    # THE one-net line: combined IS the single net's scores.
    combined = [preds[i][key] for i in range(len(candidates))]
    combined_scored = list(combined)  # no synergy step exists here
    top = None
    if eligible:
        top = max(eligible, key=lambda i: (preds[i][key], -i))
    winner_idx = None
    if eligible:
        winner_idx = max(eligible, key=lambda i: (combined_scored[i], -i))
    measured_best_idx = None
    accuracy = None
    if eligible:
        measured_best_idx = measured_best_fn(evals, eligible, yardstick)
        accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
    train_record = None
    if eligible and measured_best_idx is not None:
        mb_fat = measured_best_fn(evals, eligible, "fat")
        mb_lean = measured_best_fn(evals, eligible, "lean")
        train_record = {
            "features": [p["pstate"]["features"] for p in preds],
            "measured_best": measured_best_idx,
            "measured_best_fat": mb_fat,
            "measured_best_lean": mb_lean,
            "yardstick": yb,
            "domain": domain,
        }
    return {
        "label": label,
        "domain": domain,
        "yardstick": yardstick,
        "base": base,
        "candidates": list(candidates),
        "pred_fat_micro": [p["pred_fat"] for p in preds],
        "pred_lean_micro": [p["pred_lean"] for p in preds],
        "pred_fat_macro": [p["pred_fat"] for p in preds],
        "pred_lean_macro": [p["pred_lean"] for p in preds],
        "combined": combined,
        "combined_scored": combined_scored,
        "agreement": None,
        "synergy_bonus_applied": False,
        "top_micro": top,
        "top_macro": top,
        "evals": evals,
        "eligible": eligible,
        "winner_idx": winner_idx,
        "winner": candidates[winner_idx] if winner_idx is not None else None,
        "measured_best_idx": measured_best_idx,
        "accuracy": accuracy,
        "accuracy_micro": accuracy,
        "accuracy_macro": accuracy,
        "train_record": train_record,
        "single_net": True,
    }


# ---------------------------------------------------------------- cycle (shared-policy wiring)


def run_cycle_onenet(policy, math_probes, calc_probes, phys_probes,
                     phys_expected, rng_math, rng_code, rng_calc,
                     rng_phys, rounds=4, label="cycle", clean="C1",
                     family="mixed", seed=11, train=True,
                     train_domains=None, code_bank=None):
    """The 4-domain v2 loop cycle with ONE net: the shipped
    run_cross_domain_4d_loop_cycle called with THE SAME policy
    object as both policy_micro and policy_macro. The cycle file
    is not modified and no loop/marketplace/gate/bounty/recording
    rule changes. Consequences (see the module docstring): the
    single net trains on every record (micro AND macro, all four
    domains); `combined` in every tournament equals the single
    net's scores; the +0.10 synergy bonus still fires in the
    reused code but is provably winner-neutral. Returns the same
    per-round, per-domain records as the two-net cycle."""
    return run_cross_domain_4d_loop_cycle(
        policy, policy, math_probes, calc_probes, phys_probes,
        phys_expected, rng_math, rng_code, rng_calc, rng_phys,
        rounds=rounds, label=label, clean=clean, family=family,
        seed=seed, train=train, train_domains=train_domains,
        code_bank=code_bank)


# ---------------------------------------------------------------- verification


def verify_single_net_records(records):
    """Post-hoc proof, over raw cycle records, that the run really
    was one net: for every micro/macro tournament, (a) the two pred
    slots are identical (same policy, same wiring), (b) `combined`
    equals the single net's scores, (c) the winner is the single
    net's top-ranked eligible candidate (recomputed from the
    pre-bonus combined scores), (d) accuracy is the single net's
    top-pick accuracy, and (e) accuracy_micro == accuracy_macro ==
    accuracy. Returns {n_tournaments, n_checked, failures} —
    failures empty means the shared-policy path behaved exactly as
    one net on every tournament."""
    failures = []
    n_tourn = 0
    n_checked = 0
    for rec in records:
        for which in ("micro", "macro"):
            t = rec.get(which)
            if t is None:
                continue
            n_tourn += 1
            key = "pred_fat" if t["yardstick"] == "fat" else "pred_lean"
            slot_micro = t[f"{key}_micro"]
            slot_macro = t[f"{key}_macro"]
            if len(slot_micro) != len(slot_macro) or any(
                    abs(a - b) > 1e-12 for a, b in zip(slot_micro, slot_macro)):
                failures.append(
                    f"{rec['domain']} r{rec['round']} {which}: "
                    f"pred slots differ")
                continue
            if any(abs(a - b) > 1e-12
                   for a, b in zip(t["combined"], slot_micro)):
                failures.append(
                    f"{rec['domain']} r{rec['round']} {which}: "
                    f"combined != single-net scores")
                continue
            n_checked += 1
            if t["eligible"]:
                top_single = max(t["eligible"],
                                 key=lambda i: (t["combined"][i], -i))
                if t["winner_idx"] != top_single:
                    failures.append(
                        f"{rec['domain']} r{rec['round']} {which}: "
                        f"winner {t['winner_idx']} != single-net top "
                        f"{top_single}")
                if t["measured_best_idx"] is not None:
                    want = 1.0 if top_single == t["measured_best_idx"] else 0.0
                    if t["accuracy"] != want:
                        failures.append(
                            f"{rec['domain']} r{rec['round']} {which}: "
                            f"accuracy {t['accuracy']} != single-net "
                            f"top-pick accuracy {want}")
                if not (t["accuracy_micro"] == t["accuracy"]
                        and t["accuracy_macro"] == t["accuracy"]):
                    failures.append(
                        f"{rec['domain']} r{rec['round']} {which}: "
                        f"per-slot accuracies differ from combined")
    return {"n_tournaments": n_tourn, "n_checked": n_checked,
            "failures": failures}


def single_net_type_split(ser_records):
    """The dissociation question, answered from serialized pooled
    records: the single net's accuracy split by tournament type
    (micro vs macro), pooled and per domain. In the two-net system
    these are two different nets; here they are the SAME net on two
    tournament types, so the split measures whether one net does
    better on macro than the two-net macro net did."""
    out = {}
    for domain in ("math", "code", "calculus", "physics"):
        rs = [r for r in ser_records if r["domain"] == domain]
        micro = [r["micro_accuracy"] for r in rs
                 if r["micro_accuracy"] is not None]
        macro = [r["macro_accuracy"] for r in rs
                 if r["macro_accuracy"] is not None]
        out[domain] = {
            "micro": (round(sum(micro) / len(micro), 4)
                      if micro else None),
            "n_micro": len(micro),
            "macro": (round(sum(macro) / len(macro), 4)
                      if macro else None),
            "n_macro": len(macro),
        }
    micro_all = [r["micro_accuracy"] for r in ser_records
                 if r["micro_accuracy"] is not None]
    macro_all = [r["macro_accuracy"] for r in ser_records
                 if r["macro_accuracy"] is not None]
    out["pooled"] = {
        "micro": (round(sum(micro_all) / len(micro_all), 4)
                  if micro_all else None),
        "n_micro": len(micro_all),
        "macro": (round(sum(macro_all) / len(macro_all), 4)
                  if macro_all else None),
        "n_macro": len(macro_all),
    }
    return out
