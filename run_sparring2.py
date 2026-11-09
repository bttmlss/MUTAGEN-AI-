#!/usr/bin/env python3
"""Mutagen: Sparring ROUND 2 -- head-swap crossover + length cap.

Authorized 2026-11-04 (user tapped "Build it, seed with both S4
winners"). This run implements Gemini's fix for Sparring run 1's
0-of-8 crossed result (Gemini credited by name: Gemini proposed
prefix/head crossover + soft length cap ~24 ops targeting
crossed=True), with Adrian's seed choice (both S4 winners, so the
lines start ALREADY DIVERGED).

WHAT CHANGES vs Sparring run 1 (everything else carries over):
1. HEAD-SWAP CROSSOVER (the fix). New operator head_swap(base_seq,
   donor_seq) = donor_seq[:3] + base_seq[3:] (the rival's opening 3
   operations + the home line's remainder). This REPLACES old
   crossover for CROSS-BRED variants only. Non-cross-bred variants
   keep the existing operators (point edits, old crossover with
   donor D0, macro inserts). MID-SLICE crossover is NOT
   implemented: the diagnosis is head-specific (run-1 foreign
   failures were all 0-step stalls -- the trace never started), so
   the operator is head-specific. Stated so Adrian can correct it.
2. CROSS-BREEDING AT 25% FROM ROUND 1 (adapted from run 1's "after
   Round 1 divergence" rule -- the lines start already diverged, so
   a rival head exists to swap in immediately). Every round's micro
   batch (k=12) has 3 head-swap cross-bred variants: head_swap(own
   base, rival's most recent macro winner). Round 1 donor = rival's
   SEED; later rounds donor = rival's previous-round winner. Macro
   mutation is unchanged (mutates the line's own survivors);
   cross-breeding is micro-only, as in run 1.
   DETERMINISM NOTE (reported honestly, not hidden): head_swap is
   deterministic given (base, donor), so the 3 planned head-swap
   slots collapse to 1 DISTINCT variant per batch (dedupe); top-ups
   fill the batch to 12. Head-swap representation is therefore 1/12
   per batch, not 3/12. The report states this plainly.
3. LENGTH CAP ~24 OPS. "Soft" was undefined, so semantics are
   RESOLVED here explicitly: the cap applies to CROSSOVER
   OFFSPRING ONLY -- old-crossover children AND head-swap children,
   wherever the crossover operator fires (micro standard variants,
   micro head-swap variants, AND macro mutate crossover children,
   via macro_run's mutate_fn injection; macro_run itself and
   trials.py are untouched). A crossover child longer than 24 ops
   is truncated to its FIRST 24 ops (head preserved, tail cut --
   the head is the point of this experiment, the tail is where
   concatenation growth lives). Seeds are EXEMPT (starting points,
   not generated variants). Point-edit variants (length-preserving)
   and macro inserts (+1) are NOT capped. EVERY truncation is
   logged (count per round per line, split micro-standard /
   micro-headswap / micro-topup / macro). CONSEQUENCE, STATED
   PLAINLY: Line B's seed is 34 ops, so B's head-swap children
   truncate to 24 from Round 1, while its point-edit variants keep
   full length; Line A's seed is exactly 24, so its head-swap
   children do not truncate. KNOWN EDGE: macro loop-back fresh
   batches (if any fire) use uncapped generate_batch inside
   trials.macro_run; the report says whether loop-back fired.
4. HORIZON: 4 rounds total, HARD ROUND 3 CHECKPOINT logged before
   Round 4 runs (checkpoint artifacts with ONLY Rounds 1-3 data).
   The checkpoint is a durable log, not a stop.

WHAT CARRIES OVER UNCHANGED from run 1: yardstick forward + alive;
macro winner picked by most forward (most distinct states, then
most changing steps, then earliest); NO exams, NO training pool, NO
rivalry ledger, no fines, no got-beat, no interest; bounty
count-only on a SEPARATE run-2 ledger (not merged into run 1's 157
or the prior 142 -- run-2 totals are reported on their own, prior
totals as context only); probe separation (selection on primary
probe E0; spares E1/E2 strictly read-only cross-test on each
round's winners; cross-test states NEVER enter the primary bank);
frozen per-round bank snapshot (both lines vs the same frozen
B_{t-1} / W_{t-1}, merged after into de-duplicated unions);
cross-test log per winner (home E0 forward, foreign E1 forward,
foreign E2 forward, alive on all, crossed = home AND both foreign
AND alive); micro k=12 max attempts 3, macro k=8 max attempts 2;
fresh seeds per round per line, recorded; stop on stall/dead-end.

BANKS: primary banks seeded from SOLO history exactly as in run 1
(B_0 = 625 states, W_0 = 75 states, asserted in code) so run-2
novelty counts are directly comparable to run 1's. ADDITIONALLY,
cumulative-new vs run 1's final banks (|B| 1388, |W| 197) is
reported, so true-newness across both runs is visible. Run-1 final
banks are rebuilt from files (solo files + run-1 selection traces,
cross-test traces EXCLUDED) and asserted (1388 / 197).

No jackpot or snack-money declaration is made here; that judgment
is Adrian's. Always writes results, even on failure.
"""

import json
import os
import random
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import test_variant
from ledger import ProgressRecord
from mutation import (DONOR_D0, MutationFunction, crossover,
                      macro_insert, point_edit, seed_probe_clones)
from trials import macro_run, micro_run

DEMO_RESULTS = os.path.join(HERE, "demo_results.json")
CONT_RESULTS = os.path.join(HERE, "continuation_results.json")
CONT2_RESULTS = os.path.join(HERE, "continuation2_results.json")
SPARRING_RESULTS = os.path.join(HERE, "sparring_results.json")
RESULTS = os.path.join(HERE, "sparring2_results.json")
REPORT = os.path.join(HERE, "sparring2_report.md")
CHECKPOINT_JSON = os.path.join(HERE, "sparring2_checkpoint.json")
CHECKPOINT_MD = os.path.join(HERE, "sparring2_checkpoint.md")
CROSS_LOG = os.path.join(HERE, "sparring2_cross_test_log.json")
DONE = os.path.join(HERE, "SPARRING2_DONE")

EXPECTED_SEED_A = "M0~v7~m1~v11~m1~v5~m1~v9~m1~v1~m1~v10~m1~v0~m1~v1~m1~v2~m1~v7~m1~v1~m1"
EXPECTED_SEED_B = "M0~v7~m1~v11~m1~v5~m1~v9~m1~v1~m1~v10~m1~v0~m1~v2~m1~v0~m1~x2~m1~v5~m1"
EXPECTED_SEED_A_LEN = 24
EXPECTED_SEED_B_LEN = 34
EXPECTED_SEED_A_HEAD = ("FACTOR", "FACTOR", "EXPAND_POW")
EXPECTED_SEED_B_HEAD = ("DISTRIBUTE", "EXPAND_POW", "MACRO2")
EXPECTED_B0 = 625
EXPECTED_W0 = 75
EXPECTED_R1B = 1388
EXPECTED_R1W = 197
PRIOR_COMBINED_BOUNTY = 142  # context only; run-2 ledger is separate
RUN1_BOUNTY = 157  # context only; run-2 ledger is separate

MICRO_K = 12
MICRO_MAX_ATTEMPTS = 3
MACRO_K = 8
MACRO_MAX_ATTEMPTS = 2
CAP_OPS = 24
# (round_no, seed_A, seed_B). Fresh seeds per round per line.
ROUND_SEEDS = [(1, 8101, 8201), (2, 8102, 8202),
               (3, 8103, 8203), (4, 8104, 8204)]
CROSS_BREED_FRACTION = 0.25  # 3 of 12 micro variants, every round


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _kill_count(attempts):
    """Kills visible in exposed attempt tests. Macro loop-back batches
    expose survivors only (no test lists); a loop-back survivor passed,
    hence was not killed, so exposed counts are a floor, not a total."""
    n = 0
    for att in attempts:
        for t in att.get("tests", []):
            if t.get("kill"):
                n += 1
    return n


def _winner_test(macro_rec, winner_label):
    """The macro test record for the winner (last match wins)."""
    found = None
    for att in macro_rec["attempts"]:
        for t in att.get("tests", []):
            if t.get("variant") == winner_label:
                found = t
    return found


def _all_trace_states(files):
    """Union of every state in every 'trace' list in the given files."""
    states = set()
    for path in files:
        with open(path) as f:
            doc = json.load(f)

        def walk(obj):
            if isinstance(obj, dict):
                if "trace" in obj and isinstance(obj["trace"], list):
                    states.update(obj["trace"])
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)

        walk(doc)
    return states


def _winner_path_states(files):
    """Union of C1-C6 macro winner traces from continuation files."""
    states = set()
    for path in files:
        with open(path) as f:
            doc = json.load(f)
        for r in doc["rounds"]:
            mc = r.get("macro")
            if not mc:
                continue
            t = _winner_test(mc["record"], mc["winner"])
            if t is not None:
                states.update(t["trace"])
    return states


def _round_trace_states(line_doc):
    """Union of distinct states in a line-round's SELECTION traces
    (micro attempts + macro attempts, probe E0 only). Macro loop-back
    batches expose survivors only (no test lists) and are excluded."""
    states = set()
    m = line_doc["micro"]
    for att in m["record"]["attempts"]:
        for t in att.get("tests", []):
            states.update(t["trace"])
    mc = line_doc.get("macro")
    if mc:
        for att in mc["record"]["attempts"]:
            for t in att.get("tests", []):
                states.update(t["trace"])
    return states


def _sparring1_banks():
    """Rebuild run-1 final banks from files (selection traces only;
    cross-test traces EXCLUDED) and assert 1388 / 197."""
    b0 = _all_trace_states([DEMO_RESULTS, CONT_RESULTS, CONT2_RESULTS])
    w0 = _winner_path_states([CONT_RESULTS, CONT2_RESULTS])
    assert len(b0) == EXPECTED_B0, f"B0 mismatch: {len(b0)}"
    assert len(w0) == EXPECTED_W0, f"W0 mismatch: {len(w0)}"
    with open(SPARRING_RESULTS) as f:
        sp1 = json.load(f)
    sel = set()
    win = set(w0)
    for r in sp1["rounds"]:
        for ln in ("A", "B"):
            ld = r["lines"][ln]
            if ld.get("status") == "inactive_stopped":
                continue
            sel |= _round_trace_states(ld)
            if "macro" in ld and ld["macro"].get("winner"):
                t = _winner_test(ld["macro"]["record"],
                                 ld["macro"]["winner"])
                if t is not None:
                    win |= set(t["trace"])
    r1b = b0 | sel
    assert len(r1b) == EXPECTED_R1B, f"R1B mismatch: {len(r1b)}"
    assert len(win) == EXPECTED_R1W, f"R1W mismatch: {len(win)}"
    return b0, w0, r1b, win


# ---------------------------------------------------------------- head-swap + cap
# The fix. head_swap is deterministic given (base, donor): the 3
# planned head-swap slots per batch therefore collapse to 1 DISTINCT
# variant after dedupe; top-ups fill the batch. Reported, not hidden.


def head_swap(base_seq, donor_seq):
    """Rival's opening 3 operations + home line's remainder."""
    return tuple(donor_seq[:3]) + tuple(base_seq[3:])


def _cap_child(raw, counter):
    """Truncate a crossover child to its first CAP_OPS ops. Returns
    (child, was_truncated). Counter counts ACCEPTED truncations only
    when the caller increments it after the dedupe check passes."""
    if len(raw) > CAP_OPS:
        return tuple(raw[:CAP_OPS]), True
    return tuple(raw), False


def generate_batch_capped(base_seq, donor_seq, rng, k, base_label,
                          counter):
    """Mirrors mutation.generate_batch exactly (same probabilities,
    same retry logic, same ~v{i} labels), except crossover children
    longer than CAP_OPS are truncated to their first CAP_OPS ops.
    counter[0] counts ACCEPTED truncated variants."""
    variants = []
    seen = {tuple(base_seq)}
    for i in range(k):
        cand = None
        was_trunc = False
        for _ in range(4):
            r = rng.random()
            if r < 0.55:
                cand = point_edit(base_seq, rng)
                was_trunc = False
            elif r < 0.85:
                cand, was_trunc = _cap_child(
                    crossover(base_seq, donor_seq, rng), counter)
            else:
                cand = macro_insert(base_seq, rng)
                was_trunc = False
            if cand not in seen:
                break
        if cand is None or cand in seen:
            continue
        seen.add(cand)
        if was_trunc:
            counter[0] += 1
        variants.append(MutationFunction(seq=cand, label=f"{base_label}~v{i}",
                                         parent=base_label))
    return variants


def make_capped_mutate(counter):
    """Replicates mutation.mutate's 60/40 mix, except crossover
    children longer than CAP_OPS are truncated to their first
    CAP_OPS ops. counter[0] counts every truncated macro child
    (macro has no dedupe; every mutated champion is tested)."""

    def capped_mutate(seq, donor_seq, rng):
        r = rng.random()
        if r < 0.60:
            return point_edit(seq, rng)
        child, was_trunc = _cap_child(crossover(seq, donor_seq, rng),
                                      counter)
        if was_trunc:
            counter[0] += 1
        return child

    return capped_mutate


def make_sparring2_batch_fn(rival_seq, trunc):
    """Micro batch with 25% head-swap cross-breeding, EVERY round:
    (k - k//4) standard capped variants (donor D0, ~v labels) +
    k//4 head-swap variants (~h labels, donor = rival's most recent
    macro winner, Round 1 = rival's seed) + top-ups (~t labels) only
    if dedupe drops the batch below k. trunc is a dict of counters
    (keys: micro_std, micro_headswap, micro_topup) filled in place.
    Same call signature as generate_batch so micro_run can use it."""

    def batch_fn(base_seq, donor_seq, rng, k, base_label):
        n_cross = k // 4
        n_std = k - n_cross
        ctr_std = [0]
        batch = generate_batch_capped(base_seq, donor_seq, rng, n_std,
                                      base_label, ctr_std)
        trunc["micro_std"] += ctr_std[0]
        seen = {tuple(base_seq)} | {tuple(v.seq) for v in batch}
        # Head-swap part: deterministic, so the n_cross slots collapse
        # to at most 1 distinct variant; each slot is still attempted.
        ctr_h = [0]
        headswap_in_batch = 0
        for j in range(n_cross):
            raw = head_swap(base_seq, rival_seq)
            cand, was_trunc = _cap_child(raw, ctr_h)
            if cand in seen:
                continue
            seen.add(cand)
            if was_trunc:
                ctr_h[0] += 1
            label = f"{base_label}~h{j}"
            batch.append(MutationFunction(seq=cand, label=label,
                                          parent=base_label))
            headswap_in_batch += 1
        trunc["micro_headswap"] += ctr_h[0]
        # Top-ups only if dedupe dropped the batch below k.
        ctr_top = [0]
        t_idx = 0
        while len(batch) < k:
            cand = None
            was_trunc = False
            for _ in range(4):
                r = rng.random()
                if r < 0.55:
                    cand = point_edit(base_seq, rng)
                    was_trunc = False
                elif r < 0.85:
                    cand, was_trunc = _cap_child(
                        crossover(base_seq, donor_seq, rng), ctr_top)
                else:
                    cand = macro_insert(base_seq, rng)
                    was_trunc = False
                if cand not in seen:
                    break
            if cand is None or cand in seen:
                break  # cannot fill further; report short batch honestly
            seen.add(cand)
            if was_trunc:
                ctr_top[0] += 1
            label = f"{base_label}~t{t_idx}"
            t_idx += 1
            batch.append(MutationFunction(seq=cand, label=label,
                                          parent=base_label))
        trunc["micro_topup"] += ctr_top[0]
        batch_fn.last_headswap_in_batch = headswap_in_batch
        batch_fn.last_batch_size = len(batch)
        return batch

    batch_fn.last_headswap_in_batch = 0
    batch_fn.last_batch_size = 0
    return batch_fn


def _cross_test_seeds(round_no, line):
    """Deterministic, recorded test seeds for the cross-test step."""
    base = 920000 + round_no * 100 + (0 if line == "A" else 50)
    return {"E0": base, "E1": base + 1, "E2": base + 2}


def cross_test_winner(winner_label, winner_seq, probes, round_no, line):
    """Read-only cross-test of one round winner on all three probes.
    Returns the log entry (traces included). NEVER touches the
    progress record and NEVER enters the novelty bank."""
    seeds = _cross_test_seeds(round_no, line)
    variant = MutationFunction(seq=tuple(winner_seq), label=winner_label)
    per_probe = {}
    for pname in ("E0", "E1", "E2"):
        t = test_variant(variant, probes[pname], seeds[pname])
        per_probe[pname] = {
            "forward": bool(t["forward"]),
            "kill": bool(t["kill"]),
            "alive": not bool(t["kill"]),
            "distinct": t["distinct"],
            "changing_steps": t["changing_steps"],
            "complex": bool(t["complex"]),
            "test_seed": seeds[pname],
            "trace": list(t["trace"]),
        }
    home = per_probe["E0"]
    alive_all = all(per_probe[p]["alive"] for p in ("E0", "E1", "E2"))
    crossed = bool(home["forward"] and per_probe["E1"]["forward"]
                   and per_probe["E2"]["forward"] and alive_all)
    return {
        "round": f"S{round_no}",
        "line": line,
        "winner": winner_label,
        "winner_seq": list(winner_seq),
        "home_forward": home["forward"],
        "foreign_E1_forward": per_probe["E1"]["forward"],
        "foreign_E2_forward": per_probe["E2"]["forward"],
        "alive_all": alive_all,
        "crossed": crossed,
        "per_probe": per_probe,
    }


def run_line_round(line, base_variant, seed, rival_seq, round_no, record,
                   probes, seed_head):
    """One line's full micro -> macro round. rival_seq is the rival's
    most recent macro winner seq (Round 1: the rival's SEED -- the
    lines start already diverged, so a rival head exists immediately).
    Returns (line_doc, winner_variant_or_None)."""
    rng = random.Random(seed)
    trunc = {"micro_std": 0, "micro_headswap": 0, "micro_topup": 0,
             "macro": 0}
    batch_fn = make_sparring2_batch_fn(rival_seq, trunc)
    macro_ctr = [0]
    mutate_fn = make_capped_mutate(macro_ctr)
    cross_info = {"cross_bred_planned": MICRO_K // 4,
                  "donor": "rival most recent macro winner "
                           "(Round 1: rival seed)",
                  "headswap_in_batch": None,
                  "batch_size": None}
    micro_rec, survivors = micro_run(
        base_variant, probes["E0"], rng, record, k=MICRO_K,
        max_attempts=MICRO_MAX_ATTEMPTS, donor_seq=DONOR_D0,
        stage=f"r2s{round_no}_{line}_micro", batch_fn=batch_fn)
    micro_kills = _kill_count(micro_rec["attempts"])
    if micro_rec["attempts"]:
        cross_info["headswap_in_batch"] = batch_fn.last_headswap_in_batch
        cross_info["batch_size"] = batch_fn.last_batch_size
    headswap_survivors = sum(1 for s in micro_rec["survivors"]
                             if "~h" in s)
    line_doc = {
        "line": line,
        "seed": seed,
        "base": base_variant.label,
        "base_seq": list(base_variant.seq),
        "base_head": list(base_variant.seq[:3]),
        "cross_breeding": cross_info,
        "micro": {
            "attempts": len(micro_rec["attempts"]),
            "survivors": micro_rec["survivors"],
            "survivor_count": len(micro_rec["survivors"]),
            "headswap_survivors": headswap_survivors,
            "bounty_count": micro_rec["bounty_count"],
            "kills": micro_kills,
            "stalled": micro_rec["stalled"],
            "fails": micro_rec["fails"],
            "record": micro_rec,
        },
    }
    if micro_rec["stalled"]:
        line_doc["status"] = "stalled_micro"
        line_doc["truncations"] = trunc
        line_doc["truncations"]["macro"] = macro_ctr[0]
        return line_doc, None
    macro_rec, winner = macro_run(
        survivors, base_variant, probes["E0"], rng, record, k=MACRO_K,
        max_attempts=MACRO_MAX_ATTEMPTS,
        stage=f"r2s{round_no}_{line}_macro", mutate_fn=mutate_fn)
    macro_kills = _kill_count(macro_rec["attempts"])
    trunc["macro"] = macro_ctr[0]
    line_doc["truncations"] = trunc
    line_doc["macro"] = {
        "attempts": len(macro_rec["attempts"]),
        "winner": macro_rec["winner"],
        "winner_seq": macro_rec["winner_seq"],
        "bounty_count": macro_rec["bounty_count"],
        "kills": macro_kills,
        "stalled": macro_rec["stalled"],
        "fails": macro_rec["fails"],
        "key_link_equal": macro_rec["key_link"]["equal"],
        "loopback_fired": any("loop_back_batch" in att
                              for att in macro_rec["attempts"]),
        "record": macro_rec,
    }
    if winner is None:
        line_doc["status"] = "stalled_macro"
        return line_doc, None
    winner_head = list(winner.seq[:3])
    line_doc["winner"] = winner.label
    line_doc["winner_seq"] = list(winner.seq)
    line_doc["winner_head"] = winner_head
    line_doc["head_changed_vs_seed"] = winner_head != list(seed_head)
    line_doc["winner_descends_headswap"] = "~h" in winner.label
    line_doc["next_base"] = winner.label
    line_doc["status"] = "ok"
    return line_doc, winner


def _novelty_credit(states, frozen):
    """(count, rate) of distinct states in `states` not in `frozen`."""
    new = states - frozen
    count = len(new)
    rate = (count / len(states) * 100) if states else None
    return count, rate


def _round_bounty(line_doc):
    total = line_doc.get("micro", {}).get("bounty_count", 0)
    total += line_doc.get("macro", {}).get("bounty_count", 0)
    return total


def build_doc(rounds, records, status, stop_reason, bank_sizes,
              raw_unions, r1_cum):
    bounty = {ln: records[ln].total_bounty() for ln in ("A", "B")}
    return {
        "module": "Mutagen: Sparring Round 2 (head-swap + cap)",
        "starting_bases": {
            "A": EXPECTED_SEED_A,
            "B": EXPECTED_SEED_B,
        },
        "starting_base_note": (
            "Lines start ALREADY DIVERGED (both S4 winners), not from "
            "a shared champion. A seed 24 ops, head "
            "FACTOR/FACTOR/EXPAND_POW; B seed 34 ops, head "
            "DISTRIBUTE/EXPAND_POW/MACRO2."),
        "prior_combined_bounty_total": PRIOR_COMBINED_BOUNTY,
        "prior_combined_bounty_note": (
            "Context only (demo 24 + C1-C3 55 + C4-C6 63). The "
            "run-2 ledger below is separate; it is NOT merged into "
            "the prior total or into run 1's 157."),
        "run1_bounty_total_context": RUN1_BOUNTY,
        "seed_banks": {
            "B0_size": EXPECTED_B0,
            "B0_sources": ["demo_results.json",
                           "continuation_results.json",
                           "continuation2_results.json"],
            "W0_size": EXPECTED_W0,
            "W0_sources": ["continuation_results.json (C1-C3 winners)",
                           "continuation2_results.json (C4-C6 winners)"],
            "R1B_size": EXPECTED_R1B,
            "R1W_size": EXPECTED_R1W,
            "resolution": (
                "B_0 seeded from solo history (625 states); W_0 "
                "seeded from C1-C6 winner traces (75 states). "
                "Cumulative-new vs run 1's final banks (1388/197) "
                "is reported alongside, so true-newness across both "
                "runs is visible. Raw run-2-only unions are also "
                "reported."),
        },
        "rounds": rounds,
        "rounds_completed": sum(1 for r in rounds
                                if r["lines"]["A"].get("winner")
                                or r["lines"]["B"].get("winner")),
        "per_line_bounty": bounty,
        "sparring2_bounty_total": bounty["A"] + bounty["B"],
        "bank_sizes": bank_sizes,
        "raw_unions": raw_unions,
        "r1_cumulative": r1_cum,
        "parameters": {
            "micro_k": MICRO_K,
            "micro_max_attempts": MICRO_MAX_ATTEMPTS,
            "macro_k": MACRO_K,
            "macro_max_attempts": MACRO_MAX_ATTEMPTS,
            "donor": list(DONOR_D0),
            "primary_probe": "E0",
            "cross_test_probes": ["E1", "E2"],
            "cross_breed_fraction": CROSS_BREED_FRACTION,
            "cross_breed_rounds": "every round (lines start diverged)",
            "cross_breed_scope": "MICRO-ONLY (macro mutation unchanged)",
            "head_swap": "donor_seq[:3] + base_seq[3:]",
            "mid_slice_implemented": False,
            "length_cap_ops": CAP_OPS,
            "length_cap_scope": (
                "Crossover offspring ONLY (micro standard, micro "
                "head-swap, macro mutate). Seeds exempt; point "
                "edits and macro inserts NOT capped. Macro "
                "loop-back fresh batches (if fired) use uncapped "
                "generate_batch inside trials.macro_run."),
            "seeds": {f"S{n}": {"A": sa, "B": sb}
                      for n, sa, sb in ROUND_SEEDS},
        },
        "resolutions": {
            "seeded_banks": (
                "B_0 seeded from solo history (625 states); W_0 "
                "seeded from C1-C6 winner traces (75 states). "
                "Cumulative-new vs run 1's final banks (1388/197) "
                "reported alongside. Raw run-2-only unions reported "
                "alongside."),
            "micro_only_cross_breeding": (
                "Cross-breeding (head-swap) applies ONLY to the "
                "micro batch. Macro mutation is unchanged and "
                "mutates the line's own survivors."),
            "cap_scope": (
                "Cap applies to every crossover child (micro "
                "standard, micro head-swap, macro mutate), "
                "truncated to its first 24 ops. Point edits and "
                "macro inserts are not capped; seeds are exempt."),
            "head_swap_determinism": (
                "head_swap is deterministic given (base, donor), so "
                "the 3 planned head-swap slots per batch collapse "
                "to 1 distinct variant after dedupe; top-ups fill "
                "the batch to 12. Head-swap representation is 1/12 "
                "per batch, not 3/12."),
            "mid_slice_not_implemented": (
                "Gemini proposed 'head-swap or mid-slice'; only "
                "head-swap is implemented because the diagnosis is "
                "head-specific (run-1 foreign failures were all "
                "0-step stalls)."),
        },
        "status": status,
        "stop_reason": stop_reason,
    }


def _write_checkpoint(rounds, records, bank_sizes, raw_unions,
                      cross_entries, r1_cum):
    """Checkpoint artifacts containing ONLY Rounds 1-3. Written
    before Round 4 runs."""
    ck_rounds = [r for r in rounds if r["round"] in ("S1", "S2", "S3")]
    assert len(ck_rounds) == 3, "checkpoint needs exactly rounds S1-S3"
    assert all(r["round"] != "S4" for r in ck_rounds)
    bounty = {ln: 0 for ln in ("A", "B")}
    for r in ck_rounds:
        for ln in ("A", "B"):
            bounty[ln] += _round_bounty(r["lines"][ln])
    ck = {
        "module": "Mutagen: Sparring Round 2 -- ROUND 3 CHECKPOINT",
        "checkpoint_scope": "Rounds S1-S3 ONLY. No Round 4 data.",
        "rounds": ck_rounds,
        "per_line_bounty_checkpoint": bounty,
        "sparring2_bounty_checkpoint": bounty["A"] + bounty["B"],
        "bank_sizes_checkpoint": bank_sizes,
        "raw_unions_checkpoint": raw_unions,
        "r1_cumulative_checkpoint": r1_cum,
        "cross_test_checkpoint": cross_entries,
        "evaluation_budget_note": (
            "3 rounds x 2 lines = 6 macro passes, matching C1-C6's "
            "and Sparring run 1's checkpoint evaluation budget."),
    }
    atomic_json(CHECKPOINT_JSON, ck)
    _write_checkpoint_md(ck)
    return ck


def _fmt_rate(rate):
    return "n/a" if rate is None else f"{rate:.2f}%"


def _head_line(ld):
    if ld.get("status") != "ok":
        return "head: n/a (line not ok)"
    return (f"winner_head={ld['winner_head']} "
            f"changed_vs_seed={ld['head_changed_vs_seed']} "
            f"descends_headswap={ld['winner_descends_headswap']}")


def _trunc_line(ld):
    t = ld.get("truncations", {})
    return (f"truncations micro_std={t.get('micro_std')} "
            f"micro_headswap={t.get('micro_headswap')} "
            f"micro_topup={t.get('micro_topup')} "
            f"macro={t.get('macro')}")


def _write_checkpoint_md(ck):
    lines = ["# Mutagen: Sparring Round 2 -- Round 3 checkpoint "
             "(S1-S3 ONLY)",
             "",
             "No Round 4 data is in this file.",
             ""]
    for r in ck["rounds"]:
        lines.append(f"## Round {r['round']}")
        for ln in ("A", "B"):
            ld = r["lines"][ln]
            if ld.get("status") == "inactive_stopped":
                lines.append(f"Line {ln}: INACTIVE (stopped earlier)")
                continue
            m = ld["micro"]
            lines.append(
                f"Line {ln}: base={ld['base']} seed={ld['seed']} "
                f"micro attempts={m['attempts']} "
                f"survivors={m['survivor_count']} "
                f"headswap_survivors={m.get('headswap_survivors')} "
                f"bounty={m['bounty_count']} kills={m['kills']} "
                f"stalled={m['stalled']}")
            if "macro" in ld:
                mc = ld["macro"]
                lines.append(
                    f"  macro attempts={mc['attempts']} "
                    f"winner={mc['winner']} bounty={mc['bounty_count']} "
                    f"kills={mc['kills']} stalled={mc['stalled']} "
                    f"key_link_equal={mc['key_link_equal']}")
            lines.append(f"  {_head_line(ld)}")
            lines.append(f"  {_trunc_line(ld)}")
            nov = r["novelty"]["per_line"][ln]
            lines.append(
                f"  novelty vs frozen bank: count={nov['count']} "
                f"rate={_fmt_rate(nov['rate'])} "
                f"(distinct trace states={nov['distinct']}); "
                f"winner-path: count={nov['winner_count']} "
                f"rate={_fmt_rate(nov['winner_rate'])}")
        u = r["novelty"]["union"]
        lines.append(
            f"Union after round: |B|={u['B_size']} "
            f"round-new={u['B_round_new']} cumulative-new-vs-625="
            f"{u['B_cum_new']} cumulative-new-vs-R1B-1388="
            f"{u['R1B_cum_new']} raw-run2-union={u['raw_all_size']}; "
            f"|W|={u['W_size']} round-new={u['W_round_new']} "
            f"cumulative-new-vs-75={u['W_cum_new']} "
            f"cumulative-new-vs-R1W-197={u['R1W_cum_new']} "
            f"raw-winner-union={u['raw_win_size']}")
        for ce in r["cross_test"]:
            lines.append(
                f"Cross-test line {ce['line']} winner={ce['winner']}: "
                f"home={ce['home_forward']} E1={ce['foreign_E1_forward']} "
                f"E2={ce['foreign_E2_forward']} alive_all="
                f"{ce['alive_all']} crossed={ce['crossed']}")
        lines.append("")
    lines.append(f"Checkpoint bounty: A={ck['per_line_bounty_checkpoint']['A']} "
                 f"B={ck['per_line_bounty_checkpoint']['B']} "
                 f"total={ck['sparring2_bounty_checkpoint']}")
    lines.append(f"Checkpoint banks: {ck['bank_sizes_checkpoint']}")
    lines.append(f"Checkpoint raw unions: {ck['raw_unions_checkpoint']}")
    lines.append(f"Checkpoint R1 cumulative: {ck['r1_cumulative_checkpoint']}")
    with open(CHECKPOINT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    # --- seed banks (asserted: 625 / 75) + run-1 banks (1388 / 197) ---
    b0, w0, r1b, r1w = _sparring1_banks()
    print(f"Seed banks: |B0|={len(b0)} (expect {EXPECTED_B0}), "
          f"|W0|={len(w0)} (expect {EXPECTED_W0}), "
          f"|R1B|={len(r1b)} (expect {EXPECTED_R1B}), "
          f"|R1W|={len(r1w)} (expect {EXPECTED_R1W})", flush=True)

    # --- seeds: BOTH S4 winners, verified against run-1 results ---
    with open(SPARRING_RESULTS) as f:
        sp1 = json.load(f)
    s4 = [r for r in sp1["rounds"] if r["round"] == "S4"]
    assert len(s4) == 1, "run-1 S4 round not found"
    s4 = s4[0]
    seed_a_label = s4["lines"]["A"]["macro"]["winner"]
    seed_b_label = s4["lines"]["B"]["macro"]["winner"]
    assert seed_a_label == EXPECTED_SEED_A, \
        f"seed A label mismatch: {seed_a_label!r}"
    assert seed_b_label == EXPECTED_SEED_B, \
        f"seed B label mismatch: {seed_b_label!r}"
    assert sp1["final_bases"]["A"] == EXPECTED_SEED_A
    assert sp1["final_bases"]["B"] == EXPECTED_SEED_B
    seed_a_seq = tuple(s4["lines"]["A"]["macro"]["winner_seq"])
    seed_b_seq = tuple(s4["lines"]["B"]["macro"]["winner_seq"])
    assert len(seed_a_seq) == EXPECTED_SEED_A_LEN, len(seed_a_seq)
    assert len(seed_b_seq) == EXPECTED_SEED_B_LEN, len(seed_b_seq)
    assert tuple(seed_a_seq[:3]) == EXPECTED_SEED_A_HEAD, seed_a_seq[:3]
    assert tuple(seed_b_seq[:3]) == EXPECTED_SEED_B_HEAD, seed_b_seq[:3]
    print(f"Seeds verified: A={seed_a_label} (24 ops, head "
          f"{list(seed_a_seq[:3])}); B={seed_b_label} (34 ops, head "
          f"{list(seed_b_seq[:3])})", flush=True)

    probes = seed_probe_clones()
    print("Primary probe E0 for all selection; E1/E2 cross-test only",
          flush=True)

    bases = {"A": MutationFunction(seq=seed_a_seq, label=seed_a_label),
             "B": MutationFunction(seq=seed_b_seq, label=seed_b_label)}
    seed_heads = {"A": tuple(seed_a_seq[:3]),
                  "B": tuple(seed_b_seq[:3])}
    records = {"A": ProgressRecord(), "B": ProgressRecord()}
    # Round 1 donors are the RIVAL SEEDS (lines start diverged).
    rival_prev = {"A": seed_b_seq, "B": seed_a_seq}
    last_winner_seq = {"A": None, "B": None}
    active = {"A": True, "B": True}
    stop_notes = []

    bank_b = set(b0)
    bank_w = set(w0)
    r1b_cum = set(r1b)
    r1w_cum = set(r1w)
    raw_all = set()
    raw_win = set()

    rounds = []
    cross_entries_all = []
    status = "running"
    stop_reason = None
    checkpoint_written = False

    for round_no, seed_a, seed_b in ROUND_SEEDS:
        print(f"=== Sparring2 round S{round_no} ===", flush=True)
        frozen_b = set(bank_b)
        frozen_w = set(bank_w)
        frozen_r1b = set(r1b_cum)
        frozen_r1w = set(r1w_cum)
        seeds = {"A": seed_a, "B": seed_b}
        line_docs = {}
        winners = {}
        for ln in ("A", "B"):
            if not active[ln]:
                line_docs[ln] = {"line": ln, "status": "inactive_stopped",
                                 "note": "line stopped in an earlier round"}
                continue
            donor = rival_prev[ln]
            doc, winner = run_line_round(
                ln, bases[ln], seeds[ln], donor, round_no, records[ln],
                probes, seed_heads[ln])
            line_docs[ln] = doc
            print(f"  line {ln}: base={doc['base']} seed={seeds[ln]} "
                  f"micro survivors={doc['micro']['survivor_count']} "
                  f"headswap_survivors="
                  f"{doc['micro'].get('headswap_survivors')} "
                  f"micro bounty={doc['micro']['bounty_count']} "
                  f"micro kills={doc['micro']['kills']} "
                  f"micro stalled={doc['micro']['stalled']} "
                  f"trunc={doc.get('truncations')}", flush=True)
            if doc["status"] != "ok":
                active[ln] = False
                stop_notes.append(
                    f"Line {ln} stopped in round S{round_no} "
                    f"(status={doc['status']})")
                print(f"  line {ln} STOPPED: {doc['status']}", flush=True)
                if "macro" in doc:
                    print(f"    macro winner={doc['macro']['winner']} "
                          f"bounty={doc['macro']['bounty_count']} "
                          f"kills={doc['macro']['kills']} "
                          f"stalled={doc['macro']['stalled']}", flush=True)
                continue
            mc = doc["macro"]
            print(f"    macro winner={mc['winner']} "
                  f"head={doc['winner_head']} "
                  f"head_changed={doc['head_changed_vs_seed']} "
                  f"descends_headswap={doc['winner_descends_headswap']} "
                  f"bounty={mc['bounty_count']} kills={mc['kills']} "
                  f"stalled={mc['stalled']} "
                  f"key_link_equal={mc['key_link_equal']}", flush=True)
            winners[ln] = winner
            last_winner_seq[ln] = tuple(winner.seq)

        # --- cross-test (read-only; never enters banks) ---
        round_cross = []
        for ln in ("A", "B"):
            ld = line_docs[ln]
            if ld.get("status") != "ok":
                continue
            ce = cross_test_winner(ld["winner"], ld["winner_seq"],
                                   probes, round_no, ln)
            round_cross.append(ce)
            print(f"  cross-test line {ln} winner={ce['winner']}: "
                  f"home={ce['home_forward']} "
                  f"E1={ce['foreign_E1_forward']} "
                  f"E2={ce['foreign_E2_forward']} "
                  f"alive_all={ce['alive_all']} "
                  f"crossed={ce['crossed']}", flush=True)
        cross_entries_all.extend(round_cross)

        # --- novelty vs frozen snapshots, then merge ---
        per_line = {}
        s_sets = {}
        w_sets = {}
        for ln in ("A", "B"):
            ld = line_docs[ln]
            if ld.get("status") == "inactive_stopped":
                per_line[ln] = {"count": None, "rate": None,
                                "distinct": 0, "winner_count": None,
                                "winner_rate": None,
                                "winner_distinct": 0}
                continue
            s = _round_trace_states(ld)
            s_sets[ln] = s
            count, rate = _novelty_credit(s, frozen_b)
            wdoc = ld.get("winner")
            if wdoc:
                wt = _winner_test(ld["macro"]["record"], wdoc)
                w_states = set(wt["trace"]) if wt else set()
            else:
                w_states = set()
            w_sets[ln] = w_states
            wcount, wrate = _novelty_credit(w_states, frozen_w)
            per_line[ln] = {
                "count": count,
                "rate": rate,
                "distinct": len(s),
                "winner_count": wcount if wdoc else None,
                "winner_rate": wrate if wdoc else None,
                "winner_distinct": len(w_states),
            }
        new_b = set(frozen_b)
        new_w = set(frozen_w)
        new_r1b = set(frozen_r1b)
        new_r1w = set(frozen_r1w)
        for ln in ("A", "B"):
            if ln in s_sets:
                new_b |= s_sets[ln]
                new_r1b |= s_sets[ln]
            if ln in w_sets:
                new_w |= w_sets[ln]
                new_r1w |= w_sets[ln]
        for ln in ("A", "B"):
            if ln in s_sets:
                raw_all |= s_sets[ln]
            if ln in w_sets:
                raw_win |= w_sets[ln]
        union = {
            "B_size": len(new_b),
            "B_round_new": len(new_b) - len(frozen_b),
            "B_cum_new": len(new_b) - EXPECTED_B0,
            "W_size": len(new_w),
            "W_round_new": len(new_w) - len(frozen_w),
            "W_cum_new": len(new_w) - EXPECTED_W0,
            "R1B_cum_new": len(new_r1b) - EXPECTED_R1B,
            "R1W_cum_new": len(new_r1w) - EXPECTED_R1W,
            "R1B_size": len(new_r1b),
            "R1W_size": len(new_r1w),
            "raw_all_size": len(raw_all),
            "raw_win_size": len(raw_win),
        }
        bank_b, bank_w = new_b, new_w
        r1b_cum, r1w_cum = new_r1b, new_r1w
        print(f"  novelty union: |B|={union['B_size']} "
              f"round-new={union['B_round_new']} "
              f"cum-vs-625={union['B_cum_new']} "
              f"cum-vs-R1B-1388={union['R1B_cum_new']} "
              f"|W|={union['W_size']} "
              f"round-new={union['W_round_new']} "
              f"cum-vs-75={union['W_cum_new']} "
              f"cum-vs-R1W-197={union['R1W_cum_new']} "
              f"raw_all={union['raw_all_size']} "
              f"raw_win={union['raw_win_size']}", flush=True)

        round_doc = {
            "round": f"S{round_no}",
            "seeds": seeds,
            "lines": line_docs,
            "novelty": {"per_line": per_line, "union": union},
            "cross_test": round_cross,
            "active_after_round": dict(active),
        }
        rounds.append(round_doc)

        # Loop-back: winners become next bases; rival donors update
        # (frozen at last known winner if a line stalled).
        for ln in ("A", "B"):
            if ln in winners:
                bases[ln] = winners[ln]
        rival_prev = {
            "A": last_winner_seq["B"] if last_winner_seq["B"] else seed_b_seq,
            "B": last_winner_seq["A"] if last_winner_seq["A"] else seed_a_seq,
        }

        # Intermediate write (atomic) every round.
        doc = build_doc(rounds, records, "running", None,
                        {"B_size": len(bank_b), "W_size": len(bank_w)},
                        {"raw_all_size": len(raw_all),
                         "raw_win_size": len(raw_win)},
                        {"R1B_size": len(r1b_cum),
                         "R1W_size": len(r1w_cum)})
        atomic_json(RESULTS, doc)
        atomic_json(CROSS_LOG, cross_entries_all)

        if round_no == 3:
            ck = _write_checkpoint(
                rounds, records,
                {"B_size": len(bank_b), "W_size": len(bank_w)},
                {"raw_all_size": len(raw_all),
                 "raw_win_size": len(raw_win)},
                cross_entries_all,
                {"R1B_size": len(r1b_cum), "R1W_size": len(r1w_cum)})
            checkpoint_written = True
            print("CHECKPOINT WRITTEN (S1-S3 only): "
                  f"{CHECKPOINT_JSON} + {CHECKPOINT_MD}", flush=True)

        if not active["A"] and not active["B"]:
            status = "stopped_stall"
            stop_reason = ("Both lines stopped: " + "; ".join(stop_notes))
            break
    else:
        status = "completed"
        stop_reason = None
    if status == "completed" and stop_notes:
        status = "partial_one_line_stopped"
        stop_reason = "; ".join(stop_notes)

    doc = build_doc(rounds, records, status, stop_reason,
                    {"B_size": len(bank_b), "W_size": len(bank_w)},
                    {"raw_all_size": len(raw_all),
                     "raw_win_size": len(raw_win)},
                    {"R1B_size": len(r1b_cum), "R1W_size": len(r1w_cum)})
    doc["stop_notes"] = stop_notes
    doc["checkpoint_written"] = checkpoint_written
    doc["final_bases"] = {ln: bases[ln].label for ln in ("A", "B")}
    doc["crossed_total"] = sum(1 for ce in cross_entries_all
                               if ce["crossed"])
    doc["cross_test_total"] = len(cross_entries_all)
    atomic_json(RESULTS, doc)
    atomic_json(CROSS_LOG, cross_entries_all)
    _write_report(doc, checkpoint_written)
    with open(DONE, "w") as f:
        f.write(status + "\n")
    print(f"SPARRING2 done status={status} "
          f"sparring2 bounty={doc['sparring2_bounty_total']} "
          f"|B|={len(bank_b)} |W|={len(bank_w)} "
          f"crossed={doc['crossed_total']}/{doc['cross_test_total']}",
          flush=True)
    return 0


def _write_report(doc, checkpoint_written):
    lines = []
    lines.append("# Mutagen: Sparring Round 2 (head-swap + cap) -- "
                 "two-line sparring run (S1-S4)")
    lines.append("")
    lines.append("Fix for run 1's 0-of-8 crossed result (Gemini's "
                 "proposal, credited by name): head-swap crossover + "
                 "soft length cap ~24 ops targeting crossed=True. "
                 "Mid-slice NOT implemented (diagnosis is head-"
                 "specific).")
    lines.append(f"Starting bases (already diverged): "
                 f"A={doc['starting_bases']['A']} "
                 f"B={doc['starting_bases']['B']}")
    lines.append(f"Prior combined bounty (context only, NOT merged): "
                 f"{doc['prior_combined_bounty_total']} "
                 f"(demo 24 + C1-C3 55 + C4-C6 63); run-1 sparring "
                 f"bounty (context only): {doc['run1_bounty_total_context']}")
    lines.append(f"Seed banks: B0={doc['seed_banks']['B0_size']} "
                 f"(all solo trace states), W0="
                 f"{doc['seed_banks']['W0_size']} (C1-C6 winner traces); "
                 f"run-1 final banks R1B={doc['seed_banks']['R1B_size']} "
                 f"R1W={doc['seed_banks']['R1W_size']}")
    lines.append("Resolutions (stated for Adrian to correct):")
    for k, v in doc["resolutions"].items():
        lines.append(f"- {k}: {v}")
    lines.append(f"Parameters: micro k={doc['parameters']['micro_k']} "
                 f"max_attempts={doc['parameters']['micro_max_attempts']}, "
                 f"macro k={doc['parameters']['macro_k']} "
                 f"max_attempts={doc['parameters']['macro_max_attempts']}, "
                 f"donor={doc['parameters']['donor']}, primary probe=E0, "
                 f"cross-test probes=E1/E2, cross-breed share=25% "
                 f"(every round), head_swap=donor[:3]+base[3:], "
                 f"cap={doc['parameters']['length_cap_ops']} ops "
                 f"(crossover offspring only), "
                 f"seeds={doc['parameters']['seeds']}")
    lines.append("")
    for r in doc["rounds"]:
        lines.append(f"## Round {r['round']} "
                     f"(seeds A={r['seeds']['A']} B={r['seeds']['B']})")
        for ln in ("A", "B"):
            ld = r["lines"][ln]
            if ld.get("status") == "inactive_stopped":
                lines.append(f"Line {ln}: INACTIVE (stopped earlier)")
                continue
            m = ld["micro"]
            lines.append(
                f"Line {ln}: base={ld['base']} "
                f"cross_breeding={ld['cross_breeding']} "
                f"micro attempts={m['attempts']} "
                f"survivors={m['survivor_count']} "
                f"headswap_survivors={m.get('headswap_survivors')} "
                f"bounty={m['bounty_count']} kills={m['kills']} "
                f"stalled={m['stalled']}")
            if "macro" in ld:
                mc = ld["macro"]
                lines.append(
                    f"  macro attempts={mc['attempts']} "
                    f"winner={mc['winner']} seq={mc['winner_seq']} "
                    f"bounty={mc['bounty_count']} kills={mc['kills']} "
                    f"stalled={mc['stalled']} "
                    f"key_link_equal={mc['key_link_equal']} "
                    f"loopback_fired={mc['loopback_fired']}")
            lines.append(f"  {_head_line(ld)}")
            lines.append(f"  {_trunc_line(ld)}")
            nov = r["novelty"]["per_line"][ln]
            lines.append(
                f"  novelty vs frozen bank: count={nov['count']} "
                f"rate={_fmt_rate(nov['rate'])} "
                f"(distinct trace states={nov['distinct']}); "
                f"winner-path: count={nov['winner_count']} "
                f"rate={_fmt_rate(nov['winner_rate'])} "
                f"(distinct={nov['winner_distinct']})")
        u = r["novelty"]["union"]
        lines.append(
            f"Union after round: |B|={u['B_size']} "
            f"round-new={u['B_round_new']} cumulative-new-vs-625="
            f"{u['B_cum_new']} cumulative-new-vs-R1B-1388="
            f"{u['R1B_cum_new']} raw-run2-union={u['raw_all_size']}; "
            f"|W|={u['W_size']} round-new={u['W_round_new']} "
            f"cumulative-new-vs-75={u['W_cum_new']} "
            f"cumulative-new-vs-R1W-197={u['R1W_cum_new']} "
            f"raw-winner-union={u['raw_win_size']}")
        for ce in r["cross_test"]:
            lines.append(
                f"Cross-test line {ce['line']} winner={ce['winner']}: "
                f"home(E0)={ce['home_forward']} "
                f"E1={ce['foreign_E1_forward']} "
                f"E2={ce['foreign_E2_forward']} "
                f"alive_all={ce['alive_all']} crossed={ce['crossed']}")
        lines.append("")
    lines.append(f"Rounds with a winner: {doc['rounds_completed']} of 4")
    lines.append(f"Per-line bounty: {doc['per_line_bounty']}")
    lines.append(f"Sparring2 bounty total: {doc['sparring2_bounty_total']}")
    lines.append(f"Crossed: {doc.get('crossed_total')} of "
                 f"{doc.get('cross_test_total')}")
    lines.append(f"Final banks: {doc['bank_sizes']}")
    lines.append(f"Final raw unions: {doc['raw_unions']}")
    lines.append(f"Final R1 cumulative: {doc['r1_cumulative']}")
    lines.append(f"Final bases: {doc['final_bases']}")
    lines.append(f"Status: {doc['status']}")
    if doc["stop_reason"]:
        lines.append(f"Stop reason: {doc['stop_reason']}")
    if doc["stop_notes"]:
        lines.append(f"Stop notes: {doc['stop_notes']}")
    lines.append("")
    lines.append(f"Round 3 checkpoint written: {checkpoint_written} "
                 f"(files: sparring2_checkpoint.json, "
                 f"sparring2_checkpoint.md -- S1-S3 ONLY, verified below)")
    if checkpoint_written:
        with open(CHECKPOINT_JSON) as f:
            ck = json.load(f)
        ck_rounds = [r["round"] for r in ck["rounds"]]
        lines.append(f"Checkpoint verification: rounds in checkpoint file "
                     f"= {ck_rounds} (S4 present: "
                     f"{'S4' in ck_rounds})")
    lines.append("")
    lines.append("No rivalry ledger, no verdict, no jackpot or snack-money "
                 "declaration is made here; bounty is a count only and "
                 "the record is a trajectory, not a judgment. Cross-test "
                 "states never entered the novelty bank.")
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        try:
            with open(DONE, "w") as f:
                f.write("failed\n")
        except Exception:
            pass
        sys.exit(1)
