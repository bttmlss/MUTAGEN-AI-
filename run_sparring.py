#!/usr/bin/env python3
"""Mutagen: Sparring -- two-line sparring module on top of Mutagen.

Authorized 2026-11-03 ("Build it -- name it Mutagen: Sparring"),
adopting Gemini's critique of the sparring design and its four exact
rules (Gemini credited by name for the critique, the name, and the
four rules; the user adopted them as his own go).

Two lines (Line A, Line B), each running the normal micro -> macro
pass from its own champion, for 4 rounds total. Both lines start
from the SAME shared champion: the C6 champion. Same yardstick
throughout, unchanged: forward + alive; macro winner picked by most
forward (most distinct states, then most changing steps, then
earliest). NO exams, NO training pool, NO separate rivalry ledger,
no fines, no got-beat, no interest. Bounty stays count-only. The
yardstick is NOT redefined here. No jackpot or snack-money
declaration is made here; that judgment is Adrian's.

THE FOUR LOCKED RULES (implemented exactly):
1. PROBE SEPARATION. Both lines' Micro AND Macro selection traces
   run on the SAME primary probe used in C1-C6 (probe E0), so both
   lines walk the same state space and can actually collide in the
   novelty bank. The two verified spare clones (E1, E2 -- the
   smoke-generality probes M0 did not kill) are used STRICTLY for
   the read-only Cross-Test step on each round's winners.
   Cross-test states go in a SEPARATE readout log and NEVER enter
   the primary novelty bank.
2. FROZEN PER-ROUND BANK SNAPSHOT. Each round, BOTH lines are
   evaluated against the SAME frozen round-start bank snapshot
   B_{t-1}, so execution order does not penalize the second line.
   After BOTH lines finish the round, discoveries merge into the
   de-duplicated union bank B_t = B_{t-1} union S_A union S_B. The
   same frozen-snapshot + merge rule applies symmetrically to the
   winner-path bank W_t (winners' traces only).
   RESOLUTION (stated so it is checkable -- the adopted prompt left
   B_0 implicit): banks are SEEDED from solo history. B_0 = the
   union of all trace states in demo_results.json +
   continuation_results.json + continuation2_results.json (verified
   625 states; asserted in code). W_0 = the union of C1-C6 macro
   winner traces (verified 75 states; asserted in code). So
   "novel" means never seen by solo OR sparring before, and the
   comparison against the baselines is real, not inflated by
   rediscovery. The raw sparring-only union count (distinct states
   in sparring traces, ignoring the seed) is ALSO reported, so both
   comparisons are visible and nothing is hidden.
3. NOVELTY & CROSS-TEST READOUT (yardstick untouched). Novelty is
   reported as BOTH Count and Rate (% of trace that is new) at two
   levels: (a) PER-LINE CREDIT against frozen B_{t-1} (and W_{t-1}
   for winner paths): count = distinct states in that line's round
   traces (resp. winner trace) not in the frozen snapshot; rate =
   count / distinct states in that line's round traces (resp.
   winner trace) x 100. (b) DE-DUPLICATED UNION TOTAL: round-new =
   |B_t| - |B_{t-1}| (same for W_t); cumulative new vs seed =
   |B_t| - 625 (and |W_t| - 75); plus the raw sparring-only union
   count. Union totals are reported ALONGSIDE the 625 / 75
   baselines, never merged into them. Cross-Test is logged PER
   ROUND PER WINNER: home-probe (E0) forward, foreign-probe
   forward on EACH spare separately (E1, E2), alive on all probes,
   and crossed = home forward AND foreign forward on BOTH spares
   AND alive on all. Winners already passed home during selection;
   the home re-test result is still logged honestly.
4. CROSS-BREED SHARE & HORIZON. Cross-breeding share 25% (1 in 4),
   AFTER Round 1 divergence. Round 1: both lines run solo-style
   with independent fresh seeds (divergence via randomness, NO
   cross-breeding). Rounds 2-4: 25% of each line's MICRO batch is
   cross-bred (3 of 12 variants, micro k=12 unchanged): crossover
   between the line's own champion (base) and the RIVAL's most
   recent macro winner (Round 2 donor = rival's Round 1 winner;
   later rounds donor = rival's previous-round winner -- this is
   what creates one full reciprocal cross-breed loop by Round 3).
   Macro mutation itself is UNCHANGED (it mutates the line's own
   survivors). 4 ROUNDS TOTAL, but a HARD ROUND 3 CHECKPOINT is
   written before Round 4 runs: checkpoint artifacts (checkpoint
   results JSON + checkpoint report) containing ONLY Rounds 1-3
   data -- per-line credit, union totals, cross-test log so far,
   and the comparison against the 625 / 75 baselines. Rationale:
   3 rounds x 2 lines = 6 macro passes, matching C1-C6's evaluation
   budget. The checkpoint is a durable log, not a stop: after
   writing it, Round 4 runs, then the final report. The final
   report confirms the checkpoint files exist and contain only
   Rounds 1-3.

RESOLUTION (stated so it is checkable -- the adopted prompt left
the macro question implicit): cross-breeding is MICRO-ONLY. Macro
mutation is unchanged and mutates the line's own survivors; no
cross-line donor enters macro.

STOP CONDITIONS: a line's round stalls at cap in micro or macro; a
kill pattern that stops a lineage; or a line stops transforming in
general across a round. A stall is a stall, not a dead end, unless
it persists. If one line stops but the other continues, the run
continues single-line and the report says exactly that (it does NOT
silently convert a two-line run into a solo run); the continuing
line's cross-bred variants then use the stalled line's most recent
winner as the frozen donor.

Outputs (NEW files only -- demo, continuation, continuation2
outputs are read-only and never touched): sparring_results.json,
sparring_report.md, sparring_checkpoint.json,
sparring_checkpoint.md, sparring_cross_test_log.json,
SPARRING_DONE marker. Log goes to sparring.log via the launcher's
redirect. Always writes results, even on failure, so a waiter never
hangs.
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
                      generate_batch, macro_insert, point_edit,
                      seed_probe_clones)
from trials import macro_run, micro_run

CONT2_RESULTS = os.path.join(HERE, "continuation2_results.json")
DEMO_RESULTS = os.path.join(HERE, "demo_results.json")
CONT_RESULTS = os.path.join(HERE, "continuation_results.json")
RESULTS = os.path.join(HERE, "sparring_results.json")
REPORT = os.path.join(HERE, "sparring_report.md")
CHECKPOINT_JSON = os.path.join(HERE, "sparring_checkpoint.json")
CHECKPOINT_MD = os.path.join(HERE, "sparring_checkpoint.md")
CROSS_LOG = os.path.join(HERE, "sparring_cross_test_log.json")
DONE = os.path.join(HERE, "SPARRING_DONE")

EXPECTED_BASE = "M0~v7~m1~v11~m1~v5~m1~v9~m1~v1~m1~v10~m1~v0~m1"
EXPECTED_B0 = 625
EXPECTED_W0 = 75
PRIOR_COMBINED_BOUNTY = 142  # context only; sparring ledger is separate

MICRO_K = 12
MICRO_MAX_ATTEMPTS = 3
MACRO_K = 8
MACRO_MAX_ATTEMPTS = 2
# (round_no, seed_A, seed_B). Fresh seeds per round per line.
ROUND_SEEDS = [(1, 7101, 7201), (2, 7102, 7202),
               (3, 7103, 7203), (4, 7104, 7204)]
CROSS_BREED_FRACTION = 0.25  # 3 of 12 micro variants, rounds 2-4 only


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
    """The macro test record for the winner (last match wins, so a
    loop-back second attempt's test is the one used)."""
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
    batches expose survivors only (no test lists) and are excluded;
    the caller records whether a loop-back fired."""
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


def make_sparring_batch_fn(rival_seq):
    """Micro batch with 25% cross-breeding: (k - k//4) standard
    variants (donor D0, as usual) + k//4 crossovers between the
    line's own base and the rival's most recent winner. Cross-bred
    variants are labelled ~x{j}; top-ups (only if dedupe drops the
    batch below k) are labelled ~t{j}. Same call signature as
    generate_batch so micro_run can use it as batch_fn."""

    def batch_fn(base_seq, donor_seq, rng, k, base_label):
        n_cross = k // 4
        n_std = k - n_cross
        batch = list(generate_batch(base_seq, donor_seq, rng, n_std,
                                    base_label))
        seen = {tuple(base_seq)} | {tuple(v.seq) for v in batch}
        used_labels = {v.label for v in batch}
        cross_included = 0
        for j in range(n_cross):
            cand = None
            for _ in range(4):
                cand = crossover(base_seq, rival_seq, rng)
                if cand not in seen:
                    break
            if cand is None or cand in seen:
                continue
            seen.add(cand)
            label = f"{base_label}~x{j}"
            used_labels.add(label)
            batch.append(MutationFunction(seq=cand, label=label,
                                          parent=base_label))
            cross_included += 1
        # Top-up only if dedupe dropped the batch below k.
        t_idx = 0
        while len(batch) < k:
            cand = None
            for _ in range(4):
                r = rng.random()
                if r < 0.55:
                    cand = point_edit(base_seq, rng)
                elif r < 0.85:
                    cand = crossover(base_seq, donor_seq, rng)
                else:
                    cand = macro_insert(base_seq, rng)
                if cand not in seen:
                    break
            if cand is None or cand in seen:
                break  # cannot fill further; report short batch honestly
            seen.add(cand)
            label = f"{base_label}~t{t_idx}"
            t_idx += 1
            used_labels.add(label)
            batch.append(MutationFunction(seq=cand, label=label,
                                          parent=base_label))
        batch_fn.last_cross_included = cross_included
        batch_fn.last_batch_size = len(batch)
        return batch

    batch_fn.last_cross_included = 0
    batch_fn.last_batch_size = 0
    return batch_fn


def _cross_test_seeds(round_no, line):
    """Deterministic, recorded test seeds for the cross-test step."""
    base = 910000 + round_no * 100 + (0 if line == "A" else 50)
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


def run_line_round(line, base_variant, seed, rival_prev_winner_seq,
                   round_no, record, probes):
    """One line's full micro -> macro round. Returns the line doc.
    rival_prev_winner_seq is None in Round 1 (solo-style, no
    cross-breeding) or when the rival has no winner yet."""
    rng = random.Random(seed)
    batch_fn = None
    cross_info = {"cross_bred_planned": 0, "cross_bred_in_batch": 0,
                  "batch_size": None, "donor": None}
    if rival_prev_winner_seq is not None:
        batch_fn = make_sparring_batch_fn(rival_prev_winner_seq)
        cross_info["cross_bred_planned"] = MICRO_K // 4
        cross_info["donor"] = "rival previous-round winner"
    micro_rec, survivors = micro_run(
        base_variant, probes["E0"], rng, record, k=MICRO_K,
        max_attempts=MICRO_MAX_ATTEMPTS, donor_seq=DONOR_D0,
        stage=f"s{round_no}_{line}_micro", batch_fn=batch_fn)
    micro_kills = _kill_count(micro_rec["attempts"])
    if batch_fn is not None and micro_rec["attempts"]:
        cross_info["cross_bred_in_batch"] = batch_fn.last_cross_included
        cross_info["batch_size"] = batch_fn.last_batch_size
    line_doc = {
        "line": line,
        "seed": seed,
        "base": base_variant.label,
        "base_seq": list(base_variant.seq),
        "cross_breeding": cross_info,
        "micro": {
            "attempts": len(micro_rec["attempts"]),
            "survivors": micro_rec["survivors"],
            "survivor_count": len(micro_rec["survivors"]),
            "bounty_count": micro_rec["bounty_count"],
            "kills": micro_kills,
            "stalled": micro_rec["stalled"],
            "fails": micro_rec["fails"],
            "record": micro_rec,
        },
    }
    if micro_rec["stalled"]:
        line_doc["status"] = "stalled_micro"
        return line_doc, None
    macro_rec, winner = macro_run(
        survivors, base_variant, probes["E0"], rng, record, k=MACRO_K,
        max_attempts=MACRO_MAX_ATTEMPTS,
        stage=f"s{round_no}_{line}_macro")
    macro_kills = _kill_count(macro_rec["attempts"])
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
    line_doc["winner"] = winner.label
    line_doc["winner_seq"] = list(winner.seq)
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


def build_doc(rounds, records, prior_total, status, stop_reason,
              bank_sizes, raw_unions):
    bounty = {ln: records[ln].total_bounty() for ln in ("A", "B")}
    return {
        "module": "Mutagen: Sparring",
        "starting_base": EXPECTED_BASE,
        "prior_combined_bounty_total": prior_total,
        "prior_combined_bounty_note": (
            "Context only (demo 24 + C1-C3 55 + C4-C6 63). The "
            "sparring ledger below is separate; it is NOT merged "
            "into the prior total."),
        "seed_banks": {
            "B0_size": EXPECTED_B0,
            "B0_sources": ["demo_results.json",
                           "continuation_results.json",
                           "continuation2_results.json"],
            "W0_size": EXPECTED_W0,
            "W0_sources": ["continuation_results.json (C1-C3 winners)",
                           "continuation2_results.json (C4-C6 winners)"],
            "resolution": (
                "B_0 = union of all trace states in the three solo "
                "run files; W_0 = union of C1-C6 macro winner traces. "
                "Novel means never seen by solo OR sparring before."),
        },
        "rounds": rounds,
        "rounds_completed": sum(1 for r in rounds
                                if r["lines"]["A"].get("winner")
                                or r["lines"]["B"].get("winner")),
        "per_line_bounty": bounty,
        "sparring_bounty_total": bounty["A"] + bounty["B"],
        "bank_sizes": bank_sizes,
        "raw_unions": raw_unions,
        "parameters": {
            "micro_k": MICRO_K,
            "micro_max_attempts": MICRO_MAX_ATTEMPTS,
            "macro_k": MACRO_K,
            "macro_max_attempts": MACRO_MAX_ATTEMPTS,
            "donor": list(DONOR_D0),
            "primary_probe": "E0",
            "cross_test_probes": ["E1", "E2"],
            "cross_breed_fraction": CROSS_BREED_FRACTION,
            "cross_breed_rounds": "rounds 2-4 only (round 1 solo-style)",
            "cross_breed_scope": "MICRO-ONLY (macro mutation unchanged)",
            "seeds": {f"S{n}": {"A": sa, "B": sb}
                      for n, sa, sb in ROUND_SEEDS},
        },
        "resolutions": {
            "seeded_banks": (
                "B_0 seeded from solo history (625 states); W_0 "
                "seeded from C1-C6 winner traces (75 states). Raw "
                "sparring-only unions are reported alongside so "
                "both comparisons are visible."),
            "micro_only_cross_breeding": (
                "Cross-breeding applies ONLY to the micro batch. "
                "Macro mutation is unchanged and mutates the line's "
                "own survivors."),
        },
        "status": status,
        "stop_reason": stop_reason,
    }


def _write_checkpoint(rounds, records, bank_sizes, raw_unions,
                      cross_entries):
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
        "module": "Mutagen: Sparring -- ROUND 3 CHECKPOINT",
        "checkpoint_scope": "Rounds S1-S3 ONLY. No Round 4 data.",
        "rounds": ck_rounds,
        "per_line_bounty_checkpoint": bounty,
        "sparring_bounty_checkpoint": bounty["A"] + bounty["B"],
        "bank_sizes_checkpoint": bank_sizes,
        "raw_unions_checkpoint": raw_unions,
        "cross_test_checkpoint": cross_entries,
        "evaluation_budget_note": (
            "3 rounds x 2 lines = 6 macro passes, matching C1-C6's "
            "evaluation budget."),
    }
    atomic_json(CHECKPOINT_JSON, ck)
    _write_checkpoint_md(ck)
    return ck


def _write_checkpoint_md(ck):
    lines = ["# Mutagen: Sparring -- Round 3 checkpoint (S1-S3 ONLY)",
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
                f"bounty={m['bounty_count']} kills={m['kills']} "
                f"stalled={m['stalled']}")
            if "macro" in ld:
                mc = ld["macro"]
                lines.append(
                    f"  macro attempts={mc['attempts']} "
                    f"winner={mc['winner']} bounty={mc['bounty_count']} "
                    f"kills={mc['kills']} stalled={mc['stalled']} "
                    f"key_link_equal={mc['key_link_equal']}")
            nov = r["novelty"]["per_line"][ln]
            lines.append(
                f"  novelty vs frozen bank: count={nov['count']} "
                f"rate={nov['rate'] if nov['rate'] is None else round(nov['rate'], 2)}% "
                f"(distinct trace states={nov['distinct']}); "
                f"winner-path: count={nov['winner_count']} "
                f"rate={nov['winner_rate'] if nov['winner_rate'] is None else round(nov['winner_rate'], 2)}%")
        u = r["novelty"]["union"]
        lines.append(
            f"Union after round: |B|={u['B_size']} "
            f"round-new={u['B_round_new']} cumulative-new-vs-625="
            f"{u['B_cum_new']} raw-sparring-union={u['raw_all_size']}; "
            f"|W|={u['W_size']} round-new={u['W_round_new']} "
            f"cumulative-new-vs-75={u['W_cum_new']} "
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
                 f"total={ck['sparring_bounty_checkpoint']}")
    lines.append(f"Checkpoint banks: {ck['bank_sizes_checkpoint']}")
    lines.append(f"Checkpoint raw unions: {ck['raw_unions_checkpoint']}")
    with open(CHECKPOINT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    # --- seed banks (asserted: 625 / 75) ---
    b0 = _all_trace_states([DEMO_RESULTS, CONT_RESULTS, CONT2_RESULTS])
    w0 = _winner_path_states([CONT_RESULTS, CONT2_RESULTS])
    print(f"Seed banks: |B0|={len(b0)} (expect {EXPECTED_B0}), "
          f"|W0|={len(w0)} (expect {EXPECTED_W0})", flush=True)
    assert len(b0) == EXPECTED_B0, f"B0 mismatch: {len(b0)}"
    assert len(w0) == EXPECTED_W0, f"W0 mismatch: {len(w0)}"

    with open(CONT2_RESULTS) as f:
        cont2 = json.load(f)
    last = cont2["rounds"][-1]
    assert last["macro"]["winner"] == EXPECTED_BASE, \
        f"unexpected C6 champion: {last['macro']['winner']!r}"
    base_seq = tuple(last["macro"]["winner_seq"])

    probes = seed_probe_clones()
    print(f"Sparring base (both lines): {EXPECTED_BASE} "
          f"seq={list(base_seq)}", flush=True)
    print("Primary probe E0 for all selection; E1/E2 cross-test only",
          flush=True)

    bases = {"A": MutationFunction(seq=base_seq, label=EXPECTED_BASE),
             "B": MutationFunction(seq=base_seq, label=EXPECTED_BASE)}
    records = {"A": ProgressRecord(), "B": ProgressRecord()}
    # rival previous-round winner seq per line (None in round 1)
    rival_prev = {"A": None, "B": None}
    # last known winner seq per line (frozen donor if a line stalls)
    last_winner_seq = {"A": None, "B": None}
    active = {"A": True, "B": True}
    stop_notes = []

    bank_b = set(b0)
    bank_w = set(w0)
    raw_all = set()
    raw_win = set()

    rounds = []
    cross_entries_all = []
    status = "running"
    stop_reason = None
    checkpoint_written = False

    for round_no, seed_a, seed_b in ROUND_SEEDS:
        print(f"=== Sparring round S{round_no} ===", flush=True)
        frozen_b = set(bank_b)
        frozen_w = set(bank_w)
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
                probes)
            line_docs[ln] = doc
            print(f"  line {ln}: base={doc['base']} seed={seeds[ln]} "
                  f"micro survivors={doc['micro']['survivor_count']} "
                  f"micro bounty={doc['micro']['bounty_count']} "
                  f"micro kills={doc['micro']['kills']} "
                  f"micro stalled={doc['micro']['stalled']}", flush=True)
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
        for ln in ("A", "B"):
            if ln in s_sets:
                new_b |= s_sets[ln]
            if ln in w_sets:
                new_w |= w_sets[ln]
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
            "raw_all_size": len(raw_all),
            "raw_win_size": len(raw_win),
        }
        bank_b, bank_w = new_b, new_w
        print(f"  novelty union: |B|={union['B_size']} "
              f"round-new={union['B_round_new']} "
              f"cum-vs-625={union['B_cum_new']} "
              f"|W|={union['W_size']} "
              f"round-new={union['W_round_new']} "
              f"cum-vs-75={union['W_cum_new']} "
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

        # Loop-back: winners become next bases; rival donors update.
        for ln in ("A", "B"):
            if ln in winners:
                bases[ln] = winners[ln]
        rival_prev = {
            "A": last_winner_seq["B"],
            "B": last_winner_seq["A"],
        }

        # Intermediate write (atomic) every round.
        doc = build_doc(rounds, records, PRIOR_COMBINED_BOUNTY,
                        "running", None,
                        {"B_size": len(bank_b), "W_size": len(bank_w)},
                        {"raw_all_size": len(raw_all),
                         "raw_win_size": len(raw_win)})
        atomic_json(RESULTS, doc)
        atomic_json(CROSS_LOG, cross_entries_all)

        if round_no == 3:
            ck = _write_checkpoint(
                rounds, records,
                {"B_size": len(bank_b), "W_size": len(bank_w)},
                {"raw_all_size": len(raw_all),
                 "raw_win_size": len(raw_win)},
                cross_entries_all)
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
        # One line stopped mid-run but the other finished all rounds:
        # partial, not completed -- say so exactly.
        status = "partial_one_line_stopped"
        stop_reason = "; ".join(stop_notes)

    doc = build_doc(rounds, records, PRIOR_COMBINED_BOUNTY, status,
                    stop_reason,
                    {"B_size": len(bank_b), "W_size": len(bank_w)},
                    {"raw_all_size": len(raw_all),
                     "raw_win_size": len(raw_win)})
    doc["stop_notes"] = stop_notes
    doc["checkpoint_written"] = checkpoint_written
    doc["final_bases"] = {ln: bases[ln].label for ln in ("A", "B")}
    atomic_json(RESULTS, doc)
    atomic_json(CROSS_LOG, cross_entries_all)
    _write_report(doc, checkpoint_written)
    with open(DONE, "w") as f:
        f.write(status + "\n")
    print(f"SPARRING done status={status} "
          f"sparring bounty={doc['sparring_bounty_total']} "
          f"|B|={len(bank_b)} |W|={len(bank_w)}", flush=True)
    return 0


def _fmt_rate(rate):
    return "n/a" if rate is None else f"{rate:.2f}%"


def _write_report(doc, checkpoint_written):
    lines = []
    lines.append("# Mutagen: Sparring -- two-line sparring run (S1-S4)")
    lines.append("")
    lines.append(f"Starting base (both lines): {doc['starting_base']}")
    lines.append(f"Prior combined bounty (context only, NOT merged): "
                 f"{doc['prior_combined_bounty_total']} "
                 f"(demo 24 + C1-C3 55 + C4-C6 63)")
    lines.append(f"Seed banks: B0={doc['seed_banks']['B0_size']} "
                 f"(all solo trace states), W0="
                 f"{doc['seed_banks']['W0_size']} (C1-C6 winner traces)")
    lines.append("Resolutions (stated for Adrian to correct):")
    lines.append(f"- Seeded banks: {doc['resolutions']['seeded_banks']}")
    lines.append(f"- Micro-only cross-breeding: "
                 f"{doc['resolutions']['micro_only_cross_breeding']}")
    lines.append(f"Parameters: micro k={doc['parameters']['micro_k']} "
                 f"max_attempts={doc['parameters']['micro_max_attempts']}, "
                 f"macro k={doc['parameters']['macro_k']} "
                 f"max_attempts={doc['parameters']['macro_max_attempts']}, "
                 f"donor={doc['parameters']['donor']}, primary probe=E0, "
                 f"cross-test probes=E1/E2, cross-breed share=25% "
                 f"(rounds 2-4 only), seeds={doc['parameters']['seeds']}")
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
            f"{u['B_cum_new']} raw-sparring-union={u['raw_all_size']}; "
            f"|W|={u['W_size']} round-new={u['W_round_new']} "
            f"cumulative-new-vs-75={u['W_cum_new']} "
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
    lines.append(f"Sparring bounty total: {doc['sparring_bounty_total']}")
    lines.append(f"Final banks: {doc['bank_sizes']}")
    lines.append(f"Final raw unions: {doc['raw_unions']}")
    lines.append(f"Final bases: {doc['final_bases']}")
    lines.append(f"Status: {doc['status']}")
    if doc["stop_reason"]:
        lines.append(f"Stop reason: {doc['stop_reason']}")
    if doc["stop_notes"]:
        lines.append(f"Stop notes: {doc['stop_notes']}")
    lines.append("")
    lines.append(f"Round 3 checkpoint written: {checkpoint_written} "
                 f"(files: sparring_checkpoint.json, "
                 f"sparring_checkpoint.md -- S1-S3 ONLY, verified below)")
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
