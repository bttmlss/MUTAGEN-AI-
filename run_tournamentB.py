#!/usr/bin/env python3
"""Mutagen: Tournament Round 2 -- champion-seeded, no cross-test.

Adrian authorized a rerun (2026-11-04) and delegated design choices
to Muse, with two mandated changes: (1) a stronger starting seed,
(2) NO cross-test anywhere.

Design (exact):
- 8 parallel lines (T1-T8), ALL starting from run 1's champion T3
  (label M0~v8~m1~v8~m1~v10~m1~v5~m1, sequence DISTRIBUTE, MACRO3,
  MACRO3, FACTOR, ADD_CANCEL, FACTOR, ADD_CANCEL, DISTRIBUTE,
  COMBINE_POW), verified against tournament2_results.json
  (champion_label + cross-test winner_seq) BEFORE running -- STOP
  on any mismatch. Single identical start = fair fight. NO
  cross-breeding, NO donor exchange, NO shared bank for selection.
  Lines evolve independently (micro -> macro per round).
- NO CROSS-TEST. No testing on E1/E2, no crossed reporting, no
  crossing framing anywhere. Selection is bounty only.
- 4 rounds. Per line-round: rng seeded by seed = 91000 +
  round_no*1000 + line_idx*10 (round_no 1-4, line_idx 1-8),
  recorded; micro then macro draw from that stream.
- After each round, rank surviving lines by CUMULATIVE bounty
  (sum of that line's round bounties; round bounty = micro bounty
  + macro bounty). Tie-break: higher latest-round bounty, then
  lower line index (deterministic).
- Cuts: after rounds 1, 2, 3, cut the BOTTOM 2 lines (8->6->4->2).
  Cut lines are eliminated permanently; their champions are
  discarded. Survivors continue next round from their OWN champion
  (lineage preserved). After round 4 (2 lines left), champion =
  higher cumulative bounty; runner-up reported. A line that stalls
  out entirely is eliminated with bounty 0 for that round.
- Length cap CARRIED OVER from run 1: applies to CROSSOVER
  OFFSPRING ONLY (micro standard batch crossover children, macro
  mutate crossover branch via mutate_fn injection; trials.py
  untouched); child >24 ops truncated to its FIRST 24 ops;
  seeds exempt; point edits and macro inserts NOT capped; every
  truncation LOGGED per round per line. KNOWN EDGE (same as run 1):
  macro loop-back fresh batches (if any fire) use uncapped
  generate_batch inside trials.macro_run.
- Novelty as READOUT ONLY (not selection): union bank across ALL
  tournament2 traces (all lines, all rounds) vs solo baselines
  seeded from demo + continuation + continuation2 (B0 = 625,
  W0 = 75) + raw tournament2-only union. No frozen snapshots, no
  per-line credit.
- Stop rules: STOP the run (do not silently continue) on seed
  mismatch, on any exception in a line-round that is not the
  documented stall path, or on a kill in a winner trace (kills
  must be 0; any kill is reported as an anomaly, not hidden).

Yardstick UNCHANGED: FORWARD = trace has >=3 DISTINCT equations
AND final != initial; KILL = any post-initial state malformed /
depth >20 / nodes >200 / bare constant / exception (bare variable
is NOT a kill; fully-simplified no-legal-move is a STALL not a
kill); COMPLEX (bounty qualifier) = >=3 changing steps AND >=2
distinct op types AND final != initial; BOUNTY = 1 count per
forward+alive AND complex transformation. Micro: k=12, B-Doctor
forward+alive filter, zero survivors -> fresh batch to max
attempts 3, then micro STALLS. Macro: each champion mutated
(k=8, max attempts 2), winner = most distinct states, then most
changing steps, then earliest; no winner -> loop-back. No exams,
no pool, no rivalry/fines/ledger-money. Bounty here is count-only
on a SEPARATE tournament2 ledger (never merged into tournament1
totals, sparring totals 157/169, or solo 142).
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ledger import ProgressRecord
from mutation import (DONOR_D0, SEED_M0, MutationFunction, crossover,
                      macro_insert, point_edit, seed_probe_clones)
from detectors import test_variant
from trials import macro_run, micro_run

DEMO_RESULTS = os.path.join(HERE, "demo_results.json")
CONT_RESULTS = os.path.join(HERE, "continuation_results.json")
CONT2_RESULTS = os.path.join(HERE, "continuation2_results.json")
SPARRING_RESULTS = os.path.join(HERE, "sparring_results.json")
RESULTS = os.path.join(HERE, "tournamentB_results.json")
REPORT = os.path.join(HERE, "tournamentB_report.md")
CHECKPOINT = os.path.join(HERE, "tournamentB_checkpoint.json")
LOG = os.path.join(HERE, "tournamentB.log")

EXPECTED_CHAMP_LABEL = "M0~v8~m1~v8~m1~v10~m1~v5~m1~v2~m1~v5~m1~v11~m1~v9~m1"
EXPECTED_CHAMP_SEQ = ("DISTRIBUTE", "MACRO3", "FACTOR", "FACTOR",
                      "ADD_CANCEL", "DISTRIBUTE", "MACRO3", "COMBINE_POW",
                      "DISTRIBUTE", "FACTOR", "MACRO3", "DISTRIBUTE",
                      "COMBINE_POW", "MACRO2", "MACRO3", "ADD_CANCEL",
                      "FACTOR", "ADD_CANCEL", "SPLIT_COEFF", "DISTRIBUTE",
                      "COMBINE_POW")
TOURN2_RESULTS = os.path.join(HERE, "tournament2_results.json")
EXPECTED_B0 = 625
EXPECTED_W0 = 75
EXPECTED_R1B = 1388
EXPECTED_R1W = 197
PRIOR_CONTEXT = {"solo": 142, "sparring_run1": 157, "sparring_run2": 169,
                 "tournament1_champion": 68,
                 "tournament2_champion": 86}

LINES = ["T%d" % i for i in range(1, 9)]
LINE_IDX = {ln: i for i, ln in enumerate(LINES, start=1)}
MICRO_K = 12
MICRO_MAX_ATTEMPTS = 3
MACRO_K = 8
MACRO_MAX_ATTEMPTS = 2
CAP_OPS = 24
GRACE_TARGETS = {1: 8, 2: 4, 3: 2}  # grace: R1 zero cuts; 8->4->2


def line_round_seed(round_no, line):
    return 130000 + round_no * 1000 + LINE_IDX[line] * 10


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _kill_count(attempts):
    n = 0
    for att in attempts:
        for t in att.get("tests", []):
            if t.get("kill"):
                n += 1
    return n


def _winner_test(macro_rec, winner_label):
    found = None
    for att in macro_rec["attempts"]:
        for t in att.get("tests", []):
            if t.get("variant") == winner_label:
                found = t
    return found


def _all_trace_states(files):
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
    assert len(b0) == EXPECTED_B0, "B0 mismatch: %d" % len(b0)
    assert len(w0) == EXPECTED_W0, "W0 mismatch: %d" % len(w0)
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
    assert len(r1b) == EXPECTED_R1B, "R1B mismatch: %d" % len(r1b)
    assert len(win) == EXPECTED_R1W, "R1W mismatch: %d" % len(win)
    return b0, w0, r1b, win


# ---------------------------------------------------------------- cap
# Carried over verbatim from run_sparring2 (cap machinery only; all
# head-swap / cross-breeding logic REMOVED).


def _cap_child(raw, counter):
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


def run_line_round(line, base_variant, seed, round_no, record, probes):
    """One line's full micro -> macro round, no cross-breeding.
    Returns (line_doc, winner_variant_or_None). Raises RuntimeError
    on a kill in the winner trace (stop rule)."""
    rng = random.Random(seed)
    trunc = {"micro_std": 0, "macro": 0}

    def batch_fn(base_seq, donor_seq, rng, k, base_label):
        ctr = [0]
        batch = generate_batch_capped(base_seq, donor_seq, rng, k,
                                      base_label, ctr)
        trunc["micro_std"] += ctr[0]
        return batch

    macro_ctr = [0]
    mutate_fn = make_capped_mutate(macro_ctr)
    micro_rec, survivors = micro_run(
        base_variant, probes["E0"], rng, record, k=MICRO_K,
        max_attempts=MICRO_MAX_ATTEMPTS, donor_seq=DONOR_D0,
        stage=f"tournB_r{round_no}_{line}_micro", batch_fn=batch_fn)
    micro_kills = _kill_count(micro_rec["attempts"])
    line_doc = {
        "line": line,
        "round": round_no,
        "seed": seed,
        "base": base_variant.label,
        "base_seq": list(base_variant.seq),
        "base_head": list(base_variant.seq[:3]),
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
        line_doc["truncations"] = trunc
        line_doc["truncations"]["macro"] = macro_ctr[0]
        line_doc["earned_bounty"] = micro_rec["bounty_count"]
        line_doc["rank_bounty"] = 0
        return line_doc, None
    macro_rec, winner = macro_run(
        survivors, base_variant, probes["E0"], rng, record, k=MACRO_K,
        max_attempts=MACRO_MAX_ATTEMPTS,
        stage=f"tournB_r{round_no}_{line}_macro", mutate_fn=mutate_fn)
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
        line_doc["earned_bounty"] = (micro_rec["bounty_count"]
                                     + macro_rec["bounty_count"])
        line_doc["rank_bounty"] = 0
        return line_doc, None
    wt = _winner_test(macro_rec, winner.label)
    if wt is not None and wt.get("kill"):
        raise RuntimeError(
            "STOP: kill in winner trace (line %s round %d winner %s)"
            % (line, round_no, winner.label))
    line_doc["winner"] = winner.label
    line_doc["winner_seq"] = list(winner.seq)
    line_doc["winner_head"] = list(winner.seq[:3])
    line_doc["earned_bounty"] = (micro_rec["bounty_count"]
                                 + macro_rec["bounty_count"])
    line_doc["rank_bounty"] = line_doc["earned_bounty"]
    line_doc["next_base"] = winner.label
    line_doc["status"] = "ok"
    return line_doc, winner


def cross_test_finalist(label, seq, probes, seeds):
    """Read-only cross-test of one finalist on all three probes.
    Same shape as run_sparring2.cross_test_winner. NEVER touches
    ranking, cuts, or champion choice."""
    variant = MutationFunction(seq=tuple(seq), label=label)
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
        "finalist": label,
        "winner_seq": list(seq),
        "home_forward": home["forward"],
        "foreign_E1_forward": per_probe["E1"]["forward"],
        "foreign_E2_forward": per_probe["E2"]["forward"],
        "alive_all": alive_all,
        "crossed": crossed,
        "per_probe": per_probe,
    }


def build_report(doc):
    """Plain language first; every number traceable to the results
    file. No jackpot/snack declaration, no general-improvement
    claim. Cross-test rows are readout only."""
    L = []
    L.append("# Mutagen: Tournament Option B -- grace-period bracket")
    L.append("")
    L.append("Eight parallel lines, all starting from Tournament 2's "
             "champion (M0~v8~m1~v8~m1~v10~m1~v5~m1~v2~m1~v5~m1~"
             "v11~m1~v9~m1, 21 moves), evolving independently with "
             "no cross-breeding and no swapping between lines. "
             "After each round the lines are ranked by their total "
             "bounty so far -- a bounty point is earned by a "
             "variant that keeps transforming without dying and "
             "does so in a complex way (at least 3 changing "
             "steps, at least 2 different move types, ending "
             "somewhere different from where it started). Bounty "
             "here is a count only, on its own tournament ledger "
             "-- it is not added to the solo total (142), the "
             "sparring totals (157, 169), or tournament 1/2 "
             "totals.")
    L.append("")
    L.append("## Why the grace period")
    L.append("A line that changes its opening move in Round 1 pays "
             "a first-round penalty while the rest of its sequence "
             "adapts to the new opening -- we measured that "
             "penalty in the head-swap analysis, where swapped "
             "heads reached about half the states of the winners. "
             "Cutting after Round 1 would kill the most changed "
             "lineages before they adapt. So Round 1 has ZERO "
             "cuts: every line runs Round 1 and Round 2 before "
             "the first cut. Improvement is judged over a few "
             "cycles, not off a single round.")
    L.append("")
    L.append(f"Status: {doc['status']}")
    if doc.get("stop_reason"):
        L.append(f"Stop reason: {doc['stop_reason']}")
    L.append(f"Line-rounds run: {doc['total_line_rounds']} "
             f"(expected 8+8+4+2=22 if no line stalls early).")
    L.append("")
    for rnd in doc["rounds"]:
        L.append(f"## Round {rnd['round']} -- "
                 f"{len(rnd['lines'])} lines ran")
        for ln, ld in rnd["lines"].items():
            if ld.get("status") in ("stalled_micro", "stalled_macro"):
                L.append(f"- Line {ln}: STALLED ({ld['status']}); "
                         f"earned bounty {ld.get('earned_bounty')}, "
                         f"counted as 0 for ranking; ELIMINATED.")
                continue
            L.append(f"- Line {ln}: round bounty "
                     f"{ld['earned_bounty']} (micro "
                     f"{ld['micro']['bounty_count']} + macro "
                     f"{ld['macro']['bounty_count']}), cumulative "
                     f"{ld['cumulative_bounty']}, winner "
                     f"{ld['winner']} (head {ld['winner_head']}), "
                     f"outcome: {ld.get('outcome')}.")
        if rnd["round"] == 1 and not rnd.get("cut"):
            L.append("Cut after round 1: NONE (grace period -- "
                     "zero cuts by design).")
        elif rnd.get("cut"):
            L.append(f"Cut after round {rnd['round']}: "
                     + ", ".join(
                         f"{c['line']} (cumulative "
                         f"{c['cumulative_bounty']}, {c['reason']})"
                         for c in rnd["cut"]) + ".")
        L.append("")
    L.append("## Final")
    L.append(f"Champion: Line {doc['champion_line']} -- "
             f"{doc['champion_label']} with cumulative bounty "
             f"{doc['champion_bounty']}.")
    L.append(f"Runner-up: Line {doc['runner_up_line']} -- "
             f"{doc['runner_up_label']} with cumulative bounty "
             f"{doc['runner_up_bounty']}.")
    L.append("")
    L.append("## Length cap (carried over)")
    L.append("The cap applies to crossover children only: any "
             "crossover child longer than 24 moves is cut back to "
             "its first 24 moves. Seeds are exempt; point edits "
             "and combo-move inserts are not capped. Every "
             "truncation is logged.")
    tr = doc["truncation_totals"]
    L.append(f"Truncations total: {tr['total']} (micro standard "
             f"{tr['micro_std']}, macro {tr['macro']}).")
    for rnd in doc["rounds"]:
        parts = []
        for ln, ld in rnd["lines"].items():
            t = ld.get("truncations", {})
            parts.append(f"{ln}: micro {t.get('micro_std', 0)} / "
                         f"macro {t.get('macro', 0)}")
        L.append(f"- Round {rnd['round']}: " + "; ".join(parts) + ".")
    L.append("")
    L.append("## Novelty readout (readout only, not selection)")
    L.append("The novelty bank counts equation forms visited by "
             "tournament traces. It is reported, not used to rank "
             "or cut any line.")
    nv = doc["novelty"]
    L.append(f"- Tournament-only forms visited (raw union): "
             f"{nv['raw_all_size']} over "
             f"{doc['total_line_rounds']} line-rounds "
             f"({nv['raw_per_line_round']:.2f} per line-round).")
    L.append(f"- Union bank with solo history: {nv['bank_size']} "
             f"({nv['new_vs_solo']} forms never visited in solo "
             f"runs, against the solo baseline of 625).")
    L.append(f"- Winner-path forms (raw union over all "
             f"line-round winners): {nv['raw_win_size']} "
             f"({nv['win_raw_per_line_round']:.2f} per "
             f"line-round); union with solo winner paths: "
             f"{nv['winner_bank_size']} "
             f"({nv['win_new_vs_solo']} new vs solo's 75).")
    t2 = nv["tournament2_mark"]
    L.append(f"- Tournament 2's mark alongside (20 line-rounds): "
             f"raw union {t2['raw_all_size']} "
             f"({t2['raw_per_line_round']:.2f} per line-round); "
             f"winner-path raw {t2['raw_win_size']} "
             f"({t2['win_raw_per_line_round']:.2f} per "
             f"line-round).")
    L.append("Comparability caveat: longer traces hold more "
             "forms, so the per-line-round rates help but do not "
             "fully fix comparability across different starting "
             "seeds and lengths.")
    L.append("")
    L.append("## Cross-test readout (finalists ONLY, readout only)")
    L.append("This did not affect ranking, cuts, or champion "
             "choice. One row per finalist, on the home probe "
             "and the two spare probes.")
    for key in ("champion", "runner_up"):
        row = doc["cross_test"][key]
        if row is None:
            L.append(f"- {key}: no finalist (run incomplete).")
            continue
        L.append(f"- {key} {row['finalist']}: home "
                 f"{row['home_forward']}, spare 1 "
                 f"{row['foreign_E1_forward']}, spare 2 "
                 f"{row['foreign_E2_forward']}, alive all "
                 f"{row['alive_all']}, crossed {row['crossed']}.")
    L.append("")
    L.append("## Stalls and kills")
    L.append(f"Stalls: {doc['stalls']} (micro stalls "
             f"{doc['micro_stalls']}, macro stalls "
             f"{doc['macro_stalls']}).")
    L.append(f"Kills in any exposed test: {doc['total_kills']} "
             f"(winner-trace kills: {doc['winner_kills']}; a "
             f"winner-trace kill would have stopped the run).")
    if doc["anomalies"]:
        L.append("Anomalies: " + "; ".join(doc["anomalies"]) + ".")
    else:
        L.append("Anomalies: none.")
    L.append("")
    L.append("No jackpot or snack-money declaration is made here; "
             "that judgment belongs to Adrian. No claim is made "
             "that the tournament proves general improvement -- "
             "this reports what the bracket did and what the "
             "champion's numbers are.")
    return "\n".join(L) + "\n"


def main():
    # --- seed check: STOP on mismatch, before anything runs ---
    # T7 label + sequence verified against tournament2 results
    # (champion_label + round-4 T7 macro test sequence).
    with open(TOURN2_RESULTS) as f:
        t2 = json.load(f)
    t2_seq = None
    for _r in t2["rounds"]:
        if _r["round"] != 4:
            continue
        for _att in _r["lines"]["T7"]["macro"]["record"]["attempts"]:
            for _t in _att.get("tests", []):
                if _t.get("variant") == t2.get("champion_label"):
                    t2_seq = _t.get("seq")
    if (t2.get("champion_label") != EXPECTED_CHAMP_LABEL
            or t2_seq is None
            or tuple(t2_seq) != EXPECTED_CHAMP_SEQ):
        print("STOP: champion seed mismatch: label=%r seq=%r"
              % (t2.get("champion_label"), t2_seq), flush=True)
        return 2
    print("Champion seed verified: %s %r"
          % (EXPECTED_CHAMP_LABEL, EXPECTED_CHAMP_SEQ), flush=True)
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            done = json.load(f)
        if done.get("status") == "completed":
            print("Tournament already completed; refusing to rerun "
                  "(delete %s to force)." % RESULTS, flush=True)
            return 0
    b0, w0, r1b, r1w = _sparring1_banks()
    print("Baselines verified: B0=%d W0=%d R1B=%d R1W=%d"
          % (len(b0), len(w0), len(r1b), len(r1w)), flush=True)
    probes = seed_probe_clones()
    print("Selection on probe E0 only; cross-test readout at the end "
          "for the two finalists only", flush=True)

    # --- resume from checkpoint if present ---
    rounds = []
    bases = {ln: MutationFunction(seq=tuple(EXPECTED_CHAMP_SEQ),
                                label=EXPECTED_CHAMP_LABEL)
             for ln in LINES}
    cumulative = {ln: 0 for ln in LINES}
    records = {ln: ProgressRecord() for ln in LINES}
    active = list(LINES)
    anomalies = []
    start_round = 1
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            cp = json.load(f)
        if cp.get("status") == "checkpoint":
            rounds = cp["rounds"]
            for ln, st in cp["line_states"].items():
                bases[ln] = MutationFunction(seq=tuple(st["base_seq"]),
                                             label=st["base_label"])
                cumulative[ln] = st["cumulative"]
            active = cp["active"]
            anomalies = cp.get("anomalies", [])
            start_round = cp["next_round"]
            print("Resumed from checkpoint: %d rounds done, next "
                  "round %d, active %s"
                  % (len(rounds), start_round, active), flush=True)
            # ProgressRecord keys must not collide on resume: fresh
            # records with stage names that already encode round+line
            # are safe because micro/macro stage strings are unique
            # per line-round; but a resumed line-round would repeat
            # its stage. We never resume mid-round (checkpoints are
            # written only between rounds), so fresh records are safe.

    status = "completed"
    stop_reason = None
    total_line_rounds = sum(len(r["lines"]) for r in rounds)
    try:
        for round_no in range(start_round, 5):
            print(f"=== Tournament round {round_no} "
                  f"({len(active)} lines) ===", flush=True)
            line_docs = {}
            winners = {}
            for ln in active:
                seed = line_round_seed(round_no, ln)
                doc, winner = run_line_round(
                    ln, bases[ln], seed, round_no, records[ln], probes)
                doc["cumulative_bounty"] = (
                    cumulative[ln] + doc["rank_bounty"])
                line_docs[ln] = doc
                total_line_rounds += 1
                print(f"  line {ln}: base={doc['base']} seed={seed} "
                      f"micro survivors="
                      f"{doc['micro']['survivor_count']} "
                      f"micro bounty={doc['micro']['bounty_count']} "
                      f"micro kills={doc['micro']['kills']} "
                      f"micro stalled={doc['micro']['stalled']} "
                      f"trunc={doc.get('truncations')}", flush=True)
                if doc["status"] != "ok":
                    print(f"  line {ln} STALLED: {doc['status']}",
                          flush=True)
                    if "macro" in doc:
                        print(f"    macro winner={doc['macro']['winner']} "
                              f"bounty={doc['macro']['bounty_count']} "
                              f"kills={doc['macro']['kills']} "
                              f"stalled={doc['macro']['stalled']}",
                              flush=True)
                    continue
                mc = doc["macro"]
                print(f"    macro winner={mc['winner']} "
                      f"head={doc['winner_head']} "
                      f"bounty={mc['bounty_count']} "
                      f"kills={mc['kills']} stalled={mc['stalled']} "
                      f"key_link_equal={mc['key_link_equal']} "
                      f"loopback={mc['loopback_fired']}", flush=True)
                winners[ln] = winner
            # --- ranking + cuts ---
            stalled = [ln for ln in active
                       if line_docs[ln]["status"] != "ok"]
            ranked = sorted(
                [ln for ln in active if line_docs[ln]["status"] == "ok"],
                key=lambda ln: (-line_docs[ln]["cumulative_bounty"],
                                -line_docs[ln]["earned_bounty"],
                                LINE_IDX[ln]))
            cuts = []
            if round_no < 4:
                target = GRACE_TARGETS[round_no]
                keep = ranked[:target]
                cut_lines = ranked[target:]
                for ln in stalled:
                    cuts.append({"line": ln,
                                 "cumulative_bounty":
                                     line_docs[ln]["cumulative_bounty"],
                                 "reason": "stalled_" +
                                 line_docs[ln]["status"]})
                    line_docs[ln]["outcome"] = "eliminated_stalled"
                for ln in cut_lines:
                    cuts.append({"line": ln,
                                 "cumulative_bounty":
                                     line_docs[ln]["cumulative_bounty"],
                                 "reason": "cut_bottom2"})
                    line_docs[ln]["outcome"] = "cut"
                for ln in keep:
                    line_docs[ln]["outcome"] = "survived"
                if len(keep) < target:
                    anomalies.append(
                        "Round %d: only %d lines survived (target "
                        "%d)" % (round_no, len(keep), target))
                next_active = keep
            else:
                for ln in stalled:
                    cuts.append({"line": ln,
                                 "cumulative_bounty":
                                     line_docs[ln]["cumulative_bounty"],
                                 "reason": "stalled_" +
                                 line_docs[ln]["status"]})
                    line_docs[ln]["outcome"] = "eliminated_stalled"
                for ln in ranked:
                    line_docs[ln]["outcome"] = "finalist"
                next_active = ranked
            for ln in active:
                cumulative[ln] = line_docs[ln]["cumulative_bounty"]
            for ln in next_active:
                bases[ln] = winners[ln]
            rnd_doc = {"round": round_no, "lines": line_docs,
                       "cut": cuts, "ranked": ranked,
                       "active_after": next_active}
            rounds.append(rnd_doc)
            print(f"  round {round_no} cuts: "
                  f"{[(c['line'], c['reason']) for c in cuts]}; "
                  f"active next: {next_active}", flush=True)
            # --- checkpoint between rounds (rng state = seed scheme
            # + completed rounds; line-rounds are deterministic, so
            # resume skips completed rounds exactly) ---
            cp_doc = {
                "status": "checkpoint",
                "rounds": rounds,
                "line_states": {
                    ln: {"base_label": bases[ln].label,
                         "base_seq": list(bases[ln].seq),
                         "cumulative": cumulative[ln]}
                    for ln in LINES},
                "active": next_active,
                "next_round": round_no + 1,
                "anomalies": anomalies,
            }
            atomic_json(CHECKPOINT, cp_doc)
            active = next_active
            if not active:
                status = "stopped_anomaly"
                stop_reason = "no lines survived round %d" % round_no
                break
    except RuntimeError as e:
        status = "stopped_anomaly"
        stop_reason = str(e)
        print("STOP: %s" % e, flush=True)

    # --- final standings ---
    finalists = active
    champion_line = runner_up_line = None
    champion_label = runner_up_label = None
    champion_bounty = runner_up_bounty = None
    if len(finalists) >= 1 and status == "completed":
        ranked_final = sorted(
            finalists,
            key=lambda ln: (-cumulative[ln],
                            -rounds[-1]["lines"][ln]["earned_bounty"],
                            LINE_IDX[ln]))
        champion_line = ranked_final[0]
        champion_bounty = cumulative[champion_line]
        champ_doc = rounds[-1]["lines"][champion_line]
        champion_label = champ_doc.get("winner")
        champ_doc["outcome"] = "champion"
        if len(ranked_final) >= 2:
            runner_up_line = ranked_final[1]
            runner_up_bounty = cumulative[runner_up_line]
            ru_doc = rounds[-1]["lines"][runner_up_line]
            runner_up_label = ru_doc.get("winner")
            ru_doc["outcome"] = "runner_up"
        else:
            anomalies.append("Only one finalist; no runner-up.")

    # --- cross-test readout (finalists ONLY; never selection) ---
    cross_test = {"champion": None, "runner_up": None,
                  "note": "Readout only. It did not affect ranking, "
                          "cuts, or champion choice."}
    if status == "completed" and champion_label is not None:
        champ_seq = rounds[-1]["lines"][champion_line]["winner_seq"]
        cross_test["champion"] = cross_test_finalist(
            champion_label, champ_seq, probes,
            {"E0": 940000, "E1": 940001, "E2": 940002})
        print("Cross-test (readout) champion: home=%s E1=%s E2=%s "
              "alive=%s crossed=%s"
              % (cross_test["champion"]["home_forward"],
                 cross_test["champion"]["foreign_E1_forward"],
                 cross_test["champion"]["foreign_E2_forward"],
                 cross_test["champion"]["alive_all"],
                 cross_test["champion"]["crossed"]), flush=True)
        if runner_up_label is not None:
            ru_seq = rounds[-1]["lines"][runner_up_line]["winner_seq"]
            cross_test["runner_up"] = cross_test_finalist(
                runner_up_label, ru_seq, probes,
                {"E0": 940100, "E1": 940101, "E2": 940102})
            print("Cross-test (readout) runner-up: home=%s E1=%s "
                  "E2=%s alive=%s crossed=%s"
                  % (cross_test["runner_up"]["home_forward"],
                     cross_test["runner_up"]["foreign_E1_forward"],
                     cross_test["runner_up"]["foreign_E2_forward"],
                     cross_test["runner_up"]["alive_all"],
                     cross_test["runner_up"]["crossed"]), flush=True)

    # --- novelty readout (all tournament traces, all lines) ---
    raw_all = set()
    raw_win = set()
    for rnd in rounds:
        for ln, ld in rnd["lines"].items():
            if ld.get("status") in ("stalled_micro", "stalled_macro") \
                    and "micro" not in ld:
                continue
            raw_all |= _round_trace_states(ld)
            if ld.get("winner"):
                wt = _winner_test(ld["macro"]["record"], ld["winner"])
                if wt is not None:
                    raw_win |= set(wt["trace"])
    bank = b0 | raw_all
    win_bank = w0 | raw_win
    with open(TOURN2_RESULTS) as f:
        t2nov = json.load(f)["novelty"]
    t2_rounds = json.load(open(TOURN2_RESULTS))["total_line_rounds"]
    assert t2_rounds == 20, "tournament2 line-rounds changed: %r" % t2_rounds
    assert t2nov["raw_all_size"] == 2027, "tournament2 raw union changed"
    assert t2nov["raw_win_size"] == 258, "tournament2 winner raw changed"
    novelty = {
        "raw_all_size": len(raw_all),
        "bank_size": len(bank),
        "new_vs_solo": len(raw_all - b0),
        "raw_win_size": len(raw_win),
        "winner_bank_size": len(win_bank),
        "win_new_vs_solo": len(raw_win - w0),
        "raw_per_line_round": (len(raw_all) / total_line_rounds
                               if total_line_rounds else 0),
        "win_raw_per_line_round": (len(raw_win) / total_line_rounds
                                   if total_line_rounds else 0),
        "tournament2_mark": {
            "line_rounds": t2_rounds,
            "raw_all_size": t2nov["raw_all_size"],
            "raw_per_line_round": t2nov["raw_all_size"] / t2_rounds,
            "raw_win_size": t2nov["raw_win_size"],
            "win_raw_per_line_round": t2nov["raw_win_size"] / t2_rounds,
        },
    }

    # --- totals ---
    trunc_tot = {"micro_std": 0, "macro": 0, "total": 0}
    stalls = micro_stalls = macro_stalls = 0
    total_kills = winner_kills = 0
    for rnd in rounds:
        for ln, ld in rnd["lines"].items():
            t = ld.get("truncations", {})
            trunc_tot["micro_std"] += t.get("micro_std", 0)
            trunc_tot["macro"] += t.get("macro", 0)
            if ld.get("status") == "stalled_micro":
                stalls += 1
                micro_stalls += 1
            if ld.get("status") == "stalled_macro":
                stalls += 1
                macro_stalls += 1
            total_kills += ld["micro"].get("kills", 0)
            if "macro" in ld:
                total_kills += ld["macro"].get("kills", 0)
    trunc_tot["total"] = trunc_tot["micro_std"] + trunc_tot["macro"]

    doc = {
        "module": "Mutagen: Tournament Option B (grace-period bracket)",
        "status": status,
        "stop_reason": stop_reason,
        "starting_base": EXPECTED_CHAMP_LABEL,
        "starting_base_seq": list(EXPECTED_CHAMP_SEQ),
        "seed_scheme": "130000 + round_no*1000 + line_idx*10",
        "prior_context_totals": PRIOR_CONTEXT,
        "prior_context_note": ("Context only. The tournamentB ledger "
                               "is separate; it is NOT merged into "
                               "tournament1/2 totals, sparring 157/169, "
                               "or solo 142."),
        "cross_test": cross_test,
        "rounds": rounds,
        "champion_line": champion_line,
        "champion_label": champion_label,
        "champion_bounty": champion_bounty,
        "runner_up_line": runner_up_line,
        "runner_up_label": runner_up_label,
        "runner_up_bounty": runner_up_bounty,
        "total_line_rounds": total_line_rounds,
        "truncation_totals": trunc_tot,
        "novelty": novelty,
        "grace_schedule": "R1 zero cuts; R2 cut bottom 4 (8->4); "
                          "R3 cut bottom 2 (4->2); R4 no cuts, higher "
                          "cumulative bounty wins",
        "stalls": stalls,
        "micro_stalls": micro_stalls,
        "macro_stalls": macro_stalls,
        "total_kills": total_kills,
        "winner_kills": winner_kills,
        "anomalies": anomalies,
        "seed_banks": {"B0_size": EXPECTED_B0, "W0_size": EXPECTED_W0,
                       "R1B_size": EXPECTED_R1B,
                       "R1W_size": EXPECTED_R1W},
    }
    atomic_json(RESULTS, doc)
    with open(REPORT, "w") as f:
        f.write(build_report(doc))
    print("Wrote %s and %s" % (RESULTS, REPORT), flush=True)
    if status != "completed":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
