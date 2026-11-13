#!/usr/bin/env python3
"""Lexicon line run: a parallel line to the main M0 line, same yardstick
(forward+alive, bounty=count of complex forward+alive), a few rounds
micro->macro, on the SAME synthetic probe that admits the new lexicon
moves. Tests whether the new operations actually buy anything.

RUN, not a build: no code is modified. Reads the probe and the lexicon
base from test_lexicon.py exactly (synthetic_probe, L0 =
(SUM_CUBES, EXPAND_POW, DISTRIBUTE)); the comparison line is M0 =
SEED_M0 on the same probe. Both lines draw variants from the same
expanded 16-item VOCAB, so the only difference is the base.

Per line: Round 1 micro -> macro -> Round 2 micro (from R1 champion)
-> Round 2 macro (from R2 survivors). Cross-test: each line's final
champion on SYNTH (home), E0, E1, E2 with 5 fresh deterministic seeds
each (offline_crosstest_h shape). No verdict is declared here; the
numbers are the record and Adrian judges them.
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import test_variant
from ledger import ProgressRecord
from moves import VOCAB
from mutation import (
    DONOR_D0,
    SEED_M0,
    Clone,
    MutationFunction,
    seed_probe_clones,
)
from test_lexicon import NEW_MACROS, NEW_MOVES, synthetic_probe
from trials import macro_run, micro_run

RESULTS = os.path.join(HERE, "lexicon_line_results.json")
REPORT = os.path.join(HERE, "lexicon_line_report.md")

LEXICON_BASE = ("SUM_CUBES", "EXPAND_POW", "DISTRIBUTE")
LEXICON_LABEL = "L0"


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def trace_names(*records):
    """(moves, items) seen in trace steps across records. A macro's
    application is recorded under the step's "item" field, its
    component singles under "move", so both are needed."""
    moves, items = set(), set()
    for rec in records:
        for att in rec.get("attempts", []):
            for t in att.get("tests", []):
                for s in t.get("steps", []):
                    moves.add(s["move"])
                    items.add(s["item"])
            lb = att.get("loop_back_batch")
            if lb:
                pass  # loop-back tests are not in the record; see below
    return moves, items


def all_forms(*records):
    """Set of distinct rendered states across all tests in records."""
    forms = set()
    for rec in records:
        for att in rec.get("attempts", []):
            for t in att.get("tests", []):
                for st in t.get("trace", []):
                    forms.add(st)
    return forms


def find_test(record, variant_label):
    for att in record.get("attempts", []):
        for t in att.get("tests", []):
            if t["variant"] == variant_label:
                return t
    return None


def run_line(label, base_seq, probe, rng, record):
    """Two rounds (micro->macro, then micro->macro from the R1
    champion). Returns (line_dict, final_champion_variant)."""
    base = MutationFunction(seq=tuple(base_seq), label=label)
    rounds = []
    # Round 1
    micro1, surv1 = micro_run(base, probe, rng, record, k=16,
                              max_attempts=3, donor_seq=DONOR_D0,
                              stage="micro")
    macro1, champ1 = macro_run(surv1, base, probe, rng, record, k=8,
                               max_attempts=2, stage="macro")
    rounds.append({"round": 1, "micro": micro1, "macro": macro1})
    champion = champ1
    incumbent = base
    # Round 2 (from the R1 champion; if R1 stalled, champion is None
    # and Round 2 runs from the base instead — recorded as such).
    r2_base = champion if champion is not None else base
    r2_base_from = "champion" if champion is not None else "base (R1 stalled)"
    rng2 = random.Random(rng.randrange(1 << 30))
    micro2, surv2 = micro_run(r2_base, probe, rng2, record, k=12,
                              max_attempts=3, donor_seq=DONOR_D0,
                              stage="round2_micro")
    macro2, champ2 = macro_run(surv2, r2_base, probe, rng2, record, k=8,
                               max_attempts=2, stage="round2_macro")
    rounds.append({"round": 2, "micro": micro2, "macro": macro2,
                   "base_from": r2_base_from,
                   "base_label": r2_base.label,
                   "base_seq": list(r2_base.seq)})
    if champ2 is not None:
        champion = champ2
    moves, items = trace_names(*[r["micro"] for r in rounds],
                               *[r["macro"] for r in rounds])
    forms = all_forms(*[r["micro"] for r in rounds],
                      *[r["macro"] for r in rounds])
    # Champion distinct/changing on the home probe (from its macro test).
    champ_test = None
    if champion is not None:
        for r in reversed(rounds):
            champ_test = find_test(r["macro"], champion.label)
            if champ_test is not None:
                break
    line = {
        "label": label,
        "base_seq": list(base_seq),
        "rounds": rounds,
        "total_bounty": record.total_bounty(),
        "champion": champion.label if champion else None,
        "champion_seq": list(champion.seq) if champion else None,
        "champion_distinct": champ_test["distinct"] if champ_test else None,
        "champion_changing": champ_test["changing_steps"] if champ_test else None,
        "champion_forward": champ_test["forward"] if champ_test else None,
        "champion_kill": champ_test["kill"] if champ_test else None,
        "new_primitives_in_traces": sorted(moves & set(NEW_MOVES)),
        "new_macros_in_traces": sorted(items & set(NEW_MACROS)),
        "all_moves_in_traces": sorted(moves),
        "all_items_in_traces": sorted(items),
        "distinct_forms_count": len(forms),
        "distinct_forms": sorted(forms),
        "progress_record": record.to_json(),
    }
    return line, champion


def cross_test(champion, probes, line_idx):
    """Champion on SYNTH (home), E0, E1, E2, 5 fresh deterministic
    seeds each (offline_crosstest_h shape)."""
    out = {}
    bases = {"SYNTH": 930000, "E0": 920000, "E1": 940000, "E2": 950000}
    for pname, base in bases.items():
        trials = []
        for t in range(5):
            seed = base + line_idx * 10 + t
            tt = test_variant(champion, probes[pname], seed)
            trials.append({
                "seed": seed,
                "forward": bool(tt["forward"]),
                "distinct": tt["distinct"],
                "changing_steps": tt["changing_steps"],
                "kill": bool(tt["kill"]),
                "stopped": bool(tt["stopped"]),
                "stopped_at": tt["stopped_at"],
                "trace_len": len(tt["trace"]),
                "trace": tt["trace"],
            })
        fwd = sum(1 for x in trials if x["forward"])
        kills = sum(1 for x in trials if x["kill"])
        x0 = trials[0]
        if all(x["forward"] for x in trials):
            reason = None
        elif x0["trace_len"] == 1 and x0["stopped"]:
            reason = (f"immediate stall at first item {x0['stopped_at']} "
                      "(trace never starts; no-op, not kill)")
        elif x0["stopped"]:
            reason = (f"mid-sequence stall at {x0['stopped_at']} "
                      f"(distinct {x0['distinct']}, "
                      f"changing {x0['changing_steps']})")
        else:
            reason = (f"completed but forward=False "
                      f"(distinct {x0['distinct']}, "
                      f"changing {x0['changing_steps']})")
        out[pname] = {
            "forward_frac": f"{fwd}/5",
            "forward_count": fwd,
            "kill_count": kills,
            "distinct_range": [min(x["distinct"] for x in trials),
                               max(x["distinct"] for x in trials)],
            "fail_reason": reason,
            "trials": trials,
        }
    crossed = all(out[p]["forward_count"] == 5 for p in out) and \
        all(out[p]["kill_count"] == 0 for p in out)
    return {"champion": champion.label, "champion_seq": list(champion.seq),
            "crossed": crossed, "probes": out}


def main():
    probes = seed_probe_clones()
    synth = Clone(synthetic_probe(), "SYNTH")
    probes["SYNTH"] = synth

    lex_record = ProgressRecord()
    lex_rng = random.Random(77)
    lex_line, lex_champ = run_line(LEXICON_LABEL, LEXICON_BASE, synth,
                                   lex_rng, lex_record)

    m0_record = ProgressRecord()
    m0_rng = random.Random(101)
    m0_line, m0_champ = run_line("M0", SEED_M0, synth, m0_rng, m0_record)

    # Forms the lexicon line made that the M0 line never made.
    lex_forms = set(lex_line["distinct_forms"])
    m0_forms = set(m0_line["distinct_forms"])
    lex_only = sorted(lex_forms - m0_forms)
    m0_only = sorted(m0_forms - lex_forms)

    xt = {}
    if lex_champ is not None:
        xt["lexicon"] = cross_test(lex_champ, probes, 0)
    if m0_champ is not None:
        xt["m0"] = cross_test(m0_champ, probes, 1)

    doc = {
        "method": ("micro->macro x2 rounds per line on the same SYNTH probe; "
                   "both lines draw from the same 16-item VOCAB; "
                   "cross-test = detectors.test_variant, 5 fresh seeds per probe"),
        "probe": {"label": "SYNTH", "rendered": synth.rendered()},
        "bases": {"lexicon": list(LEXICON_BASE), "m0": list(SEED_M0)},
        "vocab": list(VOCAB),
        "lines": {"lexicon": lex_line, "m0": m0_line},
        "forms": {
            "lexicon_distinct_forms": len(lex_forms),
            "m0_distinct_forms": len(m0_forms),
            "shared_forms": len(lex_forms & m0_forms),
            "lexicon_only_forms": len(lex_only),
            "m0_only_forms": len(m0_only),
            "lexicon_only": lex_only,
            "m0_only": m0_only,
        },
        "cross_test": xt,
    }
    atomic_json(RESULTS, doc)

    def line_summary(line):
        s = []
        for r in line["rounds"]:
            s.append(f"R{r['round']} micro bounty={r['micro']['bounty_count']} "
                     f"survivors={len(r['micro']['survivors'])} "
                     f"stalled={r['micro']['stalled']} | macro "
                     f"winner={r['macro']['winner']} "
                     f"bounty={r['macro']['bounty_count']} "
                     f"stalled={r['macro']['stalled']}")
        return "; ".join(s)

    lines = []
    lines.append("# Lexicon line run (parallel to M0, same probe, same yardstick)")
    lines.append("")
    lines.append(f"Probe SYNTH: {synth.rendered()}")
    lines.append(f"Lexicon base L0: {list(LEXICON_BASE)}")
    lines.append(f"M0 base: {list(SEED_M0)}")
    lines.append("")
    lines.append(f"## Lexicon line — total bounty {lex_line['total_bounty']}")
    lines.append(line_summary(lex_line))
    lines.append(f"Champion: {lex_line['champion']} seq={lex_line['champion_seq']} "
                 f"distinct={lex_line['champion_distinct']} "
                 f"changing={lex_line['champion_changing']}")
    lines.append(f"New primitives in traces: {lex_line['new_primitives_in_traces']}")
    lines.append(f"New macros in traces: {lex_line['new_macros_in_traces']}")
    lines.append(f"Distinct forms: {lex_line['distinct_forms_count']}")
    lines.append("")
    lines.append(f"## M0 line — total bounty {m0_line['total_bounty']}")
    lines.append(line_summary(m0_line))
    lines.append(f"Champion: {m0_line['champion']} seq={m0_line['champion_seq']} "
                 f"distinct={m0_line['champion_distinct']} "
                 f"changing={m0_line['champion_changing']}")
    lines.append(f"New primitives in traces: {m0_line['new_primitives_in_traces']}")
    lines.append(f"New macros in traces: {m0_line['new_macros_in_traces']}")
    lines.append(f"Distinct forms: {m0_line['distinct_forms_count']}")
    lines.append("")
    lines.append(f"## Forms — shared {len(lex_forms & m0_forms)}, "
                 f"lexicon-only {len(lex_only)}, M0-only {len(m0_only)}")
    for f in lex_only[:10]:
        lines.append(f"- lexicon-only: {f}")
    lines.append("")
    lines.append("## Cross-test (5 seeds per probe)")
    for name, x in xt.items():
        lines.append(f"{name} champion {x['champion']}: crossed={x['crossed']}")
        for pname, p in x["probes"].items():
            lines.append(f"  {pname}: forward {p['forward_frac']} "
                         f"distinct {p['distinct_range']} "
                         f"kills {p['kill_count']}"
                         + (f" — {p['fail_reason']}" if p["fail_reason"] else ""))
    lines.append("")
    lines.append("No verdict is declared here; bounty is a count only and "
                 "the record is a trajectory, not a judgment. "
                 "That judgment is Adrian's.")
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"LEXICON total bounty={lex_line['total_bounty']} "
          f"champion={lex_line['champion']} "
          f"distinct={lex_line['champion_distinct']} "
          f"new_prims={lex_line['new_primitives_in_traces']} "
          f"new_macros={lex_line['new_macros_in_traces']} "
          f"forms={lex_line['distinct_forms_count']}", flush=True)
    print(f"M0 total bounty={m0_line['total_bounty']} "
          f"champion={m0_line['champion']} "
          f"distinct={m0_line['champion_distinct']} "
          f"new_prims={m0_line['new_primitives_in_traces']} "
          f"new_macros={m0_line['new_macros_in_traces']} "
          f"forms={m0_line['distinct_forms_count']}", flush=True)
    print(f"FORMS shared={len(lex_forms & m0_forms)} "
          f"lexicon-only={len(lex_only)} m0-only={len(m0_only)}", flush=True)
    for name, x in xt.items():
        print(f"XT {name}: crossed={x['crossed']} " +
              " ".join(f"{p}:{x['probes'][p]['forward_frac']}"
                       for p in x["probes"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
