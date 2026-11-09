#!/usr/bin/env python3
"""Extended lexicon line run: 3 probes x 3 seeds x 2 lines x 4 rounds
micro->macro, same yardstick (forward+alive, bounty=count of complex
forward+alive), to settle whether the first lexicon-line run's lead
(39 vs 23 bounty, 119 vs 42 forms, one probe, one seed, two rounds)
holds across more probes and seeds.

RUN, not a build: no code is modified.

Probes (all admit >= 2 new primitives, verified by enumeration):
  SYNTH  (from test_lexicon): DIFF_SQUARES, SUM_CUBES, FACTOR_QUADRATIC.
  SYNTH2 (new, same style):   DIFF_SQUARES, DIFF_CUBES, FACTOR_QUADRATIC.
  SYNTH3 (new, same style):   DIFF_SQUARES, SUM_CUBES, FACTOR_QUADRATIC.
Note: the generated TRAIN/HELD probes from multiprobe admit ZERO new
primitives (checked exhaustively: all 6 TRAIN + 8 HELD generated
probes, 0 legal actions for each of the 4 new primitives — verified
against the NX package's own make_probe_sets output, which matches
the reproduction exactly). They cannot serve as lexicon probes, so
the two extra probes are synthetic in the same style as SYNTH.

Lines: lexicon base L0 = (SUM_CUBES, EXPAND_POW, DISTRIBUTE);
M0 base = SEED_M0 = (EXPAND_POW, DISTRIBUTE, COLLECT). Both draw
variants from the same 16-item VOCAB, so the only difference is the
base. Batch sizes match the first lexicon-line run (micro k=16/12,
macro k=8). Cross-test: each line's final champion per probe per seed
on ALL probes (SYNTH, SYNTH2, SYNTH3, E0, E1, E2), 5 fresh seeds
each. No verdict is declared here; the numbers are the record and
Adrian judges them.
"""

import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import test_variant
from expr import Add, Const, Mul, Pow, Var, normalize, render
from ledger import ProgressRecord
from moves import VOCAB, enumerate_legal_actions
from mutation import (
    DONOR_D0,
    SEED_M0,
    Clone,
    MutationFunction,
    seed_probe_clones,
)
from test_lexicon import NEW_MACROS, NEW_MOVES, synthetic_probe
from trials import macro_run, micro_run

RESULTS = os.path.join(HERE, "lexicon_line_extended_results.json")
REPORT = os.path.join(HERE, "lexicon_line_extended_report.md")

LEXICON_BASE = ("SUM_CUBES", "EXPAND_POW", "DISTRIBUTE")
LEXICON_LABEL = "L0"
N_ROUNDS = 4
SEED_LABELS = [11, 22, 33]
XT_PROBES = ["SYNTH", "SYNTH2", "SYNTH3", "E0", "E1", "E2"]
XT_BASES = {"SYNTH": 930000, "SYNTH2": 960000, "SYNTH3": 970000,
            "E0": 920000, "E1": 940000, "E2": 950000}


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def synth2():
    """DIFF_CUBES (x^3-y^3) + DIFF_SQUARES (z^2-w^2) +
    FACTOR_QUADRATIC (u^2+3u+2 = (u+1)(u+2)) inside v*(...)."""
    x, y, z, w, u, v = Var("x"), Var("y"), Var("z"), Var("w"), Var("u"), Var("v")
    quad = Add((Pow(u, 2), Mul((Const(3), u)), Const(2)))
    return normalize(Add((
        Pow(x, 3), Mul((Const(-1), Pow(y, 3))),
        Pow(z, 2), Mul((Const(-1), Pow(w, 2))),
        Mul((quad, v)),
    )))


def synth3():
    """SUM_CUBES (dc^3+ng^3) + DIFF_SQUARES (lift^2-dh^2) +
    FACTOR_QUADRATIC (wg^2-5wg+6 = (wg-2)(wg-3)) inside wh*(...)."""
    dc, ng, lift, dh, wh, wg = (Var(n) for n in
                                ("dc", "ng", "lift", "dh", "wh", "wg"))
    quad = Add((Pow(wg, 2), Mul((Const(-5), wg)), Const(6)))
    return normalize(Add((
        Pow(dc, 3), Pow(ng, 3),
        Pow(lift, 2), Mul((Const(-1), Pow(dh, 2))),
        Mul((quad, wh)),
    )))


def admission(eq):
    acts = enumerate_legal_actions(eq)
    return {m: sum(1 for a in acts if a[0] == m) for m in NEW_MOVES}


def trace_counts(*records):
    """(move Counter, item Counter) over trace steps in records.
    A macro's application is recorded under the step's "item" field,
    its component singles under "move", so both are needed."""
    moves, items = Counter(), Counter()
    for rec in records:
        for att in rec.get("attempts", []):
            for t in att.get("tests", []):
                for s in t.get("steps", []):
                    moves[s["move"]] += 1
                    items[s["item"]] += 1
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


def run_line_n(label, base_seq, probe, rng, record, n_rounds=N_ROUNDS):
    """n_rounds of micro->macro, each round after the first starting
    from the previous round's champion (or the base if it stalled).
    Returns (line_dict, final_champion_variant)."""
    base = MutationFunction(seq=tuple(base_seq), label=label)
    rounds = []
    champion = None
    cur_base = base
    cur_base_from = "base"
    for n in range(1, n_rounds + 1):
        r_rng = rng if n == 1 else random.Random(rng.randrange(1 << 30))
        k_micro = 16 if n == 1 else 12
        micro_rec, surv = micro_run(cur_base, probe, r_rng, record,
                                    k=k_micro, max_attempts=3,
                                    donor_seq=DONOR_D0,
                                    stage=f"r{n}_micro")
        macro_rec, champ = macro_run(surv, cur_base, probe, r_rng, record,
                                     k=8, max_attempts=2,
                                     stage=f"r{n}_macro")
        rounds.append({"round": n, "micro": micro_rec, "macro": macro_rec,
                       "base_from": cur_base_from,
                       "base_label": cur_base.label,
                       "base_seq": list(cur_base.seq)})
        if champ is not None:
            champion = champ
            cur_base = champ
            cur_base_from = "champion"
        else:
            cur_base = base
            cur_base_from = f"base (R{n} stalled)"
    moves, items = trace_counts(*[r["micro"] for r in rounds],
                                *[r["macro"] for r in rounds])
    forms = all_forms(*[r["micro"] for r in rounds],
                      *[r["macro"] for r in rounds])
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
        "bounty_per_round": [
            r["micro"]["bounty_count"] + r["macro"]["bounty_count"]
            for r in rounds],
        "champion": champion.label if champion else None,
        "champion_seq": list(champion.seq) if champion else None,
        "champion_distinct": champ_test["distinct"] if champ_test else None,
        "champion_changing": champ_test["changing_steps"] if champ_test else None,
        "champion_forward": champ_test["forward"] if champ_test else None,
        "champion_kill": champ_test["kill"] if champ_test else None,
        "new_primitives_in_traces": sorted(set(moves) & set(NEW_MOVES)),
        "new_macros_in_traces": sorted(set(items) & set(NEW_MACROS)),
        "new_primitive_counts": {m: moves[m] for m in NEW_MOVES if moves[m]},
        "new_macro_counts": {m: items[m] for m in NEW_MACROS if items[m]},
        "all_moves_in_traces": sorted(moves),
        "all_items_in_traces": sorted(items),
        "distinct_forms_count": len(forms),
        "distinct_forms": sorted(forms),
        "progress_record": record.to_json(),
    }
    return line, champion


def cross_test(champion, probes, champ_idx):
    """Champion on all 6 probes, 5 fresh deterministic seeds each.
    Full trace stored only for trial 0 per probe; trials 1-4 keep the
    summary (seed, forward, distinct, changing, kill, stopped, where)."""
    out = {}
    for pname in XT_PROBES:
        base = XT_BASES[pname]
        trials = []
        for t in range(5):
            seed = base + champ_idx * 100 + t
            tt = test_variant(champion, probes[pname], seed)
            trial = {
                "seed": seed,
                "forward": bool(tt["forward"]),
                "distinct": tt["distinct"],
                "changing_steps": tt["changing_steps"],
                "kill": bool(tt["kill"]),
                "stopped": bool(tt["stopped"]),
                "stopped_at": tt["stopped_at"],
                "trace_len": len(tt["trace"]),
            }
            if t == 0:
                trial["trace"] = tt["trace"]
            trials.append(trial)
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
    base_probes = seed_probe_clones()
    probe_defs = [
        ("SYNTH", synthetic_probe()),
        ("SYNTH2", synth2()),
        ("SYNTH3", synth3()),
    ]
    probes = dict(base_probes)
    for label, eq in probe_defs:
        probes[label] = Clone(eq, label)
    probe_admission = {label: admission(eq) for label, eq in probe_defs}
    for label, adm in probe_admission.items():
        n = sum(1 for v in adm.values() if v > 0)
        assert n >= 2, f"{label} admits only {n} new primitives: {adm}"

    runs = {}   # (probe, seed_label, line) -> line dict
    champions = {}  # (probe, seed_label, line) -> champion variant
    champ_idx = 0
    xt = {}
    for p_idx, (plabel, _) in enumerate(probe_defs):
        probe = probes[plabel]
        for s_idx, s_label in enumerate(SEED_LABELS):
            for line_idx, (llabel, lbase) in enumerate(
                    (("lexicon", LEXICON_BASE), ("m0", list(SEED_M0)))):
                rng_seed = 10000 + p_idx * 1000 + s_idx * 100 + line_idx * 10
                record = ProgressRecord()
                rng = random.Random(rng_seed)
                line, champ = run_line_n(
                    LEXICON_LABEL if llabel == "lexicon" else "M0",
                    lbase, probe, rng, record)
                key = f"{plabel}|{s_label}|{llabel}"
                line["probe"] = plabel
                line["seed_label"] = s_label
                line["rng_seed"] = rng_seed
                runs[key] = line
                champions[key] = champ
                print(f"{key}: bounty={line['total_bounty']} "
                      f"per_round={line['bounty_per_round']} "
                      f"champ={line['champion']} "
                      f"distinct={line['champion_distinct']} "
                      f"new_prims={line['new_primitives_in_traces']} "
                      f"new_macros={line['new_macros_in_traces']} "
                      f"forms={line['distinct_forms_count']}", flush=True)
                if champ is not None:
                    xt[key] = cross_test(champ, probes, champ_idx)
                    print(f"  XT {key}: crossed={xt[key]['crossed']} " +
                          " ".join(f"{p}:{xt[key]['probes'][p]['forward_frac']}"
                                   for p in XT_PROBES), flush=True)
                else:
                    xt[key] = {"champion": None, "crossed": False,
                               "probes": {}}
                    print(f"  XT {key}: no champion (stalled)", flush=True)
                champ_idx += 1

    # Per-probe aggregates (union of forms across seeds per line).
    per_probe = {}
    for plabel, _ in probe_defs:
        entry = {}
        for llabel in ("lexicon", "m0"):
            keys = [f"{plabel}|{s}|{llabel}" for s in SEED_LABELS]
            lines = [runs[k] for k in keys]
            bounties = [l["total_bounty"] for l in lines]
            forms = set()
            for l in lines:
                forms |= set(l["distinct_forms"])
            prim_counts = Counter()
            mac_counts = Counter()
            for l in lines:
                prim_counts.update(l["new_primitive_counts"])
                mac_counts.update(l["new_macro_counts"])
            entry[llabel] = {
                "bounty_per_seed": bounties,
                "bounty_mean": sum(bounties) / len(bounties),
                "bounty_min": min(bounties),
                "bounty_max": max(bounties),
                "champion_distincts": [l["champion_distinct"] for l in lines],
                "distinct_forms_union": len(forms),
                "new_primitive_counts": dict(prim_counts),
                "new_macro_counts": dict(mac_counts),
                "new_primitives_seen": sorted(prim_counts),
                "new_macros_seen": sorted(mac_counts),
            }
        lex_forms = set()
        m0_forms = set()
        for s in SEED_LABELS:
            lex_forms |= set(runs[f"{plabel}|{s}|lexicon"]["distinct_forms"])
            m0_forms |= set(runs[f"{plabel}|{s}|m0"]["distinct_forms"])
        entry["forms"] = {
            "lexicon_union": len(lex_forms),
            "m0_union": len(m0_forms),
            "shared": len(lex_forms & m0_forms),
            "lexicon_only": len(lex_forms - m0_forms),
            "m0_only": len(m0_forms - lex_forms),
        }
        per_probe[plabel] = entry

    # Overall aggregates.
    overall = {}
    for llabel in ("lexicon", "m0"):
        bounties = [runs[k]["total_bounty"] for k in runs
                    if k.endswith(f"|{llabel}")]
        forms = set()
        prim_counts = Counter()
        mac_counts = Counter()
        for k, l in runs.items():
            if k.endswith(f"|{llabel}"):
                forms |= set(l["distinct_forms"])
                prim_counts.update(l["new_primitive_counts"])
                mac_counts.update(l["new_macro_counts"])
        overall[llabel] = {
            "bounty_per_run": bounties,
            "bounty_mean": sum(bounties) / len(bounties),
            "bounty_min": min(bounties),
            "bounty_max": max(bounties),
            "distinct_forms_union": len(forms),
            "new_primitive_counts": dict(prim_counts),
            "new_macro_counts": dict(mac_counts),
        }
    lex_all = set()
    m0_all = set()
    for k, l in runs.items():
        if k.endswith("|lexicon"):
            lex_all |= set(l["distinct_forms"])
        else:
            m0_all |= set(l["distinct_forms"])
    overall["forms"] = {
        "lexicon_union": len(lex_all),
        "m0_union": len(m0_all),
        "shared": len(lex_all & m0_all),
        "lexicon_only": len(lex_all - m0_all),
        "m0_only": len(m0_all - lex_all),
    }
    crossed_any = [k for k, x in xt.items() if x["crossed"]]
    overall["crossed_champions"] = crossed_any

    doc = {
        "method": ("4 rounds micro->macro per line per probe per seed; "
                   "3 probes x 3 seeds x 2 lines; same 16-item VOCAB; "
                   "same forward+alive yardstick; batch sizes match the "
                   "first lexicon-line run (micro k=16/12, macro k=8); "
                   "cross-test = detectors.test_variant, 5 fresh seeds "
                   "per probe, full trace kept for trial 0 only"),
        "probes": {label: {"rendered": render(eq),
                            "admission": probe_admission[label]}
                   for label, eq in probe_defs},
        "probe_selection_note": ("Generated TRAIN/HELD probes from "
            "multiprobe admit ZERO new primitives (all 6 TRAIN + 8 HELD "
            "generated probes, 0 legal actions each for DIFF_SQUARES, "
            "SUM_CUBES, DIFF_CUBES, FACTOR_QUADRATIC; reproduction "
            "verified against the NX package's own make_probe_sets "
            "output, identical renders). SYNTH2/SYNTH3 are synthetic "
            "in the same style as SYNTH."),
        "bases": {"lexicon": list(LEXICON_BASE), "m0": list(SEED_M0)},
        "seeds": SEED_LABELS,
        "rng_seed_scheme": "10000 + probe_idx*1000 + seed_idx*100 + line_idx*10",
        "vocab": list(VOCAB),
        "runs": runs,
        "per_probe": per_probe,
        "overall": overall,
        "cross_test": xt,
    }
    atomic_json(RESULTS, doc)

    # ---- report ----
    lines = []
    lines.append("# Extended lexicon line run (3 probes x 3 seeds x 4 rounds)")
    lines.append("")
    lines.append("Bases: lexicon L0 = (SUM_CUBES, EXPAND_POW, DISTRIBUTE); "
                 "M0 = (EXPAND_POW, DISTRIBUTE, COLLECT). Same 16-item "
                 "VOCAB, same forward+alive yardstick.")
    lines.append("")
    lines.append("## Probes (admission = legal actions per new primitive)")
    for label, eq in probe_defs:
        lines.append(f"- {label}: {render(eq)} — {probe_admission[label]}")
    lines.append("Generated TRAIN/HELD probes admit ZERO new primitives "
                 "(all 14 generated probes, 0 actions each); SYNTH2/SYNTH3 "
                 "are synthetic in the same style as SYNTH.")
    lines.append("")
    lines.append("## Per-probe results (bounty total per seed; forms = "
                 "distinct-form union across seeds)")
    lines.append("| probe | lexicon bounty | M0 bounty | lexicon forms | "
                 "M0 forms | shared |")
    lines.append("|---|---|---|---|---|---|")
    for plabel, _ in probe_defs:
        e = per_probe[plabel]
        lines.append(f"| {plabel} | {e['lexicon']['bounty_per_seed']} "
                     f"(mean {e['lexicon']['bounty_mean']:.1f}) | "
                     f"{e['m0']['bounty_per_seed']} "
                     f"(mean {e['m0']['bounty_mean']:.1f}) | "
                     f"{e['forms']['lexicon_union']} | "
                     f"{e['forms']['m0_union']} | "
                     f"{e['forms']['shared']} |")
    lines.append("")
    lines.append("## Overall")
    lines.append(f"- lexicon bounty per run: {overall['lexicon']['bounty_per_run']} "
                 f"(mean {overall['lexicon']['bounty_mean']:.1f})")
    lines.append(f"- M0 bounty per run: {overall['m0']['bounty_per_run']} "
                 f"(mean {overall['m0']['bounty_mean']:.1f})")
    lines.append(f"- distinct forms (union): lexicon "
                 f"{overall['forms']['lexicon_union']}, M0 "
                 f"{overall['forms']['m0_union']}, shared "
                 f"{overall['forms']['shared']}, lexicon-only "
                 f"{overall['forms']['lexicon_only']}, M0-only "
                 f"{overall['forms']['m0_only']}")
    lines.append(f"- new primitive step counts (all runs): lexicon "
                 f"{overall['lexicon']['new_primitive_counts']}, M0 "
                 f"{overall['m0']['new_primitive_counts']}")
    lines.append(f"- new macro step counts (all runs): lexicon "
                 f"{overall['lexicon']['new_macro_counts']}, M0 "
                 f"{overall['m0']['new_macro_counts']}")
    lines.append("")
    lines.append("## Per-run detail")
    for key in sorted(runs):
        l = runs[key]
        lines.append(f"- {key}: bounty={l['total_bounty']} "
                     f"per_round={l['bounty_per_round']} "
                     f"champ={l['champion']} "
                     f"distinct={l['champion_distinct']} "
                     f"new_prims={l['new_primitive_counts']} "
                     f"new_macros={l['new_macro_counts']} "
                     f"forms={l['distinct_forms_count']}")
    lines.append("")
    lines.append("## Cross-test (each champion on all 6 probes, 5 seeds each)")
    lines.append(f"Champions that crossed: {crossed_any or 'none'}")
    for key in sorted(xt):
        x = xt[key]
        if x["champion"] is None:
            lines.append(f"- {key}: no champion (stalled)")
            continue
        fracs = " ".join(f"{p}:{x['probes'][p]['forward_frac']}"
                         for p in XT_PROBES)
        lines.append(f"- {key} {x['champion']}: crossed={x['crossed']} {fracs}")
        for p in XT_PROBES:
            pr = x["probes"][p]
            if pr["fail_reason"]:
                lines.append(f"    {p}: {pr['fail_reason']}")
    lines.append("")
    lines.append("No verdict is declared here; bounty is a count only and "
                 "the record is a trajectory, not a judgment. "
                 "That judgment is Adrian's.")
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
