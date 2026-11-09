#!/usr/bin/env python3
"""Raised-bar + many-equations run: the gate is forward+alive AND
complex on EVERY probe (bounty >= 1 per probe), with a kill on ANY
probe failing the gate outright. Ranking among gate-passers:
total bounty DESC, total distinct DESC, seq len ASC.

Why: the design-B champion (EXPAND_POW, SPLIT_COEFF), len 2, bounty 0,
crosses all 7 existing probes with distinct exactly 3, and passes
16/17 generated probes (only HELD[8] stops it, by stalling). Adding
more equations alone does NOT move off simple sequences — the simple
trick is shape-general. The bar is the minimum (distinct >= 3), so
simple sequences pass; the kill wall only bites wild, long traces.
This run raises the bar AND adds many equations: simple sequences
must fail the bar, wild ones must die on some equation.

Probe set (21 unique): the 7 existing probes (C6b gate wall + SYNTH +
SYNTH2 + SYNTH3 + E0 + E1 + E2) plus the generated probes from
multiprobe.make_probe_sets() (TRAIN + HELD), deduplicated by rendered
equation (TRAIN[0] is E0; HELD[0]/HELD[1] are E1/E2).

If ZERO variants pass the full gate, that is itself a result — the
gate is NOT lowered. The distribution of per-variant complex-probe
counts is recorded, so we can see how close variants get and which
probes are the hard ones.

Control: the design-B champion (EXPAND_POW, SPLIT_COEFF) is tested
directly on the full probe set; it MUST fail the raised gate
(distinct 3, complex False, bounty 0 on every probe).

No existing code is modified (RUN, not a build). Adapted from
run_design_b.py (variant generation + per-probe evaluation machinery).
"""

import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, "/home/hatch/workspace/anchorforge/claude_nx4/mutagen_nx")

from detectors import test_variant
from expr import Add, Const, Mul, Pow, Var, depth, node_count, normalize, render
from moves import VOCAB
from multiprobe import make_probe_sets
from mutation import (
    DONOR_D0,
    SEED_M0,
    Clone,
    MutationFunction,
    generate_batch,
    mutate,
    seed_probe_clones,
)
from test_lexicon import NEW_MOVES, synthetic_probe

RESULTS = os.path.join(HERE, "raised_bar_results.json")

LEXICON_BASE = ("SUM_CUBES", "EXPAND_POW", "DISTRIBUTE")
DESIGN_B_CHAMPION = ("EXPAND_POW", "SPLIT_COEFF")
N_ROUNDS = 4
SEED_LABELS = [11, 22, 33]
# Fixed test seed per probe, one per probe, recorded. First 7 match
# design-B exactly (C6b 510000 ... E2 570000); generated probes follow.
PROBE_ORDER_7 = ["C6b", "SYNTH", "SYNTH2", "SYNTH3", "E0", "E1", "E2"]
PROBE_ORDER = (PROBE_ORDER_7
               + ["TRAIN%d" % i for i in range(1, 7)]
               + ["HELD%d" % i for i in range(2, 10)])
PROBE_TEST_SEEDS = {p: 510000 + i * 10000
                    for i, p in enumerate(PROBE_ORDER)}
# Cross-test bases (5 fresh seeds per probe, champ_idx offset).
XT_BASES = {p: 910000 + i * 10000 for i, p in enumerate(PROBE_ORDER)}
N_PROBES = len(PROBE_ORDER)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


# ---- probes (verbatim constructions from run_design_b.py) ----
def _filler(n_terms, vars_per=6):
    terms, idx = [], 0
    for _ in range(n_terms):
        vs = []
        for _ in range(vars_per):
            vs.append(Var(f"f{idx}"))
            idx += 1
        terms.append(Mul(tuple(vs)))
    return terms


def c6b():
    """Gate wall (Part 1, C6b): (u^2+5u+6)^4 + filler, N=142.
    M0 gate-pass 0/10, FQ_first 10/10. NOT a kill wall (M0 kills 3/10;
    the other 7/10 fail via stall)."""
    u = Var("u")
    q = Add((Pow(u, 2), Mul((Const(5), u)), Const(6)))
    t = Pow(q, 4)
    return normalize(Add(tuple([t] + _filler(19, 6))))


def synth2():
    """From run_lexicon_line_extended (verbatim): DIFF_CUBES (x^3-y^3)
    + DIFF_SQUARES (z^2-w^2) + FACTOR_QUADRATIC (u^2+3u+2) in v*(...)."""
    x, y, z, w, u, v = Var("x"), Var("y"), Var("z"), Var("w"), Var("u"), Var("v")
    quad = Add((Pow(u, 2), Mul((Const(3), u)), Const(2)))
    return normalize(Add((
        Pow(x, 3), Mul((Const(-1), Pow(y, 3))),
        Pow(z, 2), Mul((Const(-1), Pow(w, 2))),
        Mul((quad, v)),
    )))


def synth3():
    """From run_lexicon_line_extended (verbatim): SUM_CUBES (dc^3+ng^3)
    + DIFF_SQUARES (lift^2-dh^2) + FACTOR_QUADRATIC (wg^2-5wg+6) in wh*(...)."""
    dc, ng, lift, dh, wh, wg = (Var(n) for n in
                                ("dc", "ng", "lift", "dh", "wh", "wg"))
    quad = Add((Pow(wg, 2), Mul((Const(-5), wg)), Const(6)))
    return normalize(Add((
        Pow(dc, 3), Pow(ng, 3),
        Pow(lift, 2), Mul((Const(-1), Pow(dh, 2))),
        Mul((quad, wh)),
    )))


def build_probes():
    """The 7 existing probes + the generated TRAIN/HELD probes,
    deduplicated by rendered equation. Returns (probes, composition)."""
    base = seed_probe_clones()
    probes = {
        "C6b": Clone(c6b(), "C6b"),
        "SYNTH": Clone(synthetic_probe(), "SYNTH"),
        "SYNTH2": Clone(synth2(), "SYNTH2"),
        "SYNTH3": Clone(synth3(), "SYNTH3"),
        "E0": base["E0"],
        "E1": base["E1"],
        "E2": base["E2"],
    }
    composition = {"existing_7": list(PROBE_ORDER_7), "generated": [],
                   "dropped_duplicates": []}
    seen_rendered = {probes[p].rendered(): p for p in probes}
    train, held = make_probe_sets()
    # train = [E0] + 6 generated; held = [E1, E2] + 8 generated.
    generated = ([("TRAIN%d" % i, train[i]) for i in range(1, 7)]
                 + [("HELD%d" % i, held[i]) for i in range(2, 10)])
    for label, eq in generated:
        rendered = render(eq)
        if rendered in seen_rendered:
            composition["dropped_duplicates"].append(
                {"label": label, "duplicate_of": seen_rendered[rendered]})
            continue
        seen_rendered[rendered] = label
        probes[label] = Clone(eq, label)
        composition["generated"].append(label)
    # Sanity: every probe in PROBE_ORDER exists exactly once.
    assert set(probes) == set(PROBE_ORDER), (
        set(PROBE_ORDER) - set(probes), set(probes) - set(PROBE_ORDER))
    return probes, composition


# ---- variant testing ----
def test_on_all(variant, probes):
    """Test one variant on ALL probes (fixed seed per probe).
    Raised gate: bounty == 1 on EVERY probe (pass AND complex);
    a kill on any probe fails the gate outright (bounty 0 there)."""
    per = {}
    for pname in PROBE_ORDER:
        t = test_variant(variant, probes[pname], PROBE_TEST_SEEDS[pname])
        per[pname] = {
            "forward": bool(t["forward"]),
            "kill": bool(t["kill"]),
            "complex": bool(t["complex"]),
            "pass": bool(t["pass"]),
            "bounty": t["bounty"],
            "distinct": int(t["distinct"]),
            "changing_steps": int(t["changing_steps"]),
            "total_steps": int(t["total_steps"]),
            "stopped": bool(t["stopped"]),
            "stopped_at": t["stopped_at"],
            "kill_reason": t["kill_reason"],
        }
    complex_count = sum(1 for p in PROBE_ORDER if per[p]["bounty"] == 1)
    pass_count = sum(1 for p in PROBE_ORDER if per[p]["pass"])
    killed_any = any(per[p]["kill"] for p in PROBE_ORDER)
    gate = complex_count == N_PROBES  # bounty 1 on every probe
    total_bounty = sum(per[p]["bounty"] for p in PROBE_ORDER)
    total_distinct = sum(per[p]["distinct"] for p in PROBE_ORDER)
    return {
        "label": variant.label,
        "parent": variant.parent,
        "seq": list(variant.seq),
        "seq_len": len(variant.seq),
        "expanded_len": len(variant.expanded),
        "per_probe": per,
        "gate_pass": gate,
        "complex_count": complex_count,
        "pass_count": pass_count,
        "killed_any": killed_any,
        "total_bounty": total_bounty,
        "total_distinct": total_distinct,
        "new_primitives": sorted(set(variant.seq) & set(NEW_MOVES)),
    }


def rank_key(v):
    """Most bounty first, then farthest, then shortest."""
    return (-v["total_bounty"], -v["total_distinct"], v["seq_len"])


def rank_key_fallback(v):
    """Closest to the gate first (most probes complex), then bounty,
    then distinct, then shortest."""
    return (-v["complex_count"], -v["total_bounty"],
            -v["total_distinct"], v["seq_len"])


def run_round(run_label, base_variant, probes, rng, round_no):
    """One micro->macro round. Champion = best-ranked gate-passer among
    all variants tested this round (micro + macro). If no gate-passer,
    the round stalls and the next round runs from the previous base."""
    k_micro = 16 if round_no == 1 else 12
    micro_batch = generate_batch(base_variant.seq, DONOR_D0, rng, k_micro,
                                 f"{run_label}~r{round_no}m")
    micro = [test_on_all(v, probes) for v in micro_batch]
    micro_gate = sorted([v for v in micro if v["gate_pass"]], key=rank_key)

    # Macro: mutate the micro gate-passers to k=8 mutants. If there
    # are none, fall back to the micro variants closest to the gate
    # (most probes complex) — they are NOT gate-passers and cannot
    # become champion via this round.
    macro = []
    if micro_gate:
        survivors = micro_gate
        macro_input = "micro gate-passers"
    else:
        survivors = sorted(micro, key=rank_key_fallback)[:8]
        macro_input = "micro closest-to-gate (fallback)"
    mutants = []
    if survivors:
        j = 0
        while len(mutants) < 8:
            ch = survivors[j % len(survivors)]
            donor = (survivors[(j + 1) % len(survivors)]["seq"]
                     if len(survivors) > 1 else list(base_variant.seq))
            new_seq = mutate(tuple(ch["seq"]), tuple(donor), rng)
            mutants.append(MutationFunction(
                seq=tuple(new_seq),
                label=f"{run_label}~r{round_no}M~m{len(mutants)}",
                parent=ch["label"]))
            j += 1
    macro = [test_on_all(v, probes) for v in mutants]
    macro_gate = sorted([v for v in macro if v["gate_pass"]], key=rank_key)

    all_gate = sorted(micro_gate + macro_gate, key=rank_key)
    champ = None
    champ_from = None
    if all_gate:
        top = all_gate[0]
        champ_from = ("macro" if top in macro_gate else "micro")
        for v in micro_batch + mutants:
            if v.label == top["label"] and list(v.seq) == top["seq"]:
                champ = v
                break

    def compact(vs):
        return [{"label": v["label"], "seq": v["seq"],
                 "total_bounty": v["total_bounty"],
                 "complex_count": v["complex_count"],
                 "total_distinct": v["total_distinct"],
                 "new_primitives": v["new_primitives"],
                 "per_probe": v["per_probe"]} for v in vs]

    def hist(vs):
        return {str(k): v for k, v in
                sorted(Counter(v["complex_count"] for v in vs).items())}

    def per_probe_complex(vs):
        return {p: sum(1 for v in vs if v["per_probe"][p]["bounty"] == 1)
                for p in PROBE_ORDER}

    all_variants = micro + macro
    round_dict = {
        "round": round_no,
        "base_label": base_variant.label,
        "base_seq": list(base_variant.seq),
        "micro": {
            "k": k_micro,
            "batch_size": len(micro_batch),
            "gate_pass_count": len(micro_gate),
            "gate_pass_rate": (len(micro_gate) / len(micro_batch)
                               if micro_batch else 0.0),
            "complex_count_hist": hist(micro),
            "max_complex_count": max((v["complex_count"] for v in micro),
                                     default=0),
            "killed_any_count": sum(1 for v in micro if v["killed_any"]),
            "per_probe_complex": per_probe_complex(micro),
            "variants": micro,
            "gate_passers_ranked": compact(micro_gate),
        },
        "macro": {
            "k": 8,
            "batch_size": len(mutants),
            "input": macro_input,
            "gate_pass_count": len(macro_gate),
            "gate_pass_rate": (len(macro_gate) / len(mutants)
                               if mutants else 0.0),
            "complex_count_hist": hist(macro),
            "max_complex_count": max((v["complex_count"] for v in macro),
                                     default=0),
            "killed_any_count": sum(1 for v in macro if v["killed_any"]),
            "per_probe_complex": per_probe_complex(macro),
            "variants": macro,
            "gate_passers_ranked": compact(macro_gate),
        },
        "round_complex_count_hist": hist(all_variants),
        "round_max_complex_count": max(
            (v["complex_count"] for v in all_variants), default=0),
        "round_killed_any_count": sum(1 for v in all_variants
                                      if v["killed_any"]),
        "champion": ({"label": champ.label, "seq": list(champ.seq),
                      "from": champ_from,
                      "total_bounty": all_gate[0]["total_bounty"],
                      "complex_count": all_gate[0]["complex_count"],
                      "total_distinct": all_gate[0]["total_distinct"],
                      "new_primitives": all_gate[0]["new_primitives"]}
                     if champ else None),
        "stalled": champ is None,
    }
    return round_dict, champ


def cross_test(champion, probes, champ_idx):
    """Champion on all probes, 5 fresh seeds each. Full trace kept for
    trial 0 per probe only. Reports forward AND complex (bounty) per
    probe, since the raised bar is complex, not just forward."""
    out = {}
    for pname in PROBE_ORDER:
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
                "complex": bool(tt["complex"]),
                "bounty": tt["bounty"],
                "pass": bool(tt["pass"]),
                "stopped": bool(tt["stopped"]),
                "stopped_at": tt["stopped_at"],
                "trace_len": len(tt["trace"]),
            }
            if t == 0:
                trial["trace"] = tt["trace"]
            trials.append(trial)
        fwd = sum(1 for x in trials if x["forward"])
        kills = sum(1 for x in trials if x["kill"])
        cmplx = sum(1 for x in trials if x["complex"] and x["pass"])
        out[pname] = {
            "forward_frac": f"{fwd}/5",
            "forward_count": fwd,
            "kill_count": kills,
            "complex_frac": f"{cmplx}/5",
            "complex_count": cmplx,
            "distinct_range": [min(x["distinct"] for x in trials),
                               max(x["distinct"] for x in trials)],
            "trials": trials,
        }
    crossed = all(out[p]["forward_count"] == 5 for p in out) and \
        all(out[p]["kill_count"] == 0 for p in out)
    raised_crossed = all(out[p]["complex_count"] == 5 for p in out) and \
        all(out[p]["kill_count"] == 0 for p in out)
    return {"champion": champion.label, "champion_seq": list(champion.seq),
            "crossed": crossed, "raised_crossed": raised_crossed,
            "probes": out}


def control_test(probes):
    """The design-B champion (EXPAND_POW, SPLIT_COEFF) on the full
    probe set, same fixed seeds. It MUST fail the raised gate."""
    champ = MutationFunction(seq=DESIGN_B_CHAMPION,
                             label="designB-champion-control")
    rec = test_on_all(champ, probes)
    rec["expected"] = ("fails raised gate: distinct 3, complex False, "
                       "bounty 0 on every probe")
    rec["gate_pass_expected"] = False
    return rec


def main():
    probes, composition = build_probes()
    probe_info = {p: {"rendered": probes[p].rendered(),
                      "nodes": node_count(probes[p].equation),
                      "depth": depth(probes[p].equation)}
                  for p in PROBE_ORDER}
    print("PROBES:", len(PROBE_ORDER), "nodes:",
          {p: probe_info[p]["nodes"] for p in PROBE_ORDER}, flush=True)
    print("COMPOSITION:", composition, flush=True)

    control = control_test(probes)
    print("CONTROL design-B champion: gate_pass=%s total_bounty=%s "
          "complex_count=%s (expected gate_pass=False, bounty=0)"
          % (control["gate_pass"], control["total_bounty"],
             control["complex_count"]), flush=True)

    doc = {
        "method": ("Raised-bar + many-equations: gate = bounty == 1 "
                   "(forward+alive AND complex) on EVERY probe in the "
                   "%d-probe set; a kill on any probe fails the gate. "
                   "Ranking among gate-passers: (total bounty DESC, total "
                   "distinct DESC, seq len ASC). 4 rounds micro->macro per "
                   "line per seed; micro k=16/12, macro k=8; variants from "
                   "generate_batch/mutate (mutation.py); each variant tested "
                   "on ALL probes with one fixed recorded seed per probe. "
                   "The gate is NOT lowered if zero variants pass."
                   % N_PROBES),
        "gate": ("per probe: pass AND complex (bounty == 1). Gate = "
                 "bounty == 1 on all %d probes. Kill on any probe = fail."
                 % N_PROBES),
        "probes": probe_info,
        "probe_composition": composition,
        "probe_test_seeds": PROBE_TEST_SEEDS,
        "probe_order": PROBE_ORDER,
        "bases": {"m0": list(SEED_M0), "lexicon": list(LEXICON_BASE)},
        "seeds": SEED_LABELS,
        "rng_seed_scheme": "30000 + line_idx*1000 + seed_label (m0 line_idx=0, lexicon=1)",
        "vocab": list(VOCAB),
        "ranking": ("(total_bounty DESC, total_distinct DESC, seq_len ASC) "
                    "among gate-passers"),
        "control_design_b_champion": control,
        "runs": {},
        "cross_test": {},
    }
    atomic_json(RESULTS, doc)

    runs = {}
    champions = {}
    champ_idx = 0
    xt = {}
    for line_idx, (llabel, lbase) in enumerate(
            (("m0", list(SEED_M0)), ("lexicon", list(LEXICON_BASE)))):
        for s_label in SEED_LABELS:
            run_label = f"{llabel.upper()}-{s_label}"
            rng_seed = 30000 + line_idx * 1000 + s_label
            rng = random.Random(rng_seed)
            base = MutationFunction(seq=tuple(lbase), label=run_label)
            rounds = []
            champ = None
            cur_base = base
            for n in range(1, N_ROUNDS + 1):
                r_dict, rc = run_round(run_label, cur_base, probes, rng, n)
                rounds.append(r_dict)
                if rc is not None:
                    champ = rc
                    cur_base = rc
                print(f"{run_label} R{n}: micro_gate="
                      f"{r_dict['micro']['gate_pass_count']}/"
                      f"{r_dict['micro']['batch_size']} "
                      f"macro_gate={r_dict['macro']['gate_pass_count']}/"
                      f"{r_dict['macro']['batch_size']} "
                      f"max_complex={r_dict['round_max_complex_count']} "
                      f"killed={r_dict['round_killed_any_count']} "
                      f"champ={r_dict['champion']['label'] if r_dict['champion'] else None} "
                      f"bounty={r_dict['champion']['total_bounty'] if r_dict['champion'] else None} "
                      f"len={len(r_dict['champion']['seq']) if r_dict['champion'] else None}",
                      flush=True)
            key = f"{llabel}|{s_label}"
            final = champ if champ is not None else base
            runs[key] = {
                "line": llabel,
                "seed_label": s_label,
                "rng_seed": rng_seed,
                "base_seq": list(lbase),
                "rounds": rounds,
                "champion": final.label,
                "champion_seq": list(final.seq),
                "champion_from_round": next(
                    (r["round"] for r in reversed(rounds)
                     if r["champion"] and r["champion"]["label"] == final.label),
                    None),
                "gate_pass_rates_micro": [r["micro"]["gate_pass_rate"]
                                          for r in rounds],
                "gate_pass_rates_macro": [r["macro"]["gate_pass_rate"]
                                          for r in rounds],
            }
            champions[key] = final
            xt[key] = cross_test(final, probes, champ_idx)
            print(f"  XT {key}: crossed={xt[key]['crossed']} "
                  f"raised_crossed={xt[key]['raised_crossed']} " +
                  " ".join(f"{p}:{xt[key]['probes'][p]['forward_frac']}/"
                           f"{xt[key]['probes'][p]['complex_frac']}"
                           for p in PROBE_ORDER), flush=True)
            champ_idx += 1
            doc["runs"] = runs
            doc["cross_test"] = xt
            atomic_json(RESULTS, doc)

    # ---- aggregates across all variants (for the verdict) ----
    all_variants = []
    for key, r in runs.items():
        for rnd in r["rounds"]:
            all_variants += rnd["micro"]["variants"] + rnd["macro"]["variants"]
    total = len(all_variants)
    gate_passers = [v for v in all_variants if v["gate_pass"]]
    killed = [v for v in all_variants if v["killed_any"]]
    complex_hist = {str(k): v for k, v in
                    sorted(Counter(v["complex_count"]
                                   for v in all_variants).items())}
    per_probe_complex = {p: sum(1 for v in all_variants
                                if v["per_probe"][p]["bounty"] == 1)
                         for p in PROBE_ORDER}
    per_probe_kill = {p: sum(1 for v in all_variants
                             if v["per_probe"][p]["kill"])
                      for p in PROBE_ORDER}
    per_probe_pass = {p: sum(1 for v in all_variants
                             if v["per_probe"][p]["pass"])
                      for p in PROBE_ORDER}
    # Kill rate by sequence-length bucket (does the wall bite the wild ones?).
    def bucket(v):
        n = v["seq_len"]
        return ("2-3" if n <= 3 else "4-6" if n <= 6 else "7-10"
                if n <= 10 else "11-20" if n <= 20 else "21+")
    buckets = {}
    for b in ("2-3", "4-6", "7-10", "11-20", "21+"):
        vs = [v for v in all_variants if bucket(v) == b]
        if vs:
            buckets[b] = {"n": len(vs),
                          "killed_any": sum(1 for v in vs if v["killed_any"]),
                          "gate_pass": sum(1 for v in vs if v["gate_pass"]),
                          "mean_complex_count": sum(v["complex_count"]
                                                    for v in vs) / len(vs)}
    doc["aggregates"] = {
        "total_variants": total,
        "gate_passers": len(gate_passers),
        "gate_pass_rate": len(gate_passers) / total if total else 0.0,
        "killed_any_count": len(killed),
        "killed_any_rate": len(killed) / total if total else 0.0,
        "complex_count_hist": complex_hist,
        "max_complex_count": max((v["complex_count"] for v in all_variants),
                                 default=0),
        "per_probe_complex": per_probe_complex,
        "per_probe_kill": per_probe_kill,
        "per_probe_pass": per_probe_pass,
        "kill_rate_by_seq_len_bucket": buckets,
        "gate_passer_seqs": [v["seq"] for v in gate_passers],
        "gate_passer_new_primitives": sorted(
            {m for v in gate_passers for m in v["new_primitives"]}),
    }
    atomic_json(RESULTS, doc)
    print("WROTE", RESULTS, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
