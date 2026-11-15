#!/usr/bin/env python3
"""Design B run (least bounty): rank variants by TOTAL BOUNTY ASCENDING
among gate-passers only. Gate = forward+alive on EVERY probe in the
set. No existing code is modified (RUN, not a build).

Probe set (7): C6b (a GATE wall, not a kill wall — see Part 1) +
SYNTH + SYNTH2 + SYNTH3 + E0 + E1 + E2. Part 1 found NO clean
kill-based hostile probe (best M0 kill rate 3/10), but C6b separates
cleanly BY THE GATE (M0 0/10, FQ_first 10/10), so it is included as
the 7th probe, labelled as a gate wall, so Part 2 can still test
whether the wall forces new-primitive use. The 6-probe gate (without
C6b) is also computed and reported as a secondary baseline, so the
6-probe result is recoverable.

Per-probe bounty is 0, 0.5, or 1 (detectors.py: 1 if pass AND complex,
0.5 if pass but simple). Total bounty = sum across the 7 probes (0-7,
in 0.5 steps). Ranking among
gate-passers: (total bounty ASC, sequence length ASC, total distinct
DESC). A variant can gate-pass with bounty < 7 (pass without complex).

Structure per (line, seed): 4 rounds micro->macro. Micro:
generate_batch(k=16 round 1, 12 later) from the current base; test
each variant on ALL 7 probes (one fixed recorded seed per probe).
Macro: mutate the micro survivors to k=8 mutants; test each on ALL 7
probes. Round champion = the least-bounty gate-passer among ALL
variants tested that round (micro + macro), with its phase recorded.
If a round has no gate-passer at all, it stalls and the next round
runs from the previous base (recorded). Cross-test: each run's final
champion on all 7 probes, 5 fresh seeds each.

Lines: M0 = (EXPAND_POW, DISTRIBUTE, COLLECT), L0 = (SUM_CUBES,
EXPAND_POW, DISTRIBUTE). Seeds for the variant-generation rng: 11,
22, 33. Same 16-item VOCAB, same forward+alive yardstick.
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import test_variant
from expr import Add, Call, Const, Mul, Pow, Var, depth, node_count, normalize, render
from moves import VOCAB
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

RESULTS = os.path.join(HERE, "design_b_results.json")
REPORT = os.path.join(HERE, "design_b_report.md")
EXTENDED_RESULTS = os.path.join(HERE, "lexicon_line_extended_results.json")

LEXICON_BASE = ("SUM_CUBES", "EXPAND_POW", "DISTRIBUTE")
N_ROUNDS = 4
SEED_LABELS = [11, 22, 33]
# Fixed test seed per probe (one seed per probe, recorded, same for
# every variant). Distinct from the cross-test bases below.
PROBE_TEST_SEEDS = {"C6b": 510000, "SYNTH": 520000, "SYNTH2": 530000,
                    "SYNTH3": 540000, "SYNTH4": 580000, "SYNTH5": 590000,
                    "E0": 550000, "E1": 560000,
                    "E2": 570000}
PROBE_ORDER = ["C6b", "SYNTH", "SYNTH2", "SYNTH3", "SYNTH4", "E0", "E1", "E2"]
PROBE_ORDER_6 = ["SYNTH", "SYNTH2", "SYNTH3", "SYNTH4", "SYNTH5", "E0", "E1", "E2"]
# Cross-test bases (5 fresh seeds per probe, champ_idx offset).
XT_BASES = {"C6b": 610000, "SYNTH": 620000, "SYNTH2": 630000,
            "SYNTH3": 640000, "SYNTH4": 680000, "SYNTH5": 690000,
            "E0": 650000, "E1": 660000, "E2": 670000}


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


# ---- probes (verbatim constructions) ----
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


def synth4():
    """SYNTH4 (2026-11-05, Batch 2 probe): the probe Batch 2's moves
    need. POW_PRODUCT on (a*b)^2 (power of a product) + POW_POW on
    (c^2)^2 (nested power, 2*2=4 <= MAX_EXP) + SUM_CUBES (d^3+e^3)
    + FACTOR_QUADRATIC (f^2+5f+6) in g*(...). Built so the new moves
    have a site on an equation he actually works on."""
    a, b, c, d, e, f, g = (Var(n) for n in ("a", "b", "c", "d", "e", "f", "g"))
    quad = Add((Pow(f, 2), Mul((Const(5), f)), Const(6)))
    return normalize(Add((
        Pow(Mul((a, b)), 2),
        Pow(Pow(c, 2), 2),
        Pow(d, 3), Pow(e, 3),
        Mul((quad, g)),
    )))


def synth5():
    """SYNTH5 (2026-11-09, exp probe): the probe the exp moves need.
    EXP_MERGE on exp(x)*exp(y) + EXP_SPLIT on exp(u+v) + EXP_POW on
    (exp(z))^2 + DISTRIBUTE on (u+v)*w. Built so the new moves have a
    site on an equation he actually works on, and so M0 still passes:
    EXPAND_POW and DISTRIBUTE fire, COLLECT stalls (2 changing steps,
    forward but simple, bounty 0.25)."""
    x, y, z, w, u, v = (Var(n) for n in ("x", "y", "z", "w", "u", "v"))
    return normalize(Add((
        Mul((Call("exp", (x,)), Call("exp", (y,)))),
        Call("exp", (Add((u, v)),)),
        Pow(Call("exp", (z,)), 2),
        Mul((Add((u, v)), w)),
        Pow(w, 2),
    )))


def build_probes():
    base = seed_probe_clones()
    probes = {
        "C6b": Clone(c6b(), "C6b"),
        "SYNTH": Clone(synthetic_probe(), "SYNTH"),
        "SYNTH2": Clone(synth2(), "SYNTH2"),
        "SYNTH3": Clone(synth3(), "SYNTH3"),
        "SYNTH4": Clone(synth4(), "SYNTH4"),
        "SYNTH5": Clone(synth5(), "SYNTH5"),
        "E0": base["E0"],
        "E1": base["E1"],
        "E2": base["E2"],
    }
    return probes


# ---- variant testing ----
def test_on_all(variant, probes, keep_final=False):
    """Test one variant on all 7 probes (fixed seed per probe).
    Returns per-probe summaries (no full trace) + aggregates."""
    per = {}
    # Union of both orders: the exp batch added SYNTH5 to PROBE_ORDER_6
    # but not to PROBE_ORDER, so iterating PROBE_ORDER alone left
    # `per` without SYNTH5 and the PROBE_ORDER_6 sums raised KeyError.
    # (Fix 2026-11-10, found while building the fit-back gate.)
    for pname in dict.fromkeys(list(PROBE_ORDER) + list(PROBE_ORDER_6)):
        t = test_variant(variant, probes[pname], PROBE_TEST_SEEDS[pname],
                         keep_final=keep_final)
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
        if keep_final:
            per[pname]["_final"] = t["_final"]
    gate = all(per[p]["pass"] for p in PROBE_ORDER)
    gate6 = all(per[p]["pass"] for p in PROBE_ORDER_6)
    total_bounty = sum(per[p]["bounty"] for p in PROBE_ORDER)
    total_bounty6 = sum(per[p]["bounty"] for p in PROBE_ORDER_6)
    total_distinct = sum(per[p]["distinct"] for p in PROBE_ORDER)
    return {
        "label": variant.label,
        "parent": variant.parent,
        "seq": list(variant.seq),
        "seq_len": len(variant.seq),
        "expanded_len": len(variant.expanded),
        "per_probe": per,
        "gate_pass": gate,
        "gate_pass_6": gate6,
        "total_bounty": total_bounty,
        "total_bounty_6": total_bounty6,
        "total_distinct": total_distinct,
        "new_primitives": sorted(set(variant.seq) & set(NEW_MOVES)),
    }


def rank_key(v):
    """Least bounty first; ties -> shorter sequence, then farther."""
    return (v["total_bounty"], v["seq_len"], -v["total_distinct"])


def rank_key_6(v):
    return (v["total_bounty_6"], v["seq_len"], -v["total_distinct"])


def run_round(run_label, base_variant, probes, rng, round_no):
    """One micro->macro round. Returns (round_dict, champion_variant
    or None). Champion = least-bounty gate-passer among all variants
    tested this round (micro + macro)."""
    k_micro = 16 if round_no == 1 else 12
    micro_batch = generate_batch(base_variant.seq, DONOR_D0, rng, k_micro,
                                 f"{run_label}~r{round_no}m")
    micro = [test_on_all(v, probes) for v in micro_batch]
    micro_gate = [v for v in micro if v["gate_pass"]]
    micro_gate_sorted = sorted(micro_gate, key=rank_key)
    micro_gate6 = [v for v in micro if v["gate_pass_6"]]
    micro_gate6_sorted = sorted(micro_gate6, key=rank_key_6)

    # Macro: mutate the micro survivors to k=8 mutants.
    macro = []
    if micro_gate_sorted:
        survivors = micro_gate_sorted
    else:
        # No gate-passers: fall back to micro variants that passed the
        # most probes (for the macro input only; they are NOT
        # gate-passers and cannot become champion via this round).
        # Rank by probes passed desc, then bounty asc.
        survivors = sorted(
            micro,
            key=lambda v: (-sum(1 for p in PROBE_ORDER if v["per_probe"][p]["pass"]),
                           v["total_bounty"], v["seq_len"]))[:8]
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
    macro_gate = [v for v in macro if v["gate_pass"]]
    macro_gate_sorted = sorted(macro_gate, key=rank_key)
    macro_gate6 = [v for v in macro if v["gate_pass_6"]]
    macro_gate6_sorted = sorted(macro_gate6, key=rank_key_6)

    # Champion: least-bounty gate-passer among micro+macro (7-probe).
    all_gate = sorted(micro_gate + macro_gate, key=rank_key)
    all_gate6 = sorted(micro_gate6 + macro_gate6, key=rank_key_6)
    champ = None
    champ_from = None
    if all_gate:
        top = all_gate[0]
        champ_from = ("macro" if top in macro_gate else "micro")
        # Recover the MutationFunction for the champion (by label+seq).
        for v in micro_batch + mutants:
            if v.label == top["label"] and list(v.seq) == top["seq"]:
                champ = v
                break
    champ6 = None
    if all_gate6:
        top6 = all_gate6[0]
        for v in micro_batch + mutants:
            if v.label == top6["label"] and list(v.seq) == top6["seq"]:
                champ6 = v
                break

    def compact(vs):
        return [{"label": v["label"], "seq": v["seq"],
                 "total_bounty": v["total_bounty"],
                 "total_bounty_6": v["total_bounty_6"],
                 "total_distinct": v["total_distinct"],
                 "new_primitives": v["new_primitives"],
                 "per_probe": v["per_probe"]} for v in vs]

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
            "gate_pass_6_count": len(micro_gate6),
            "gate_pass_6_rate": (len(micro_gate6) / len(micro_batch)
                                 if micro_batch else 0.0),
            "variants": micro,
            "gate_passers_ranked": compact(micro_gate_sorted),
        },
        "macro": {
            "k": 8,
            "batch_size": len(mutants),
            "input": ("micro gate-passers" if micro_gate_sorted
                      else "micro most-probes-passed (fallback)"),
            "gate_pass_count": len(macro_gate),
            "gate_pass_rate": (len(macro_gate) / len(mutants)
                               if mutants else 0.0),
            "gate_pass_6_count": len(macro_gate6),
            "gate_pass_6_rate": (len(macro_gate6) / len(mutants)
                                 if mutants else 0.0),
            "variants": macro,
            "gate_passers_ranked": compact(macro_gate_sorted),
        },
        "champion": ({"label": champ.label, "seq": list(champ.seq),
                      "from": champ_from,
                      "total_bounty": all_gate[0]["total_bounty"],
                      "total_distinct": all_gate[0]["total_distinct"],
                      "new_primitives": all_gate[0]["new_primitives"]}
                     if champ else None),
        "champion_6": ({"label": champ6.label, "seq": list(champ6.seq),
                        "total_bounty_6": all_gate6[0]["total_bounty_6"],
                        "total_distinct": all_gate6[0]["total_distinct"],
                        "new_primitives": all_gate6[0]["new_primitives"]}
                       if champ6 else None),
        "stalled": champ is None,
    }
    return round_dict, champ, champ6


def cross_test(champion, probes, champ_idx):
    """Champion on all 7 probes, 5 fresh seeds each. Full trace kept
    for trial 0 per probe only."""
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


def bounty_selected_champion_lengths():
    """Mean champion sequence length per line from the extended
    lexicon run (bounty-selected champions), for the compactness
    comparison. Returns {} if the file is absent."""
    if not os.path.exists(EXTENDED_RESULTS):
        return {}
    doc = json.load(open(EXTENDED_RESULTS))
    out = {}
    for line in ("lexicon", "m0"):
        lens = [len(r["champion_seq"]) for r in doc["runs"].values()
                if r["champion_seq"] and r["label"] ==
                ("L0" if line == "lexicon" else "M0")]
        if lens:
            out[line] = {"n": len(lens), "mean": sum(lens) / len(lens),
                         "min": min(lens), "max": max(lens), "lens": lens}
    return out


def main():
    probes = build_probes()
    probe_info = {p: {"rendered": probes[p].rendered(),
                      "nodes": node_count(probes[p].equation),
                      "depth": depth(probes[p].equation)}
                  for p in PROBE_ORDER}
    print("PROBES:", {p: probe_info[p]["nodes"] for p in PROBE_ORDER},
          flush=True)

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
            champ6 = None
            cur_base = base
            for n in range(1, N_ROUNDS + 1):
                r_dict, rc, rc6 = run_round(run_label, cur_base, probes,
                                            rng, n)
                rounds.append(r_dict)
                if rc is not None:
                    champ = rc
                    cur_base = rc
                if rc6 is not None:
                    champ6 = rc6
                print(f"{run_label} R{n}: micro_gate="
                      f"{r_dict['micro']['gate_pass_count']}/"
                      f"{r_dict['micro']['batch_size']} "
                      f"macro_gate={r_dict['macro']['gate_pass_count']}/"
                      f"{r_dict['macro']['batch_size']} "
                      f"champ={r_dict['champion']['label'] if r_dict['champion'] else None} "
                      f"bounty={r_dict['champion']['total_bounty'] if r_dict['champion'] else None} "
                      f"len={len(r_dict['champion']['seq']) if r_dict['champion'] else None}",
                      flush=True)
            key = f"{llabel}|{s_label}"
            # Final champion: the last round's champion (or the base if
            # no round ever produced one).
            final = champ if champ is not None else base
            final6 = champ6 if champ6 is not None else base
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
                "champion_6": final6.label,
                "champion_6_seq": list(final6.seq),
                "gate_pass_rates_micro": [r["micro"]["gate_pass_rate"]
                                          for r in rounds],
                "gate_pass_rates_macro": [r["macro"]["gate_pass_rate"]
                                          for r in rounds],
            }
            champions[key] = final
            xt[key] = cross_test(final, probes, champ_idx)
            print(f"  XT {key}: crossed={xt[key]['crossed']} " +
                  " ".join(f"{p}:{xt[key]['probes'][p]['forward_frac']}"
                           for p in PROBE_ORDER), flush=True)
            champ_idx += 1

    bounty_ref = bounty_selected_champion_lengths()

    doc = {
        "method": ("Design B: least-bounty selection among gate-passers. "
                   "Gate = forward+alive on EVERY probe in the 7-probe set "
                   "(C6b gate wall + SYNTH + SYNTH2 + SYNTH3 + E0 + E1 + "
                   "E2). Rank gate-passers by (total bounty ASC, seq len "
                   "ASC, total distinct DESC). 4 rounds micro->macro per "
                   "line per seed; micro k=16/12, macro k=8; variants from "
                   "generate_batch/mutate (mutation.py); each variant tested "
                   "on ALL probes with one fixed recorded seed per probe. "
                   "The 6-probe gate (without C6b) is also computed and "
                   "reported as a secondary baseline."),
        "part1": ("No clean kill-based hostile probe exists (best M0 kill "
                  "rate 3/10). C6b is a GATE wall: M0 gate-pass 0/10, "
                  "FQ_first 10/10. It is included as the 7th probe, "
                  "labelled as a gate wall, not a kill wall. See "
                  "hostile_probe_results.json."),
        "probes": probe_info,
        "probe_test_seeds": PROBE_TEST_SEEDS,
        "probe_order": PROBE_ORDER,
        "bases": {"m0": list(SEED_M0), "lexicon": list(LEXICON_BASE)},
        "seeds": SEED_LABELS,
        "rng_seed_scheme": "30000 + line_idx*1000 + seed_label (m0 line_idx=0, lexicon=1)",
        "vocab": list(VOCAB),
        "ranking": ("(total_bounty ASC, seq_len ASC, total_distinct DESC) "
                    "among gate-passers; 6-probe ranking uses total_bounty_6"),
        "runs": runs,
        "cross_test": xt,
        "bounty_selected_champion_lengths_reference": bounty_ref,
    }
    atomic_json(RESULTS, doc)
    print("WROTE", RESULTS, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
