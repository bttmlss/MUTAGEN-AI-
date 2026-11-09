#!/usr/bin/env python3
"""Cycle run: the shipped marketplace-crunch loop (micro -> crunch ->
macro, least-total ranking, marketplace pricing) with the verified
transfer/lexicon fixes built in.

What "we have so far" (2026-11-06, verified):
  - illegal="skip" execution (run_transfer.apply_real): a sequence
    carrying a specialized move skips it on shapes without the
    pattern instead of halting with 0 steps.
  - TransferMacroBank (run_transfer): 4 of 8 slots reserved for
    combos containing a lexicon move (ALL_LEXICON = NEW_MOVES +
    Batch 1), so core macros cannot crowd them out.
  - Lexicon gate + punch (run_transfer banking loop): a lexicon
    combo needs fire_rate >= 1/|V| (never stricter than
    verify_combo's own min_fire), and gets eff_punch =
    len x max(1.0, fire_rate x |V|) so it is not evicted on
    measured punch alone.

What this runner does:
  - Same cycle as run_marketplace.py (6 rounds, lines m0/l0, seeds
    11/22/33/44/55, least-total ranking, marketplace pricing).
  - evaluate() with illegal="skip", and the macro-gate exception
    (fire on >=1 probe) extended from NEW_MOVES to ALL_LEXICON.
  - crunch() with the lexicon gate (1/|V|, |V| = gate probes) and
    the lexicon eff_punch subsidy, applied at the call site.
  - held-out readout with illegal="skip" for the champion.
  - No existing machinery file is modified. This runner imports
    the machinery and applies the fixes in its own functions.

The non-canceling filler fix does not apply here: the shipped
loop evaluates on the fixed gate probes, which carry no filler.

Usage: python3 run_cycle.py
Writes cycle_results.json.
"""
import json, os, random, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from detectors import assess_trace
from fastmoves import apply_sequence_fast
from macro_bank import (combo_ok_shape, fired_prefix, macro_fires,
                        verify_combo, MAX_COMBO, MIN_COMBO)
from marketplace import Marketplace
from moves import expand_sequence
from run_crunch import BASES, STOCK_MACROS
from run_design_b import build_probes
from run_macro_bank import (BANK_MIN_FIRE, MACRO_MIN_PROBES, PROBE_ORDER,
                            PROBE_TEST_SEEDS, batch, held_out_probes)
from run_transfer import ALL_LEXICON, TransferMacroBank, has_lexicon_move

N_ROUNDS = int(os.environ.get("CYCLE_ROUNDS", 6))
SEEDS = [int(x) for x in os.environ.get("CYCLE_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, "cycle_results.json")


def evaluate_skip(seq, probes):
    """run_macro_bank.evaluate, but with illegal="skip" and the
    macro-gate exception extended from NEW_MOVES to ALL_LEXICON."""
    per = {}
    for p in PROBE_ORDER:
        tr = apply_sequence_fast(probes[p].equation, list(seq), random.Random(PROBE_TEST_SEEDS[p]),
                                 track_idx=True, illegal="skip", hard_stop=True, render_states=False)
        a = assess_trace(tr, list(seq))
        per[p] = {"pass": a["pass"], "bounty": a["bounty"], "kill": a["kill"],
                  "changing": a["distinct"] - 1, "macro": macro_fires(tr, seq),
                  "prefix": fired_prefix(tr)}
    has_lex = any(m in ALL_LEXICON for m in expand_sequence(list(seq)))
    mg = 1 if has_lex else MACRO_MIN_PROBES
    return {"seq": tuple(seq), "per": per,
            "gate": all(per[p]["pass"] for p in PROBE_ORDER),
            "macro_gate": sum(per[p]["macro"] >= 1 for p in PROBE_ORDER) >= mg,
            "bounty": sum(per[p]["bounty"] for p in PROBE_ORDER),
            "punch": sum(per[p]["changing"] for p in PROBE_ORDER),
            "prefix": sorted((per[p]["prefix"] for p in PROBE_ORDER), reverse=True)[MACRO_MIN_PROBES - 1],
            "kills": sum(per[p]["kill"] for p in PROBE_ORDER)}


def evaluate_mp(seq, probes, market):
    """evaluate_skip + marketplace recording, avg_cost, profit, total."""
    v = evaluate_skip(seq, probes)
    market.record(seq)
    v["avg_cost"] = market.avg_cost(seq)
    v["profit"] = market.profit(v["bounty"], seq)
    v["total"] = market.total(v["bounty"], seq)
    return v


def rank_total(v):
    # Least total first; ties -> more punch, then fewer items.
    return (v["total"], -v["punch"], len(v["seq"]))


def crunch_transfer(micro_champ, probes, bank, rno):
    """run_crunch.crunch_micro_champ, but with the lexicon gate
    (1/|V|, never stricter than verify_combo's min_fire) and the
    lexicon eff_punch subsidy, applied at the call site."""
    seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(seq))
    L = min(micro_champ["prefix"], len(ex), MAX_COMBO)
    if L < MIN_COMBO:
        return {"name": None, "reason": f"prefix too short (L={L})",
                "candidate": None, "fire_rate": None, "punch": None}
    cand = tuple(ex[:L])
    if not combo_ok_shape(cand):
        return {"name": None,
                "reason": "shape rejected (padding/type/length)",
                "candidate": list(cand), "fire_rate": None, "punch": None}
    v = verify_combo(cand, {p: probes[p] for p in PROBE_ORDER})
    if v["kills"] > 0:
        return {"name": None, "reason": f"kill in verification ({v['kills']} kills)",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    n_v = len(PROBE_ORDER)
    is_lex = has_lexicon_move(cand)
    # Lexicon gate: 1/|V|, but never stricter than verify_combo's own
    # threshold (NEW_MOVES already get 1/7, which is more lenient
    # than 1/6; the gap this closes is Batch 1 at 0.5).
    min_fire = min(1.0 / n_v, v["min_fire"]) if is_lex else v.get("min_fire", BANK_MIN_FIRE)
    if v["fire_rate"] < min_fire:
        return {"name": None,
                "reason": f"fire_rate {v['fire_rate']:.2f} < {min_fire:.2f}",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    # Lexicon punch subsidy: len x max(1.0, fire_rate x |V|), as in
    # the transfer banking loop; core combos keep measured punch.
    eff_punch = (len(cand) * max(1.0, v["fire_rate"] * n_v)) if is_lex else v["punch"]
    name = bank.add(cand, eff_punch, v["fire_rate"], rno)
    if name is None:
        return {"name": None,
                "reason": "verified but not banked (already known / cap)",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(eff_punch, 2)}
    return {"name": name, "expansion": list(cand), "expanded_len": len(cand),
            "fire_rate": round(v["fire_rate"], 2), "punch": round(eff_punch, 2),
            "reason": None, "lexicon": bool(is_lex)}


def micro_phase(base, probes, rng, rno, bank, market):
    k = 16 if rno == 1 else 12
    variants = [evaluate_mp(s, probes, market) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_total)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase(probes, bank, market):
    """Single-macro variants only: one macro item each, stock + banked."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_mp((name,), probes, market) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_total)
    champ = cands[0] if cands else None
    return variants, champ


def held_out_skip(seq, bank, held):
    """run_macro_bank.held_out, but the champion is evaluated with
    illegal="skip" (the cycle's execution mode). Bank fire rates
    still use verify_combo (stop), as in the transfer framework."""
    ex = list(expand_sequence(seq)); res = []
    for pi, eq in enumerate(held):
        for k in range(5):
            tr = apply_sequence_fast(eq, list(seq), random.Random(990000 + 100 * pi + k), track_idx=True,
                                     illegal="skip", hard_stop=True, render_states=False)
            a = assess_trace(tr, list(seq))
            res.append((a["pass"], a["kill"], a["changing_steps"], macro_fires(tr, seq) >= 1))
    out = {"champ_pass": st.mean(r[0] for r in res), "champ_kill": st.mean(r[1] for r in res),
           "champ_changing": st.mean(r[2] for r in res), "champ_macro_fires": st.mean(r[3] for r in res),
           "champ_expanded_len": len(ex)}
    hp = {f"H{i}": __import__("mutation").Clone(eq, f"H{i}") for i, eq in enumerate(held)}
    wall = {"C6b": build_probes()["C6b"]}
    out["bank_wall_fire"] = {n: round(verify_combo(e["combo"], wall)["fire_rate"], 2) for n, e in bank.entries.items()}
    out["bank_held_fire"] = {n: round(verify_combo(e["combo"], hp)["fire_rate"], 2) for n, e in bank.entries.items()}
    return out


def run_line(line, seed, probes, held):
    market = Marketplace()
    bank = TransferMacroBank(cap=8, prefix="CYCLE", spec_cap=4)
    rng = random.Random(seed)
    base = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # 1. micro (free, rank by least total)
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno, bank, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_total": None,
                             "champ_punch": None, "champ_items": None,
                             "variants": len(micro_vars), "eligible": 0}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None, "punch": None}
            else:
                mseq = tuple(micro_champ["seq"])
                micro_rec = {"champ": list(mseq),
                             "champ_expanded_len": len(expand_sequence(list(mseq))),
                             "champ_bounty": micro_champ["bounty"],
                             "champ_avg_cost": round(micro_champ["avg_cost"], 2),
                             "champ_total": round(micro_champ["total"], 2),
                             "champ_punch": micro_champ["punch"],
                             "champ_items": len(mseq),
                             "variants": len(micro_vars),
                             "eligible": sum(1 for v in micro_vars
                                             if v["gate"] and v["macro_gate"])}
                # 2. crunch the micro champion's dense prefix
                crunch_rec = crunch_transfer(micro_champ, probes, bank, rno)
            # 3. macro (single macros only, rank by least total)
            macro_vars, macro_champ = macro_phase(probes, bank, market)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_expansion": None,
                             "champ_expanded_len": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_total": None,
                             "champ_punch": None, "champ_fires_probes": None,
                             "variants": len(macro_vars), "eligible": 0}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {"champ": mname,
                             "champ_expansion": list(expand_sequence([mname])),
                             "champ_expanded_len": len(expand_sequence([mname])),
                             "champ_bounty": macro_champ["bounty"],
                             "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                             "champ_total": round(macro_champ["total"], 2),
                             "champ_punch": macro_champ["punch"],
                             "champ_fires_probes": sum(
                                 1 for p in PROBE_ORDER
                                 if macro_champ["per"][p]["macro"] >= 1),
                             "variants": len(macro_vars),
                             "eligible": sum(1 for v in macro_vars
                                             if v["gate"] and v["macro_gate"])}
            # 4. advance
            if macro_champ is not None:
                base = (macro_champ["seq"][0],)
                via = "macro"
            elif micro_champ is not None:
                base = tuple(micro_champ["seq"])
                via = "micro-fallback"
            else:
                via = "none"
            rounds.append({"round": rno, "micro": micro_rec, "crunch": crunch_rec,
                           "macro": macro_rec, "base_next": list(base),
                           "advanced_via": via})
        final = held_out_skip(base, bank, held)
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_macro_champ": list(base), "bank": bank.snapshot(),
                "held_out": final, "final_prices": market.snapshot()}
    finally:
        bank.uninstall()


def main():
    t0 = time.time()
    probes = build_probes()
    held = held_out_probes()
    out = [run_line(line, s, probes, held) for s in SEEDS for line in ("m0", "l0")]
    json.dump({"method": {
        "rule": "least TOTAL (bounty + avg_cost) among gate-passers; champion must carry >=1 macro firing on >=3 of 6 gate probes (or >=1 if it carries a lexicon move); ties punch DESC, then fewer items",
        "cycle": "marketplace-crunch (micro -> crunch -> macro) with the transfer/lexicon fixes: illegal='skip' evaluation, TransferMacroBank (4 reserved lexicon slots), lexicon gate 1/|V| (never stricter than verify_combo), lexicon eff_punch subsidy",
        "gate_probes": list(PROBE_ORDER),
        "wall_readout": "C6b",
        "held_out_probes": 8,
        "rounds": N_ROUNDS, "seeds": SEEDS,
        "bases": {k: list(v) for k, v in BASES.items()},
        "crunch": "micro champion dense prefix, verified fire_rate>=lexicon-or-default min_fire, >=2 types, padding<=len//3, no kills; banked as CYCLE<n>, empty start, cap 8 (4 reserved lexicon)",
        "macro_phase": "single-macro variants only (stock + banked/crunched), ranked by least total",
        "note": "no existing machinery file modified; fixes applied in this runner only. Filler fix N/A (gate probes carry no filler).",
    }, "runs": out}, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out:
        h = r["held_out"]
        last = r["rounds"][-1]["macro"]
        bank_lex = sum(1 for e in r["bank"].values()
                       if any(m in ALL_LEXICON for m in expand_sequence(e["combo"])))
        print(f"{r['line']:3s} s={r['seed']} final_macro_champ={r['final_macro_champ']} "
              f"bank={sorted(r['bank'])} bank_lexicon={bank_lex} held pass={h['champ_pass']:.2f} "
              f"macro_fires={h['champ_macro_fires']:.2f} "
              f"last_macro_total={last['champ_total']} last_macro_bounty={last['champ_bounty']}")


if __name__ == "__main__":
    main()
