#!/usr/bin/env python3
"""Run each engine with fit-back promotion instead of blind advance.

The shipped loops are imported and their phase functions are called.
Only the advance changes: decide_promotion repairs the champion and
installs it only on PASS. The starting base is kept whenever the
champion does not fit.

Default is one seed and two rounds. A final base that moved must
pass fit-back. A final base that never moved is HELD: it is the
model the products were supposed to fit back into, not a failure.

Usage: PYTHONHASHSEED=0 python3 run_fitback_promote.py [--rounds 2]
           [--seed 11] [--out fitback_promote_results.json]
Exit code 0 when every engine ends PASS or HELD. Exit code 1 when
a promoted line does not pass its own fit-back.
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("PYTHONHASHSEED", "0")

import fitback_engines as fe                       # noqa: E402
import fitback_promote as fp                       # noqa: E402


def _row(rno, via, proposed, decision):
    return {"round": rno, "via": via,
            "proposed": None if proposed is None else list(proposed),
            "decision": decision["decision"], "reason": decision["reason"],
            "installed": list(decision["line"])}


def run_math(seed, rounds):
    import run_marketplace as mp
    from run_crunch import BASES, crunch_micro_champ
    from run_macro_bank import MacroBank, build_probes
    probes = build_probes()
    market = mp.Marketplace()
    bank = MacroBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    start = tuple(BASES["m0"])
    base = start
    rows = []
    try:
        for rno in range(1, rounds + 1):
            _, mc = mp.micro_phase(base, probes, rng, rno, bank, market)
            if mc is not None:
                crunch_micro_champ(mc, probes, bank, rno)
            _, mac = mp.macro_phase(probes, bank, market)
            if mac is not None:
                proposed, via = mac["seq"], "macro"
            elif mc is not None:
                proposed, via = mc["seq"], "micro-fallback"
            else:
                proposed, via = None, "none"
            decision = ({"decision": "KEEP", "reason": "NO_CHAMP", "line": base}
                        if proposed is None else
                        fp.decide_promotion("math", proposed, base,
                                            bank=bank.snapshot(),
                                            mini_seed=seed))
            base = tuple(decision["line"])
            rows.append(_row(rno, via, proposed, decision))
    finally:
        bank.uninstall()
    return start, base, rows


def run_code(seed, rounds):
    import code_loop as cl
    from code_bloat import generate_challenge
    from code_marketplace import CodeMarketplace
    prog = generate_challenge("C1", "mixed", seed)[0]
    held = generate_challenge("C1", "heldout_unused", 999)[0]
    market = CodeMarketplace()
    bank = cl.CodeLoopBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    start = ()
    installed = start
    rows = []
    for rno in range(1, rounds + 1):
        _, mc, _ = cl.micro_phase(prog, rng, rno, bank, market)
        if mc is not None:
            cl.crunch_micro_champ(mc, prog, held, bank, rno)
        _, mac, _ = cl.macro_phase(prog, bank, market)
        if mac is not None:
            proposed, via = mac["seq"], "macro"
        elif mc is not None:
            proposed, via = mc["seq"], "micro-fallback"
        else:
            proposed, via = None, "none"
        decision = ({"decision": "KEEP", "reason": "NO_CHAMP", "line": installed}
                    if proposed is None else
                    fp.decide_promotion("code", proposed, installed,
                                        bank=bank.snapshot(),
                                        mini_seed=seed))
        if decision["decision"] == "PROMOTE":
            prog = fe._apply_code(prog, decision["line"])[0]
        installed = tuple(decision["line"])
        rows.append(_row(rno, via, proposed, decision))
    return start, installed, rows


def run_calculus(seed, rounds):
    import calc_loop as cl
    from calc_marketplace import CalcMarketplace
    from run_engine_e import DiverseCalcBank, build_calc7
    probes = build_calc7()
    market = CalcMarketplace()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    rng = random.Random(seed)
    start = tuple(cl.BASE)
    base = start
    rows = []
    try:
        for rno in range(1, rounds + 1):
            _, mc = cl.micro_phase(base, probes, rng, rno, bank, market)
            if mc is not None:
                cl.crunch_calc_champ(mc, probes, bank, rno)
            mbase = tuple(mc["seq"]) if mc is not None else base
            _, mac, _ = cl.macro_phase(probes, bank, market, mbase)
            if mac is not None:
                proposed, via = mac["seq"], "macro"
            elif mc is not None:
                proposed, via = mc["seq"], "micro-fallback"
            else:
                proposed, via = None, "none"
            decision = ({"decision": "KEEP", "reason": "NO_CHAMP", "line": base}
                        if proposed is None else
                        fp.decide_promotion("calculus", proposed, base,
                                            bank=bank.snapshot(), orig=start,
                                            mini_seed=seed))
            base = tuple(decision["line"])
            rows.append(_row(rno, via, proposed, decision))
    finally:
        bank.uninstall()
    return start, base, rows


def run_physics(seed, rounds):
    import phys_loop as pl
    from phys_abc_tournament import phys_base_for_seed, phys_complexity_vector
    from phys_marketplace import PhysMarketplace
    from run_engine_p import DiversePhysBank, build_phys7
    probes, expected = build_phys7()
    market = PhysMarketplace()
    bank = DiversePhysBank(cap=pl.BANK_CAP, prefix="PHYS")
    bank.probes = probes
    rng = random.Random(seed)
    start = tuple(phys_base_for_seed(seed, probes, expected))
    base = start
    rows = []
    try:
        for rno in range(1, rounds + 1):
            _, mc = pl.micro_phase(base, probes, expected, rng, rno, market)
            if mc is not None:
                pl.crunch_phys_micro_champ(mc, probes, bank, rno)
                fat, fat_vec = tuple(mc["seq"]), mc["vector"]
            else:
                fat, fat_vec = base, phys_complexity_vector(base, probes, expected)
            _, mac, _ = pl.macro_phase(probes, expected, bank, market,
                                       fat, fat_vec)
            if mac is not None:
                proposed, via = mac["seq"], "macro"
            elif mc is not None:
                proposed, via = mc["seq"], "micro-fallback"
            else:
                proposed, via = None, "none"
            decision = ({"decision": "KEEP", "reason": "NO_CHAMP", "line": base}
                        if proposed is None else
                        fp.decide_promotion("physics", proposed, base,
                                            bank=bank.snapshot(), orig=start,
                                            mini_seed=seed))
            base = tuple(decision["line"])
            rows.append(_row(rno, via, proposed, decision))
    finally:
        bank.uninstall()
    return start, base, rows


def finish(engine, start, final, rows):
    """PASS if the installed line passes fit-back. HELD if it is
    still the starting base. FAIL if a moved line does not pass."""
    moved = tuple(final) != tuple(start)
    if not moved:
        status, reason, detail = "HELD", "UNCHANGED", "base never moved"
    else:
        kw = {}
        if engine == "physics":
            kw["orig"] = tuple(start)
        elif engine == "calculus":
            kw["orig"] = tuple(start)
        verdict, reason, report = fe.fitback_engine_check(engine, final, **kw)
        status = "PASS" if verdict == "PASS" else "FAIL"
        detail = report["checks"][-1][1] if report["checks"] else ""
    return {"engine": engine, "status": status, "reason": reason,
            "detail": detail, "start": list(start), "final": list(final),
            "promoted": sum(r["decision"] == "PROMOTE" for r in rows),
            "kept": sum(r["decision"] == "KEEP" for r in rows),
            "rounds": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default="fitback_promote_results.json")
    args = ap.parse_args()
    print(f"Fit-back promotion, seed {args.seed}, {args.rounds} rounds.\n")
    results = []
    for engine, fn in (("math", run_math), ("code", run_code),
                       ("calculus", run_calculus), ("physics", run_physics)):
        start, final, rows = fn(args.seed, args.rounds)
        rec = finish(engine, start, final, rows)
        results.append(rec)
        for row in rows:
            print(f"{engine:9s} r{row['round']} {row['via']:16s} "
                  f"{row['decision']:8s} {row['reason']}")
        print(f"{engine:9s} FINAL {rec['status']}  "
              f"promoted {rec['promoted']}/{len(rows)}  {rec['detail']}")
        print()
    bad = [r["engine"] for r in results if r["status"] == "FAIL"]
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump({"seed": args.seed, "rounds": args.rounds,
                   "results": results}, f, indent=1)
    print("wrote", args.out)
    if bad:
        print("FAIL:", ", ".join(bad))
        return 1
    print("every engine ended PASS or HELD")
    return 0


if __name__ == "__main__":
    sys.exit(main())
