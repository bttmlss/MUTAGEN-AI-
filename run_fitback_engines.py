#!/usr/bin/env python3
"""Run each engine's current champion line through its own fit-back slot.

Reads the EXISTING loop results (no loop is re-run, nothing is
modified) and prints a plain PASS / FAIL per engine:

  math      marketplace_results.json   (run_marketplace.py), m0 line
  code      code_loop_results.json     (code_loop.py)
  calculus  calc_loop_results.json     (calc_loop.py)
  physics   phys_loop_results.json     (phys_loop.py)

Champion line per engine
  math      the run's final_macro_champ, bank names expanded to moves.
            Only the m0 line: the reused M0 check judges against the m0
            base, so the l0 line cannot be judged fairly by it.
  code      the code loop's champion is a program, not a carried
            move-list. The fit-back line is the LAST round's advancing
            sequence (macro if the macro won, else the micro fallback),
            bank names expanded. CROSSOVER is a splice of two programs,
            not a move, so a last advance that is only CROSSOVER is
            NULL — not a stitched history with the splices dropped.
            Stitching earlier rounds onto that list is a different
            function than the one the loop promoted.
  calculus  the last round's base_next (the base after round 6).
  physics   the last round's base_next.

For calculus and physics (skip-policy engines) each line is judged TWICE:
  raw     the line exactly as the loop left it (the verdict that counts);
  pruned  the same line with its dead items removed. Under skip, a dead
          item changes nothing and draws no randomness, so pruning keeps
          every probe's trajectory; the pruned verdict shows whether the
          line's LIVE part fits back, which is a diagnostic, not the
          verdict.

Usage: PYTHONHASHSEED=0 python3 run_fitback_engines.py
           [--math-results FILE ...] [--out fitback_engines_results.json]
Exit code 0 always: a champion failing its own fit-back is a finding.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("PYTHONHASHSEED", "0")

import fitback_engines as fe                       # noqa: E402
from moves import expand_sequence                  # noqa: E402


def _load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def math_lines(files):
    out = []
    for fn in files:
        d = _load(fn)
        for r in d["runs"]:
            if r.get("line") != "m0":
                continue
            line = fe.resolve_line(r["final_macro_champ"], r.get("bank"))
            out.append({"source": fn, "seed": r["seed"], "line": line,
                        "note": f"final_macro_champ "
                                f"{list(r['final_macro_champ'])}"})
    return out


def code_lines():
    """One row per seed. The line is the last round's promoted sequence.
    A CROSSOVER-only promotion is not a replayable move-list: line is
    None and the row is a null, not a fail."""
    d = _load("code_loop_results.json")
    out = []
    for r in d["runs"]:
        last = r["records"][-1]
        via = last["advanced_via"]
        seq = (last["macro"]["champ_seq"] if via == "macro"
               else last["micro"]["champ_seq"] if via == "micro-fallback"
               else None)
        bank = last.get("loop_bank") or {}
        render = last.get("base_next")
        if not seq:
            out.append({"source": "code_loop_results.json", "seed": r["seed"],
                        "line": None,
                        "note": f"round {last['round']} advanced_via={via}; "
                                f"no promoted move-list. final program: {render}"})
            continue
        expanded = fe.resolve_line(seq, bank)
        if any(item == "CROSSOVER" for item in expanded):
            out.append({"source": "code_loop_results.json", "seed": r["seed"],
                        "line": None,
                        "note": f"round {last['round']} promoted {list(seq)}, "
                                f"which is a program splice, not a replayable "
                                f"move. final program: {render}"})
            continue
        out.append({"source": "code_loop_results.json", "seed": r["seed"],
                    "line": tuple(expanded),
                    "note": f"round {last['round']} {via} {list(expanded)}. "
                            f"final program: {render}"})
    return out


def moves_lines(fname, snap_key):
    d = _load(fname)
    out = []
    for r in d["runs"]:
        last = r["records"][-1]
        line = fe.resolve_line(last["base_next"], last.get(snap_key))
        out.append({"source": fname, "seed": r["seed"], "line": line,
                    "note": "last round base_next"})
    return out


def run_one(engine, row):
    line, seed = row["line"], row["seed"]
    if line is None:
        return {"engine": engine, "seed": seed, "source": row["source"],
                "note": row["note"], "line_len": None, "line": None,
                "verdict": "NULL", "reason": "NO_REPLAYABLE_LINE",
                "detail": row["note"]}
    kw = {"mini_seed": seed}
    if engine == "math":
        # the reused M0 check wants single moves from the real move set
        line = tuple(expand_sequence(list(line)))
        kw = {}
    elif engine == "physics":
        from phys_abc_tournament import phys_base_for_seed
        sp = fe._spec("physics")
        kw["orig"] = phys_base_for_seed(seed, sp["probes"], sp["expected"])
    verdict, reason, report = fe.fitback_engine_check(engine, line, **kw)
    rec = {"engine": engine, "seed": seed, "source": row["source"],
           "note": row["note"], "line_len": len(line), "line": list(line),
           "verdict": verdict, "reason": reason,
           "detail": report["checks"][-1][1] if report["checks"] else ""}
    if engine in ("calculus", "physics", "code") and verdict == "FAIL":
        pruned = fe.prune_dead(engine, line)
        if pruned and pruned != tuple(line):
            pk = dict(kw)
            pv, pr, prep = fe.fitback_engine_check(engine, pruned, **pk)
            rec["pruned"] = {"line_len": len(pruned), "verdict": pv,
                             "reason": pr,
                             "detail": prep["checks"][-1][1]
                             if prep["checks"] else ""}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math-results", nargs="*",
                    default=["marketplace_results.json"])
    ap.add_argument("--out", default="fitback_engines_results.json")
    args = ap.parse_args()

    plan = [("math", math_lines(args.math_results)),
            ("code", code_lines()),
            ("calculus", moves_lines("calc_loop_results.json",
                                     "bank_snapshot")),
            ("physics", moves_lines("phys_loop_results.json", "banked"))]
    results = []
    print("Per-engine fit-back: does each engine's best product fit back "
          "into the engine that made it?\n")
    for engine, rows in plan:
        for row in rows:
            rec = run_one(engine, row)
            results.append(rec)
            n = "—" if rec["line_len"] is None else f"{rec['line_len']:>2}"
            extra = "" if rec["verdict"] == "PASS" else " " + rec["reason"]
            print(f"{engine:9s} seed {rec['seed']:>2} ({n} items) "
                  f"{rec['verdict']}{extra}  [{rec['note']}]")
            if rec["verdict"] == "FAIL":
                print(f"{'':12s}{rec['detail']}")
            if "pruned" in rec:
                p = rec["pruned"]
                print(f"{'':12s}live part only ({p['line_len']} items): "
                      f"{p['verdict']}"
                      f"{'' if p['verdict'] == 'PASS' else ' ' + p['reason']}"
                      f" {p['detail']}")
    print("\nPER-ENGINE VERDICT (PASS only if every champion line passes; "
          "NULL if a line cannot be replayed and none failed):")
    summary = {}
    for engine, _ in plan:
        rs = [r for r in results if r["engine"] == engine]
        if not rs:
            summary[engine] = "NULL"
        elif any(r["verdict"] == "FAIL" for r in rs):
            summary[engine] = "FAIL"
        elif any(r["verdict"] != "PASS" for r in rs):
            summary[engine] = "NULL"
        else:
            summary[engine] = "PASS"
        n_pass = sum(r["verdict"] == "PASS" for r in rs)
        n_null = sum(r["verdict"] == "NULL" for r in rs)
        print(f"  {engine:9s} {summary[engine]}  "
              f"({n_pass}/{len(rs)} lines pass, {n_null} null)")
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
