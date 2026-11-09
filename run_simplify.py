#!/usr/bin/env python3
"""Simplification test: a secondary/external test on the SAME mutation
equation. The shipped loop rewards changing the equation and staying
alive (forward+alive) and, since the bounty flip, doing it with a
short cheap sequence. It never measures whether the equation itself
gets SMALLER. A short sequence can make a big equation (EXPAND_POW
blows it up); a long sequence can make a small one.

This test flips the direction. Take each gate probe, bloat it with
the expansion moves (EXPAND_POW / DISTRIBUTE, the same moves the
loop uses), then ask: can a sequence bring it back down to the
compact form? Same equation, same value, just smaller.

Score per (sequence, bloated probe):
  - nodes_in / nodes_out (node_count from expr.py)
  - shrink = (nodes_in - nodes_out) / nodes_in (fraction reduced)
  - alive: no kill (assess_trace)
  - value_ok: numeric check — the bloated input and the output
    evaluate to the same number at random variable assignments
    (an external check, independent of the program's own machinery)
  - reached_compact: nodes_out == nodes_compact (the original probe)

Sequences tested:
  - M0, the stock macros (MACRO2..MACRO12) as single items
  - the banked CYCLE macros and final champions from cycle_results.json
  - a hand-built simplifier [FACTOR, COLLECT, FACTOR_SQUARE, COLLECT]
  - a small search: propose variants from a FACTOR-heavy base,
    ranked by node reduction, to see if ANY sequence can simplify

Usage: python3 run_simplify.py
Writes simplify_results.json.
"""
import json, os, random, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from detectors import assess_trace
from expr import Add, Const, Deriv, Mul, Pow, Var, node_count
from fastmoves import apply_sequence_fast
from moves import MACROS, expand_sequence
from mutation import SEED_M0
from run_design_b import build_probes
from run_macro_bank import batch
from run_transfer import ALL_LEXICON

RESULTS = os.path.join(HERE, "simplify_results.json")
BLOAT_SEED = 12345
BLOAT_SEQS = [
    ['EXPAND_POW', 'DISTRIBUTE', 'DISTRIBUTE', 'DISTRIBUTE'],
    ['MACRO2', 'MACRO2', 'MACRO2'],
    ['EXPAND_POW', 'DISTRIBUTE', 'EXPAND_POW', 'DISTRIBUTE'],
]
SIMPLIFIER = ['FACTOR', 'COLLECT', 'FACTOR_SQUARE', 'COLLECT']
SEARCH_BASE = ('FACTOR', 'COLLECT')
SEARCH_K = 24


def eval_tree(e, vals):
    """Evaluate an expression tree directly (no render involved).
    The render has a precedence bug for -1*(sum) terms, so numeric
    checks must not go through the rendered string."""
    if isinstance(e, Const):
        return e.n
    if isinstance(e, Var):
        return vals[e.name]
    if isinstance(e, Pow):
        return eval_tree(e.base, vals) ** e.exp
    if isinstance(e, Mul):
        prod = 1
        for f in e.factors:
            prod *= eval_tree(f, vals)
        return prod
    if isinstance(e, Add):
        return sum(eval_tree(t, vals) for t in e.terms)
    if isinstance(e, Deriv):
        # d/dvar(E) evaluated numerically: differentiate symbolically,
        # then evaluate the result. (Calculus probe, 2026-11-07.)
        from expr import differentiate
        return eval_tree(differentiate(e.expr, e.var), vals)
    raise TypeError(f"not an expression: {e!r}")


def eval_numeric(eq, vals):
    """Evaluate an equation at a dict of variable values (tree-direct)."""
    return eval_tree(eq, vals)


def _var_names(e, out=None):
    if out is None:
        out = set()
    if isinstance(e, Var):
        out.add(e.name)
    elif isinstance(e, Add):
        for t in e.terms:
            _var_names(t, out)
    elif isinstance(e, Mul):
        for f in e.factors:
            _var_names(f, out)
    elif isinstance(e, Pow):
        _var_names(e.base, out)
    elif isinstance(e, Deriv):
        out.add(e.var)
        _var_names(e.expr, out)
    return out


def value_ok(eq_in, eq_out, n_trials=5, seed=999):
    """True if eq_in and eq_out agree numerically at random points."""
    names = sorted(_var_names(eq_in) | _var_names(eq_out))
    rng = random.Random(seed)
    for _ in range(n_trials):
        vals = {n: rng.randint(1, 4) for n in names}
        try:
            a, b = eval_numeric(eq_in, vals), eval_numeric(eq_out, vals)
        except Exception:
            return False
        if abs(a - b) > 1e-9:
            return False
    return True


def bloat(eq):
    """Expand a probe with the expansion moves; keep the biggest
    alive result. Returns (bloated_eq, nodes)."""
    n0 = node_count(eq)
    best = (n0, eq)
    for seq in BLOAT_SEQS:
        tr = apply_sequence_fast(eq, list(seq), random.Random(BLOAT_SEED),
                                 track_idx=True, illegal='skip', hard_stop=True, render_states=False)
        a = assess_trace(tr, list(seq))
        if a['kill']:
            continue
        n1 = node_count(tr['states'][-1])
        if n1 > best[0]:
            best = (n1, tr['states'][-1])
    return best


def run_seq(seq, eq):
    """Run a sequence on an equation (illegal='skip', the cycle's
    mode). Returns dict with the output, node counts, alive, value."""
    tr = apply_sequence_fast(eq, list(seq), random.Random(777),
                             track_idx=True, illegal='skip', hard_stop=True, render_states=False)
    a = assess_trace(tr, list(seq))
    out = tr['states'][-1]
    return {"out": out, "nodes_out": node_count(out), "kill": bool(a['kill']),
            "pass": bool(a['pass']), "value_ok": value_ok(eq, out)}


def main():
    t0 = time.time()
    probes = build_probes()
    order = ['SYNTH', 'SYNTH2', 'SYNTH3', 'SYNTH4', 'E0', 'E1', 'E2']
    # 1. Bloat the gate probes.
    bloated = {}
    for name in order:
        n_b, eq_b = bloat(probes[name].equation)
        bloated[name] = {"eq": eq_b, "nodes_bloated": n_b,
                         "nodes_compact": node_count(probes[name].equation)}
        print(f"bloat {name}: compact {bloated[name]['nodes_compact']} -> bloated {n_b} (x{n_b / bloated[name]['nodes_compact']:.1f})")
    # 2. Sequences to test. Banked CYCLE macros are not installed in
    # moves.MACROS (the cycle run uninstalled them), so every test
    # sequence is expanded to plain singles up front.
    cyc = json.load(open(os.path.join(HERE, "cycle_results.json")))
    cycle_macros = {}
    for r in cyc['runs']:
        for n, e in r['bank'].items():
            cycle_macros[n] = tuple(e['combo'])

    def to_singles(seq):
        out = []
        for item in seq:
            if item in cycle_macros:
                out.extend(cycle_macros[item])
            else:
                out.extend(expand_sequence([item]))
        return tuple(out)

    banked = []
    for r in cyc['runs']:
        for n, e in r['bank'].items():
            banked.append((n, tuple(e['combo'])))
    banked = list(dict.fromkeys(banked))
    finals = list(dict.fromkeys(tuple(r['final_macro_champ']) for r in cyc['runs']))
    stock = [(f"MACRO{i}", (f"MACRO{i}",)) for i in range(2, 13)]
    seqs = ([("M0", tuple(SEED_M0)), ("SIMPLIFIER", tuple(SIMPLIFIER))]
            + stock
            + [(f"BANKED-{n}", c) for n, c in banked]
            + [(f"FINAL-{f[0]}", f) for f in finals])
    seqs = [(label, to_singles(seq)) for label, seq in seqs]
    # 3. Test every sequence on every bloated probe.
    rows = []
    for label, seq in seqs:
        per = []
        for name in order:
            b = bloated[name]
            r = run_seq(seq, b['eq'])
            shrink = (b['nodes_bloated'] - r['nodes_out']) / b['nodes_bloated']
            per.append({"probe": name, "nodes_in": b['nodes_bloated'],
                        "nodes_out": r['nodes_out'], "shrink": round(shrink, 3),
                        "kill": r['kill'], "value_ok": r['value_ok'],
                        "reached_compact": r['nodes_out'] == b['nodes_compact']})
        rows.append({"seq": label, "expanded": list(seq),
                     "mean_shrink": round(st.mean(p['shrink'] for p in per), 3),
                     "mean_nodes_out": round(st.mean(p['nodes_out'] for p in per), 1),
                     "kills": sum(p['kill'] for p in per),
                     "value_ok_all": all(p['value_ok'] for p in per),
                     "reached_compact": sum(p['reached_compact'] for p in per),
                     "per": per})
    # 4. Search: can ANY proposed variant simplify? Propose from a
    # FACTOR-heavy base, rank by mean node reduction over the bloated
    # probes (alive only, value must hold).
    from run_transfer import TransferMacroBank
    bank = TransferMacroBank(cap=8, prefix="SIMP", spec_cap=4)
    rng = random.Random(4242)
    cands = [tuple(SEARCH_BASE)] + batch(SEARCH_BASE, rng, SEARCH_K, bank, "bank")
    search = []
    for s in cands:
        per = []
        ok = True
        for name in order:
            b = bloated[name]
            r = run_seq(s, b['eq'])
            if r['kill'] or not r['value_ok']:
                ok = False
                break
            per.append((b['nodes_bloated'] - r['nodes_out']) / b['nodes_bloated'])
        if ok:
            search.append({"seq": list(s), "expanded": list(expand_sequence(list(s))),
                           "mean_shrink": round(st.mean(per), 3)})
    search.sort(key=lambda d: -d['mean_shrink'])
    bank.uninstall()
    out = {"bloated": {n: {"nodes_bloated": b['nodes_bloated'], "nodes_compact": b['nodes_compact']}
                       for n, b in bloated.items()},
           "sequences": rows, "search_top": search[:8], "search_n": len(search)}
    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"\nwrote {RESULTS} in {time.time() - t0:.1f}s")
    print(f"{'seq':22s} {'mean_shrink':>11s} {'nodes_out':>9s} {'kills':>5s} {'value_ok':>8s} {'compact':>7s}")
    for r in sorted(rows, key=lambda d: -d['mean_shrink']):
        print(f"{r['seq']:22s} {r['mean_shrink']:11.3f} {r['mean_nodes_out']:9.1f} {r['kills']:5d} "
              f"{str(r['value_ok_all']):>8s} {r['reached_compact']:7d}/7")
    print("\nsearch top (by mean shrink):")
    for d in search[:8]:
        print(f"  {d['mean_shrink']:.3f}  {d['seq']}  expanded={d['expanded']}")


if __name__ == "__main__":
    main()
