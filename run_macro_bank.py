#!/usr/bin/env python3
"""Macro-bank run: design B (least bounty among gate-passers, gate =
forward+alive on EVERY probe) PLUS two additions:

  1. MACRO GATE: the champion must contain >= 1 macro that actually
     fires (all its singles execute and change the equation) on every
     probe. Ranking among eligible: total bounty ASC, then PUNCH DESC
     (new forms reached, i.e. distinct states - 1 summed over probes, so undo/cycle
     steps earn nothing: denser, more work per application), then fewer items.
  2. MACRO BANK: every round, alive variants (any bounty, macro or
     not, gate-passer or not) are mined for combos: the leading part of
     the expansion that fires densely on every probe. Longest candidates are verified on fresh
     seeds (macro_bank.verify_combo), the best are banked and installed
     into the vocabulary, so later variants can use a banked combo as one
     item. Complex multi-move sequences lose the min-bounty ranking but
     get compacted into a single macro that wins it.

Arms: base (design B as-is) | gate (macro gate, no bank) | bank (gate + bank).
Probes/seeds are design B's, but the gate is its 6-probe gate (no C6b wall: nothing combo-like fires densely on all 7, 0.4% of random combos); C6b is a held-out wall readout. Held-out: 8 generated probes
never used for selection or minting.
"""
import json, os, random, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from detectors import assess_trace
from fastmoves import apply_sequence_fast
from macro_bank import MacroBank, fired_prefix, macro_fires, mint, verify_combo
from moves import MACROS, NEW_MOVES, VOCAB, expand_sequence
from mutation import SEED_M0, Clone, macro_insert, point_edit
from run_design_b import PROBE_ORDER_6 as PROBE_ORDER, PROBE_TEST_SEEDS, build_probes

MACRO_MIN_PROBES = 3     # a macro counts as real if it fully fires on >= this many of the 6 probes
BANK_MIN_FIRE = 0.5      # banked combo must be DENSE+passing on >= this share of (probe, seed) applications
from expr import Add, Const, Mul, Pow, Var, node_count, normalize, validate
from mutation import seed_probe_clones

NAMES = ["dc", "ng", "lift", "dh", "wh", "wg"]


def _gen_probe(rng):
    v = lambda: Var(rng.choice(NAMES))
    def pair():
        a, b = v(), v()
        while b == a:
            b = v()
        return Add((a, b))
    kind = rng.choice([0, 1, 2])
    if kind == 0:
        terms = [Mul((pair(), Pow(pair(), 2)))]
    elif kind == 1:
        terms = [Mul((Const(rng.choice([2, 3])), pair(), Add((v(), Mul((Const(-1), v()))))))]
    else:
        terms = [Pow(pair(), 2)]
    a, b = v(), v()
    terms += [Mul((Const(2), a, b)), Mul((Const(-1), a, b))]
    if rng.random() < 0.5:
        terms.append(Pow(v(), 2))
    return normalize(Add(tuple(terms)))


def held_out_probes(n=8, seed=202):
    """n generated probes (never used for selection or minting), distinct
    from E0/E1/E2 and from every design-B probe."""
    used = {c.equation for c in build_probes().values()} | {c.equation for c in seed_probe_clones().values()}
    rng, out = random.Random(seed), []
    while len(out) < n:
        e = _gen_probe(rng)
        if e in used or not validate(e)[0] or node_count(e) < 8:
            continue
        used.add(e); out.append(e)
    return out

N_ROUNDS = int(os.environ.get("MB_ROUNDS", 6))


def propose(seq, rng, bank, arm):
    r = rng.random()
    names = list(bank.entries) if arm == "bank" else []
    if arm == "bank" and names and r >= 0.70:          # drop a banked combo in as ONE item
        s = list(seq); s.insert(rng.randrange(len(s) + 1), rng.choice(names)); return tuple(s)
    if arm == "bank" and names and r >= 0.55:          # swap an item for a banked combo
        s = list(seq); s[rng.randrange(len(s))] = rng.choice(names); return tuple(s)
    if r < 0.45:
        return point_edit(seq, rng)
    return macro_insert(seq, rng)


def batch(seq, rng, k, bank, arm):
    out, seen = [], {tuple(seq)}
    for _ in range(k):
        for _ in range(4):
            c = propose(seq, rng, bank, arm)
            if c not in seen:
                break
        if c not in seen:
            seen.add(c); out.append(c)
    return out


_EVAL_CACHE = {}
_NOCACHE = bool(os.environ.get("MUTAGEN_NOCACHE"))


def evaluate(seq, probes):
    """Cached wrapper (2026-11-07 speed pass). _evaluate_uncached is a pure
    function of: the sequence, what each item EXPANDS to right now (bank names
    like CRUNCH1 mean different combos in different runs), the probe equations,
    and the probe order. All of those are in the key, so a hit returns exactly
    what a fresh run would. Returns a fresh copy (callers add fields to it)."""
    if _NOCACHE:
        return _evaluate_uncached(seq, probes)
    seq = tuple(seq)
    key = (seq, tuple(tuple(MACROS[i]) if i in MACROS else None for i in seq),
           tuple((p, probes[p].equation) for p in PROBE_ORDER))
    v = _EVAL_CACHE.get(key)
    if v is None:
        if len(_EVAL_CACHE) > 300000:
            _EVAL_CACHE.clear()
        v = _EVAL_CACHE[key] = _evaluate_uncached(seq, probes)
    out = dict(v)
    out["per"] = {p: dict(x) for p, x in v["per"].items()}
    return out


def _evaluate_uncached(seq, probes):
    per = {}
    for p in PROBE_ORDER:
        tr = apply_sequence_fast(probes[p].equation, list(seq), random.Random(PROBE_TEST_SEEDS[p]),
                                 track_idx=True, hard_stop=True, render_states=False)
        a = assess_trace(tr, list(seq))
        per[p] = {"pass": a["pass"], "bounty": a["bounty"], "kill": a["kill"],
                  "changing": a["distinct"] - 1, "macro": macro_fires(tr, seq),
                  "prefix": fired_prefix(tr)}
    # New-move exception (2026-11-05 "reward valid sequences" fix): a
    # sequence whose EXPANDED singles contain a Batch 2/3 single only
    # has a site on 1 gate probe (SYNTH4), so its macro only needs to
    # fire on >=1 probe to count as real; otherwise the bar stays
    # MACRO_MIN_PROBES (3). The gate (forward+alive on all probes)
    # is unchanged.
    has_new = any(m in NEW_MOVES for m in expand_sequence(list(seq)))
    mg = 1 if has_new else MACRO_MIN_PROBES
    return {"seq": tuple(seq), "per": per,
            "gate": all(per[p]["pass"] for p in PROBE_ORDER),
            "macro_gate": sum(per[p]["macro"] >= 1 for p in PROBE_ORDER) >= mg,
            "bounty": sum(per[p]["bounty"] for p in PROBE_ORDER),
            "punch": sum(per[p]["changing"] for p in PROBE_ORDER),
            "prefix": sorted((per[p]["prefix"] for p in PROBE_ORDER), reverse=True)[MACRO_MIN_PROBES - 1],
            "kills": sum(per[p]["kill"] for p in PROBE_ORDER)}


def rank(v, arm):
    if arm == "base":
        return (v["bounty"], len(v["seq"]), -v["punch"])
    return (v["bounty"], -v["punch"], len(v["seq"]))


def run_round(base, probes, rng, rno, bank, arm):
    k = 16 if rno == 1 else 12
    micro = [evaluate(s, probes) for s in batch(base, rng, k, bank, arm)]
    elig = lambda v: v["gate"] and (arm == "base" or v["macro_gate"])
    ok = sorted([v for v in micro if elig(v)], key=lambda v: rank(v, arm))
    macro = []
    for par in ok[:4]:
        macro += [evaluate(s, probes) for s in batch(par["seq"], rng, 2, bank, arm)]
    allv = micro + macro
    cands = sorted([v for v in allv if elig(v)], key=lambda v: rank(v, arm))
    champ = cands[0] if cands else None
    added = []
    if arm == "bank":
        pool = []
        for v in allv:
            if v["kills"] == 0:   # alive everywhere; mined part = dense prefix that fires on >= MACRO_MIN_PROBES probes
                ex = expand_sequence(v["seq"])
                L = min(v["prefix"], len(ex))
                if L >= 3:
                    pool.append(tuple(ex[:L]))
        added = mint(pool, {p: probes[p] for p in PROBE_ORDER}, bank, rno, min_fire=BANK_MIN_FIRE)
    return {"round": rno, "variants": len(allv), "gate": sum(v["gate"] for v in allv),
            "eligible": len(cands), "champ": list(champ["seq"]) if champ else None,
            "champ_expanded_len": len(expand_sequence(champ["seq"])) if champ else None,
            "champ_bounty": champ["bounty"] if champ else None,
            "champ_punch": champ["punch"] if champ else None,
            "killed_variants": sum(1 for v in allv if v["kills"]), "banked": added,
            "bank_max_len": max((len(e["combo"]) for e in bank.entries.values()), default=0)}, champ


def held_out(seq, bank, held):
    ex = list(expand_sequence(seq)); res = []
    for pi, eq in enumerate(held):
        for k in range(5):
            tr = apply_sequence_fast(eq, list(seq), random.Random(990000 + 100 * pi + k), track_idx=True,
                                     hard_stop=True, render_states=False)
            a = assess_trace(tr, list(seq))
            res.append((a["pass"], a["kill"], a["changing_steps"], macro_fires(tr, seq) >= 1))
    out = {"champ_pass": st.mean(r[0] for r in res), "champ_kill": st.mean(r[1] for r in res),
           "champ_changing": st.mean(r[2] for r in res), "champ_macro_fires": st.mean(r[3] for r in res),
           "champ_expanded_len": len(ex)}
    hp = {f"H{i}": Clone(eq, f"H{i}") for i, eq in enumerate(held)}
    wall = {"C6b": build_probes()["C6b"]}
    out["bank_wall_fire"] = {n: round(verify_combo(e["combo"], wall)["fire_rate"], 2) for n, e in bank.entries.items()}
    out["bank_held_fire"] = {n: round(verify_combo(e["combo"], hp)["fire_rate"], 2) for n, e in bank.entries.items()}
    return out


def run(arm, seed, probes, held):
    bank = MacroBank()
    rng = random.Random(seed)
    base, rounds = tuple(SEED_M0), []
    try:
        for r in range(1, N_ROUNDS + 1):
            rec, champ = run_round(base, probes, rng, r, bank, arm)
            rounds.append(rec)
            if champ:
                base = champ["seq"]
        final = held_out(base, bank, held)
        return {"arm": arm, "seed": seed, "rounds": rounds, "final_champ": list(base),
                "bank": bank.snapshot(), "held_out": final}
    finally:
        bank.uninstall()


if __name__ == "__main__":
    probes = build_probes()
    held = held_out_probes()
    seeds = [int(x) for x in os.environ.get("MB_SEEDS", "11,22,33").split(",")]
    out = [run(a, s, probes, held) for s in seeds for a in ("base", "gate", "bank")]
    json.dump(out, open(os.path.join(HERE, "macro_bank_results.json"), "w"), indent=1)
    for r in out:
        last = r["rounds"][-1]; h = r["held_out"]
        print(f"{r['arm']:5s} s={r['seed']} champ={r['final_champ']} exp_len={h['champ_expanded_len']} "
              f"bank_max={last['bank_max_len']} eligible/round={[x['eligible'] for x in r['rounds']]} "
              f"held pass={h['champ_pass']:.2f} kill={h['champ_kill']:.2f} macro_fires={h['champ_macro_fires']:.2f}")
