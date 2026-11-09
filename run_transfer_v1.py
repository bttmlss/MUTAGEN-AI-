#!/usr/bin/env python3
"""TRANSFER yardstick: select for doing real work on shapes it has not seen.

Why (diagnosis, 2026-11-06):
  * The old held-out 'pass' was capped at ~0.78 by the measurement, not the
    model: 6 of 8 held probes are passed 5/5 by EVERY sequence (even MACRO2),
    H6 contains (lift - lift) (a degenerate zero factor, passed 0/5 by all
    real sequences) and the padding-only sequences (ADD_CANCEL, SPLIT_COEFF)
    score 1.00. So held 'pass' cannot move and it rewards padding.
  * Selection never sees an unseen shape: 7 fixed probes, least bounty.

Changes (nothing existing is modified; this file imports the old machinery):
  1. REAL progress: a step counts only if it changed the equation, is not a
     padding move (ADD_CANCEL, SPLIT_COEFF) and reached a never-visited form.
     real_pass = alive AND >= REAL_MIN real steps.
  2. FRESH shapes: every round draws new shapes (8 families) that were never
     used before; no fixed probe set in selection.
  3. SCREEN -> CONFIRM: candidates are screened on fresh batch A, the top few
     + incumbent are re-scored on fresh batch B; the champion is picked on B
     (kills the winner's curse). Rank = transfer DESC, mean real steps DESC,
     fewer items. Bounty / marketplace cost are not used.
  4. Banking verified on fresh shapes (not the 7 fixed probes).
  Eval: A = new shapes from the training families, B = UNSEEN families.
"""
import json, os, random, re, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from detectors import assess_trace
from expr import Add, Const, Mul, Pow, Var, node_count, normalize, render, validate
from fastmoves import apply_sequence_fast
from macro_bank import MacroBank, combo_ok_shape, verify_combo, MAX_COMBO
from moves import MACROS, NEW_MOVES, expand_sequence
from mutation import SEED_M0, Clone
from run_design_b import build_probes
import run_macro_bank as RMB

PADDING = {"ADD_CANCEL", "SPLIT_COEFF"}
REAL_MIN = 2
NAMES = ["dc", "ng", "lift", "dh", "wh", "wg", "a", "b", "c", "x", "y", "z"]


# ------------------------------------------------------------ real progress
def real_steps(tr):
    seen, n = {tr["states"][0]}, 0
    for i, s in enumerate(tr["steps"]):
        if i + 1 >= len(tr["states"]):
            break
        st_ = tr["states"][i + 1]
        if s["changed"] and s["move"] not in PADDING and st_ not in seen:
            n += 1
        seen.add(st_)
    return n


def apply_real(eq, seq, seed):
    tr = apply_sequence_fast(eq, list(seq), random.Random(seed), track_idx=True,
                             hard_stop=True, render_states=False)
    a = assess_trace(tr, list(seq))
    rs = real_steps(tr)
    return {"real_pass": bool((not a["kill"]) and rs >= REAL_MIN and a["final_changed"]),
            "kill": bool(a["kill"]), "real": rs}


def score(seq, shapes, seeds=2, base=7000):
    res = [apply_real(eq, seq, base + 31 * i + k) for i, eq in enumerate(shapes) for k in range(seeds)]
    return {"transfer": st.mean(r["real_pass"] for r in res),
            "kills": sum(r["kill"] for r in res),
            "mean_real": st.mean(r["real"] for r in res)}


# ------------------------------------------------------------ shape families
def _v(rng, used=()):
    while True:
        n = rng.choice(NAMES)
        if n not in used:
            return Var(n)

def _pair(rng):
    a = _v(rng); b = _v(rng, (a.name,)); return Add((a, b))

def _filler(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    t = [Mul((Const(2), a, b)), Mul((Const(-1), a, b))]
    if rng.random() < .5: t.append(Pow(_v(rng), 2))
    return t

def _quad(rng, lo=2, hi=7, neg=False):
    u = _v(rng); b = rng.randint(lo, hi) * (-1 if neg else 1)
    r, s = rng.randint(1, 4), rng.randint(1, 4)
    return Add((Pow(u, 2), Mul((Const(r + s) if not neg else Const(-(r + s)), u)), Const(r * s)))

# training families (the old probe kinds + the shapes the lexicon targets)
def F0(rng): return [Mul((_pair(rng), Pow(_pair(rng), 2)))] + _filler(rng)
def F1(rng): return [Mul((Const(rng.choice([2, 3])), _pair(rng), Add((_v(rng), Mul((Const(-1), _v(rng)))))))] + _filler(rng)
def F2(rng): return [Pow(_pair(rng), 2)] + _filler(rng)
def F3(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 2), Mul((Const(-1), Pow(b, 2)))] + _filler(rng)
def F4(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 3), Pow(b, 3)] + _filler(rng)
def F5(rng):
    a = _v(rng); b = _v(rng, (a.name,)); c = _v(rng, (a.name, b.name))
    return [Pow(Mul((a, b)), 2), Pow(Pow(c, 2), 2)] + _filler(rng)
def F6(rng): return [Mul((_quad(rng), _v(rng))), Pow(_pair(rng), 2)]
def F7(rng): return [Mul((Const(rng.choice([2, 3])), _pair(rng), _pair(rng))), Pow(_v(rng), 2)] + _filler(rng)
TRAIN = [F0, F1, F2, F3, F4, F5, F6, F7]

# UNSEEN families: different combinations / forms, never drawn in selection
def U0(rng): return [Mul((_pair(rng), _pair(rng), Pow(_pair(rng), 2)))] + _filler(rng)
def U1(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 3), Mul((Const(-1), Pow(b, 3))), Pow(_pair(rng), 2)]
def U2(rng): return [Mul((_quad(rng, neg=True), _v(rng))), Mul((_pair(rng), Pow(_pair(rng), 2)))]
def U3(rng): return [Mul((Pow(_pair(rng), 2), Pow(_pair(rng), 2)))] + _filler(rng)
def U4(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(Mul((a, b)), 3), Pow(_pair(rng), 2), Mul((_pair(rng), Add((_v(rng), Mul((Const(-1), _v(rng)))))))]
def U5(rng):
    a = _v(rng); b = _v(rng, (a.name,)); c = _v(rng, (a.name, b.name)); d = _v(rng, (a.name, b.name, c.name))
    return [Pow(a, 2), Mul((Const(-1), Pow(b, 2))), Pow(c, 3), Pow(d, 3), Mul((_quad(rng), _v(rng)))]
UNSEEN = [U0, U1, U2, U3, U4, U5]

_DEGEN = re.compile(r"\((\w+) - \1\)")

def draw_by_family(rng, fams, per, used):
    """per fresh shapes from EACH family -> list of lists (never reused)."""
    return [draw_shapes(rng, [f], per, used) for f in fams]


def score_fam(seq, groups, seeds=2, base=7000):
    """Worst-family transfer (min over families), then mean. A specialist that
    wins 3 families and fails 5 scores ~0 here; only a generalist scores high."""
    per = []; kills = 0; real = []
    for gi, shapes in enumerate(groups):
        res = [apply_real(eq, seq, base + 131 * gi + 31 * i + k) for i, eq in enumerate(shapes) for k in range(seeds)]
        per.append(st.mean(r["real_pass"] for r in res)); kills += sum(r["kill"] for r in res)
        real += [r["real"] for r in res]
    return {"transfer": min(per), "mean_tr": st.mean(per), "kills": kills, "mean_real": st.mean(real), "per": per}


def draw_shapes(rng, fams, n, used):
    out = []
    while len(out) < n:
        try:
            e = normalize(Add(tuple(rng.choice(fams)(rng))))
        except Exception:
            continue
        r = render(e)
        if e in used or not validate(e)[0] or node_count(e) < 8 or _DEGEN.search(r):
            continue
        used.add(e); out.append(e)
    return out


# ------------------------------------------------------------ transfer arm
def run_transfer(seed, rounds, used, rng_shapes_seed):
    bank = MacroBank(cap=8, prefix="TB")
    rng = random.Random(seed); srng = random.Random(rng_shapes_seed)
    base, log = tuple(SEED_M0), []
    try:
        for r in range(1, rounds + 1):
            A = draw_by_family(srng, TRAIN, 2, used)
            B = draw_by_family(srng, TRAIN, 3, used)
            cands = [tuple(base)] + RMB.batch(base, rng, 16, bank, "bank")
            scr = sorted(((score_fam(s, A), s) for s in cands),
                         key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
            kids = []
            for _, p in scr[:4]:
                kids += RMB.batch(p, rng, 2, bank, "bank")
            pool = [s for _, s in scr[:4]] + kids + [tuple(base)]
            pool = list(dict.fromkeys(pool))
            conf = sorted(((score_fam(s, B, seeds=2, base=9100), s) for s in pool),
                          key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
            champ_sc, champ = conf[0]
            inc_sc = next(sc for sc, s in conf if s == tuple(base))
            if not (champ_sc["transfer"] > inc_sc["transfer"] or champ == tuple(base)):
                pass
            if (champ_sc["transfer"], champ_sc["mean_tr"]) >= (inc_sc["transfer"], inc_sc["mean_tr"]):
                base = champ
            # bank: mint from the confirmed top (dense prefixes, verified on FRESH shapes)
            V = {f"V{i}": Clone(e, f"V{i}") for i, e in enumerate(sum(draw_by_family(srng, TRAIN, 1, used), []))}
            added = []
            for _, s in conf[:6]:
                ex = expand_sequence(list(s))
                for L in range(min(len(ex), MAX_COMBO), 2, -1):
                    c = tuple(ex[:L])
                    if not combo_ok_shape(c) or bank.known(c):
                        continue
                    v = verify_combo(c, V)
                    if v["kills"] == 0 and v["fire_rate"] >= v["min_fire"]:
                        nm = bank.add(c, v["punch"], v["fire_rate"], r)
                        if nm: added.append(nm)
                        break
            log.append({"round": r, "champ": list(base), "champ_conf": [champ_sc["transfer"], round(champ_sc["mean_tr"], 2)],
                        "inc_conf": [inc_sc["transfer"], round(inc_sc["mean_tr"], 2)], "banked": added})
        return base, bank, log
    except Exception:
        bank.uninstall(); raise


def run_old(seed, rounds, probes):
    bank = MacroBank(); rng = random.Random(seed); base = tuple(SEED_M0)
    for r in range(1, rounds + 1):
        _, champ = RMB.run_round(base, probes, rng, r, bank, "bank")
        if champ: base = champ["seq"]
    return base, bank


def evaluate_final(seq, EA, EB, old_held):
    ex = expand_sequence(list(seq))
    a, b = score(seq, EA, seeds=3, base=33000), score(seq, EB, seeds=3, base=44000)
    oh = RMB.held_out(seq, MacroBank(), old_held)["champ_pass"]
    return {"seq": list(seq), "exp_len": len(ex), "new_moves": sum(m in NEW_MOVES for m in ex),
            "A_inFamily": round(a["transfer"], 3), "B_unseenFamilies": round(b["transfer"], 3),
            "B_kills": b["kills"], "old_held_pass": round(oh, 3)}


if __name__ == "__main__":
    ROUNDS = int(os.environ.get("TR_ROUNDS", 12)); SEEDS = [int(x) for x in os.environ.get("TR_SEEDS", "11,22,33,44,55").split(",")]
    t0 = time.time()
    used = set(c.equation for c in build_probes().values())
    EA = draw_shapes(random.Random(1234), TRAIN, 24, used)
    EB = draw_shapes(random.Random(5678), UNSEEN, 24, used)
    old_held = RMB.held_out_probes(); probes = build_probes()
    ref = {"M0": SEED_M0, "padding_only": ("ADD_CANCEL", "SPLIT_COEFF"), "MACRO3": ("MACRO3",), "MACRO4": ("MACRO4",)}
    print("REFERENCE (new metric):")
    for n, s in ref.items(): print(f"  {n:13s}", evaluate_final(s, EA, EB, old_held))
    res = {"old": [], "transfer": []}
    for s in SEEDS:
        ob, obank = run_old(s, ROUNDS, probes)
        try: res["old"].append(evaluate_final(ob, EA, EB, old_held))
        finally: obank.uninstall()
        tb, tbank, log = run_transfer(s, ROUNDS, set(used), 900 + s)
        try:
            e = evaluate_final(tb, EA, EB, old_held); e["bank_with_new_move"] = sum(any(m in NEW_MOVES for m in expand_sequence(list(x["combo"]))) for x in tbank.entries.values()); e["bank_n"] = len(tbank.entries)
            res["transfer"].append(e)
        finally: tbank.uninstall()
        print(f"seed {s}: OLD  {res['old'][-1]}\n         TRANS {res['transfer'][-1]}", flush=True)
    for arm in res:
        for k in ("A_inFamily", "B_unseenFamilies", "old_held_pass", "exp_len", "new_moves"):
            print(f"{arm:9s} {k:17s} mean {st.mean(r[k] for r in res[arm]):.3f}  {[r[k] for r in res[arm]]}")
    json.dump(res, open(os.path.join(HERE, "transfer_results.json"), "w"), indent=1)
    print(f"{time.time()-t0:.0f}s")
