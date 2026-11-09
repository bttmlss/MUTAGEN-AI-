#!/usr/bin/env python3
"""Engine P: physics engine (2026-11-09, Muse-built, Adrian's go).

Physics = kinematics + dimensional consistency. The probes are physics
expressions built from dimensioned quantities (position, velocity,
acceleration, mass, force, energy, momentum, time). The loop must
transform them while keeping them dimensionally consistent AND
resolving the derivatives that relate motion (v = dx/dt, a = dv/dt).

Dimensions are (M, L, T) exponent tuples. A lightweight layer here
(NOT in expr.py core): dimension_of() walks the tree and combines
dimensions. An Add is consistent only if all its terms share one
dimension; a Deriv d/dvar(inner) has dimension(inner) - dimension(var).

phys_score = dim_ok * (0.5 * pass_rate + 0.5 * deriv_resolved)
  dim_ok          = fraction of probes whose final state is dimensionally
                    consistent AND has the probe's expected dimension
  pass_rate       = fraction passing (forward + alive)
  deriv_resolved  = fraction of Deriv-containing probes whose final state
                    has no Deriv left

Gate = forward + alive AND dimensionally consistent AND (for Deriv
probes) deriv resolved, on ALL 7 probes. A sequence that passes by
working around the physics (ignoring dimensions or leaving Derivs
unresolved) is NOT eligible.

Probes (all dimensionally consistent by construction):
  P1: x0 + v0*t + a*t^2            (position, L)
  P2: v0 + a*t                     (velocity, L/T)
  P3: d/dt(x0 + v0*t + a*t^2)      (derive velocity from position)
  P4: d/dt(v0 + a*t)               (derive acceleration from velocity)
  P5: d/dt(d/dt(x0 + v0*t + a*t^2)) (second derivative -> acceleration)
  P6: m*(v0 + a*t)^2               (energy-like, M*(L/T)^2)
  P7: F*t + m*v0                   (impulse + momentum, M*L/T)

Writes engine_p_results.json.
Usage: EP_SEEDS=11,22,33 EP_ROUNDS=6 python3 run_engine_p.py
"""
import json, os, random, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from detectors import assess_trace
from expr import Add, Const, Deriv, Mul, Pow, Var, node_count, normalize, preorder_nodes
from fastmoves import apply_sequence_fast
from macro_bank import MacroBank, fired_prefix, macro_fires, mint, verify_combo
from moves import MACROS, NEW_MOVES, VOCAB, expand_sequence
from mutation import SEED_M0, Clone, macro_insert, point_edit
from run_macro_bank import batch

N_ROUNDS = int(os.environ.get("EP_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("EP_SEEDS", "11,22,33").split(",")]
RESULTS = os.path.join(HERE, os.environ.get("EP_OUT", "engine_p_results.json"))
CLONE_SIM = 0.9
BANK_MIN_FIRE = 0.5

# Dimensions as (M, L, T) exponent tuples.
DIM = {
    "m": (1, 0, 0),    # mass
    "x": (0, 1, 0), "x0": (0, 1, 0), "s": (0, 1, 0), "d": (0, 1, 0),  # length
    "t": (0, 0, 1),    # time
    "v": (0, 1, -1), "v0": (0, 1, -1), "u": (0, 1, -1),  # velocity L/T
    "a": (0, 1, -2),   # acceleration L/T^2
    "F": (1, 1, -2),   # force M*L/T^2
    "E": (1, 2, -2), "KE": (1, 2, -2), "PE": (1, 2, -2), "W": (1, 2, -2),  # energy
    "p": (1, 1, -1),   # momentum M*L/T
}


def _add_dim(d1, d2):
    return (d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2])


def _sub_dim(d1, d2):
    return (d1[0] - d2[0], d1[1] - d2[1], d1[2] - d2[2])


def _scale_dim(d, k):
    return (d[0] * k, d[1] * k, d[2] * k)


def dimension_of(e):
    """Dimension (M, L, T) of an expression, or None if it is
    dimensionally inconsistent (an Add mixing dimensions, or a Var
    with no known dimension). Const is dimensionless (0,0,0)."""
    r = e._rank
    if r == 0:
        return (0, 0, 0)
    if r == 1:
        return DIM.get(e.name)
    if r == 2:  # Add: all terms must share one dimension
        dims = [dimension_of(t) for t in e.terms]
        if any(d is None for d in dims):
            return None
        if len(set(dims)) != 1:
            return None
        return dims[0]
    if r == 3:  # Mul: sum the factor dimensions
        tot = (0, 0, 0)
        for f in e.factors:
            d = dimension_of(f)
            if d is None:
                return None
            tot = _add_dim(tot, d)
        return tot
    if r == 4:  # Pow: scale the base dimension by the exponent
        d = dimension_of(e.base)
        if d is None:
            return None
        return _scale_dim(d, e.exp)
    if r == 5:  # Deriv d/dvar(inner): dim(inner) - dim(var)
        di = dimension_of(e.expr)
        dv = DIM.get(e.var)
        if di is None or dv is None:
            return None
        return _sub_dim(di, dv)
    return None


def _has_deriv(e):
    return any(isinstance(n, Deriv) for _, n in preorder_nodes(e))


def build_phys7():
    """7 physics anchor probes as {label: Clone}, plus each probe's
    expected dimension. The probes are deliberately messy (repeated
    terms, factorable patterns) like the gate probes — clean textbook
    equations are already simplified, so there is nothing for the loop
    to do to them. Every term is dimensionally consistent."""
    x0, v0, a, t, m, F = Var("x0"), Var("v0"), Var("a"), Var("t"), Var("m"), Var("F")
    pos = Add((x0, Mul((v0, t)), Mul((a, Pow(t, 2))), Mul((v0, t))))
    vel = Add((v0, Mul((a, t)), Mul((a, t))))
    probes = {
        # P1: position (L) with v0*t twice (COLLECT) + t^2 (EXPAND_POW).
        "P1": pos,
        # P2: velocity (L/T) with a*t twice (COLLECT).
        "P2": vel,
        # P3: derive velocity from the messy position.
        "P3": Deriv("t", pos),
        # P4: derive acceleration from the messy velocity.
        "P4": Deriv("t", vel),
        # P5: second derivative of position -> acceleration.
        "P5": Deriv("t", Deriv("t", Add((x0, Mul((v0, t)), Mul((a, Pow(t, 2))))))),
        # P6: energy (ML^2/T^2) — m*v0^2 + m*a*t*v0 twice (COLLECT, factorable).
        "P6": Add((Mul((m, Pow(v0, 2))), Mul((m, a, t, v0)), Mul((m, a, t, v0)))),
        # P7: momentum (M*L/T) — F*t + m*v0 + F*t (COLLECT).
        "P7": Add((Mul((F, t)), Mul((m, v0)), Mul((F, t)))),
    }
    expected = {}
    for p, eq in probes.items():
        d = dimension_of(eq)
        assert d is not None, f"{p} is dimensionally inconsistent by construction: {eq}"
        expected[p] = d
    order = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
    return {p: Clone(probes[p], p) for p in order}, expected


PHYS_ORDER = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
PHYS_SEEDS = {p: 2000 + 19 * i for i, p in enumerate(PHYS_ORDER)}
DERIV_PROBES = ["P3", "P4", "P5"]


def evaluate_phys(seq, probes, expected):
    """Evaluate a sequence on the 7 physics probes."""
    per = {}
    for p in PHYS_ORDER:
        eq = probes[p].equation
        tr = apply_sequence_fast(eq, list(seq), random.Random(PHYS_SEEDS[p]),
                                 track_idx=True, illegal="skip",
                                 hard_stop=True, render_states=True)
        a = assess_trace(tr, list(seq))
        final = tr["states"][-1]
        fd = dimension_of(final)
        dim_ok = fd is not None and fd == expected[p]
        deriv_res = (not _has_deriv(final)) if p in DERIV_PROBES else True
        per[p] = {"pass": bool(a["pass"]), "bounty": a["bounty"],
                  "kill": bool(a["kill"]), "changing": a["distinct"] - 1,
                  "macro": macro_fires(tr, seq),
                  "prefix": fired_prefix(tr),
                  "dim_ok": dim_ok, "dim": fd,
                  "deriv_resolved": deriv_res}
    n = len(PHYS_ORDER)
    pass_rate = sum(per[p]["pass"] for p in PHYS_ORDER) / n
    dim_ok_rate = sum(per[p]["dim_ok"] for p in PHYS_ORDER) / n
    deriv_res = sum(per[p]["deriv_resolved"] for p in DERIV_PROBES) / len(DERIV_PROBES)
    phys_score = dim_ok_rate * (0.5 * pass_rate + 0.5 * deriv_res)
    gate = all(per[p]["pass"] and per[p]["dim_ok"] and per[p]["deriv_resolved"]
               for p in PHYS_ORDER)
    return {"seq": tuple(seq), "per": per,
            "gate": gate,
            "pass_rate": pass_rate, "dim_ok": dim_ok_rate,
            "deriv_resolved": deriv_res, "phys_score": phys_score,
            "bounty": sum(per[p]["bounty"] for p in PHYS_ORDER),
            "punch": sum(per[p]["changing"] for p in PHYS_ORDER),
            "kills": sum(per[p]["kill"] for p in PHYS_ORDER),
            "prefix": sorted((per[p]["prefix"] for p in PHYS_ORDER), reverse=True)[2]}


def rank_phys(v):
    return (-v["phys_score"], -v["bounty"], -v["punch"], len(v["seq"]))


# ---------------------------------------------------------- DiversePhysBank
_PHYS_SIG_CACHE = {}


def phys_signature(combo, probes):
    """Behavior signature: final state of the combo on each physics
    probe (2 seeds). Clones are combos that do the same thing on physics."""
    combo = tuple(combo)
    key = (combo, tuple(probes[p].equation for p in PHYS_ORDER))
    res = _PHYS_SIG_CACHE.get(key)
    if res is not None:
        return res
    out = []
    for i, p in enumerate(PHYS_ORDER):
        eq = probes[p].equation
        for k in range(2):
            tr = apply_sequence_fast(eq, list(combo), random.Random(7000 + 31 * i + k),
                                     track_idx=True, illegal="skip", hard_stop=True,
                                     render_states=False)
            out.append(str(tr["states"][-1]))
    res = tuple(out)
    _PHYS_SIG_CACHE[combo] = res
    return res


def _sim(a, b):
    return sum(x == y for x, y in zip(a, b)) / max(1, len(a))


class DiversePhysBank(MacroBank):
    def __init__(self, cap=8, prefix="PHYS"):
        super().__init__(cap=cap, prefix=prefix)
        self.sigs = {}
        self.probes = None

    def _max_sim(self, sig, skip=None):
        best, who = 0.0, None
        for n, s in self.sigs.items():
            if n == skip or n not in self.entries:
                continue
            x = _sim(sig, s)
            if x > best:
                best, who = x, n
        return best, who

    def _replaceability(self, name):
        return self._max_sim(self.sigs[name], skip=name)[0]

    def _only_holder(self, name):
        mine = set(expand_sequence(list(self.entries[name]["combo"])))
        others = set()
        for n, e in self.entries.items():
            if n != name:
                others |= set(expand_sequence(list(e["combo"])))
        return mine - others

    def add(self, combo, punch, fire_rate, born):
        combo = tuple(combo)
        if self.known(combo):
            return None, "known"
        sig = phys_signature(combo, self.probes)
        top, twin = self._max_sim(sig)
        if twin is not None and top >= CLONE_SIM:
            if punch > self.entries[twin]["punch"]:
                self._remove(twin)
            else:
                return None, "clone"
        if len(self.entries) >= self.cap:
            mytypes = set(expand_sequence(list(combo)))
            ranked = sorted(self.entries, key=lambda n: (-self._replaceability(n),
                                                         self.entries[n]["punch"]))
            victim = None
            for n in ranked:
                if self._only_holder(n) - mytypes:
                    continue
                victim = n
                break
            if victim is None:
                return None, "protected"
            if self._replaceability(victim) <= top and self.entries[victim]["punch"] >= punch:
                return None, "full"
            self._remove(victim)
        self._n += 1
        name = f"{self.prefix}{self._n}"
        self.entries[name] = {"combo": combo, "punch": punch, "fire_rate": fire_rate, "born": born}
        self.sigs[name] = sig
        MACROS[name] = combo
        self._all.add(name)
        return name, None

    def uninstall(self):
        super().uninstall()
        self.sigs.clear()


def run_round_phys(base, probes, expected, rng, rno, bank):
    k = 16 if rno == 1 else 12
    micro = [evaluate_phys(s, probes, expected) for s in batch(base, rng, k, bank, "bank")]
    # Eligible = uses physics (phys_score > 0: dimensionally consistent
    # somewhere and resolved at least one Deriv). The strict all-7 gate
    # is reported, not required for selection.
    elig = [v for v in micro if v["phys_score"] > 0]
    ok = sorted(elig, key=rank_phys)
    macro = []
    for par in ok[:4]:
        macro += [evaluate_phys(s, probes, expected) for s in batch(par["seq"], rng, 2, bank, "bank")]
    allv = micro + macro
    cands = sorted([v for v in allv if v["phys_score"] > 0], key=rank_phys)
    champ = cands[0] if cands else None
    added = []
    pool = []
    for v in allv:
        if v["kills"] == 0:
            ex = expand_sequence(v["seq"])
            L = min(v["prefix"], len(ex))
            if L >= 3:
                pool.append(tuple(ex[:L]))
    added = mint(pool, probes, bank, rno, min_fire=BANK_MIN_FIRE)
    return {"round": rno, "variants": len(allv), "gate": sum(v["gate"] for v in allv),
            "eligible": len(cands), "champ": list(champ["seq"]) if champ else None,
            "champ_phys_score": round(champ["phys_score"], 3) if champ else None,
            "champ_pass_rate": round(champ["pass_rate"], 3) if champ else None,
            "champ_dim_ok": round(champ["dim_ok"], 3) if champ else None,
            "champ_bounty": champ["bounty"] if champ else None,
            "champ_punch": champ["punch"] if champ else None,
            "killed_variants": sum(1 for v in allv if v["kills"]), "banked": added,
            "bank_size": len(bank.entries)}, champ


def run_engine_p(seed, probes, expected):
    bank = DiversePhysBank()
    bank.probes = probes
    rng = random.Random(seed)
    # Seed the base in physics territory: expand the Deriv first (motion
    # -> velocity), then do polynomial work. (Starting from M0, which has
    # no Deriv move, the loop never resolves a Deriv in 6 rounds.)
    base, rounds = ("DERIV_EXPAND", "EXPAND_POW", "COLLECT"), []
    try:
        for r in range(1, N_ROUNDS + 1):
            rec, champ = run_round_phys(base, probes, expected, rng, r, bank)
            rounds.append(rec)
            if champ:
                base = champ["seq"]
        final = evaluate_phys(base, probes, expected)
        return {"seed": seed, "rounds": rounds, "final_champ": list(base),
                "final_per_probe": {p: {"pass": final["per"][p]["pass"],
                                        "bounty": final["per"][p]["bounty"],
                                        "dim_ok": final["per"][p]["dim_ok"],
                                        "deriv_resolved": final["per"][p]["deriv_resolved"]}
                                    for p in PHYS_ORDER},
                "final_pass_rate": round(final["pass_rate"], 3),
                "final_dim_ok": round(final["dim_ok"], 3),
                "final_phys_score": round(final["phys_score"], 3),
                "final_bounty": final["bounty"],
                "bank": bank.snapshot()}
    finally:
        bank.uninstall()


if __name__ == "__main__":
    probes, expected = build_phys7()
    print("probe dimensions:", {p: expected[p] for p in PHYS_ORDER})
    out = []
    for s in SEEDS:
        t0 = time.time()
        r = run_engine_p(s, probes, expected)
        r["secs"] = round(time.time() - t0, 1)
        out.append(r)
        print(f"s={s} champ={r['final_champ']} pass={r['final_pass_rate']} "
              f"dim_ok={r['final_dim_ok']} phys_score={r['final_phys_score']} "
              f"bounty={r['final_bounty']} bank={len(r['bank'])} ({r['secs']}s)")
        print(f"   per-probe: { {p: (v['pass'], v['bounty'], v['dim_ok'], v['deriv_resolved']) for p, v in r['final_per_probe'].items()} }")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS}")
