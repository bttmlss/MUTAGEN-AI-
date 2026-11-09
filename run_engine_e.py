#!/usr/bin/env python3
"""Engine E: calculus engine (2026-11-09, Muse-built after Claude timed out).

The loop learns to use calculus: DERIV_EXPAND / DERIV_MERGE / DERIV_LIFT
on 7 calculus anchor probes (CALC1-5 + CALC6 product-rule + CALC7
multi-derivative), ranked by calc_score, with a DiverseCalcBank whose
candidates are verified ON calculus probes (not on the 7 polynomial
gate probes, where a DERIV_EXPAND combo scores 0.0 fire rate because
there is nothing to differentiate).

calc_score = deriv_resolution_rate * (0.5 * real_pass_rate + 0.5 * shrink_rate)
  deriv_resolution_rate = fraction of probes whose final state has no Deriv
  real_pass_rate        = fraction of probes passing (forward + alive)
  shrink_rate           = fraction of probes whose final node count <= initial

Gate = forward + alive AND the Deriv resolved (no Deriv node left in the
final state) on ALL 7 calculus probes. A sequence that passes the probes
by working around the Derivs with polynomial moves is NOT eligible — it
has not used calculus. Ranking: calc_score DESC, then bounty DESC, then
punch DESC.

Writes engine_e_results.json.
Usage: EE_SEEDS=11,22,33 EE_ROUNDS=6 python3 run_engine_e.py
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
from run_calculus_probe import build_calc_probes
from run_macro_bank import batch

N_ROUNDS = int(os.environ.get("EE_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("EE_SEEDS", "11,22,33").split(",")]
RESULTS = os.path.join(HERE, os.environ.get("EE_OUT", "engine_e_results.json"))
CLONE_SIM = 0.9
BANK_MIN_FIRE = 0.5


def build_calc7():
    """7 calculus anchor probes as {label: Clone}."""
    probes = build_calc_probes()
    x, y = Var("x"), Var("y")
    # CALC6: product rule — d/dx((x^2+1)*(x+2)) + x.
    probes["CALC6"] = Add((Deriv("x", Mul((Add((Pow(x, 2), Const(1))),
                                           Add((x, Const(2)))))), x))
    # CALC7: multi-derivative — d/dx(x^3) + d/dx(x^2) + d/dy(y^3).
    probes["CALC7"] = Add((Deriv("x", Pow(x, 3)), Deriv("x", Pow(x, 2)),
                           Deriv("y", Pow(y, 3))))
    order = ["CALC1", "CALC2", "CALC3", "CALC4", "CALC5", "CALC6", "CALC7"]
    return {p: Clone(probes[p], p) for p in order}


CALC_ORDER = ["CALC1", "CALC2", "CALC3", "CALC4", "CALC5", "CALC6", "CALC7"]
CALC_SEEDS = {p: 1000 + 17 * i for i, p in enumerate(CALC_ORDER)}


def _has_deriv(e):
    return any(isinstance(n, Deriv) for _, n in preorder_nodes(e))


def evaluate_calc(seq, probes):
    """Evaluate a sequence on the 7 calculus probes. Returns the calc
    yardstick: pass rate, bounty, deriv resolution, shrink, calc_score."""
    per = {}
    for p in CALC_ORDER:
        eq = probes[p].equation
        tr = apply_sequence_fast(eq, list(seq), random.Random(CALC_SEEDS[p]),
                                 track_idx=True, illegal="skip",
                                 hard_stop=True, render_states=True)
        a = assess_trace(tr, list(seq))
        final = tr["states"][-1]
        per[p] = {"pass": bool(a["pass"]), "bounty": a["bounty"],
                  "kill": bool(a["kill"]), "changing": a["distinct"] - 1,
                  "macro": macro_fires(tr, seq),
                  "prefix": fired_prefix(tr),
                  "deriv_resolved": not _has_deriv(final),
                  "shrank": node_count(final) <= node_count(eq)}
    n = len(CALC_ORDER)
    calc_pass = sum(per[p]["pass"] for p in CALC_ORDER) / n
    deriv_res = sum(per[p]["deriv_resolved"] for p in CALC_ORDER) / n
    shrink = sum(per[p]["shrank"] for p in CALC_ORDER) / n
    calc_score = deriv_res * (0.5 * calc_pass + 0.5 * shrink)
    return {"seq": tuple(seq), "per": per,
            "gate": all(per[p]["pass"] and per[p]["deriv_resolved"] for p in CALC_ORDER),
            "calc_pass": calc_pass, "deriv_resolved": deriv_res,
            "shrink_rate": shrink, "calc_score": calc_score,
            "bounty": sum(per[p]["bounty"] for p in CALC_ORDER),
            "punch": sum(per[p]["changing"] for p in CALC_ORDER),
            "kills": sum(per[p]["kill"] for p in CALC_ORDER),
            "prefix": sorted((per[p]["prefix"] for p in CALC_ORDER), reverse=True)[2]}


def rank_calc(v):
    return (-v["calc_score"], -v["bounty"], -v["punch"], len(v["seq"]))


# ---------------------------------------------------------- DiverseCalcBank
_CALC_SIG_CACHE = {}


def calc_signature(combo, probes):
    """Behavior signature: final state of the combo on each calculus
    probe (2 seeds). Clones are combos that do the same thing on calc."""
    combo = tuple(combo)
    key = (combo, tuple(probes[p].equation for p in CALC_ORDER))
    res = _CALC_SIG_CACHE.get(key)
    if res is not None:
        return res
    out = []
    for i, p in enumerate(CALC_ORDER):
        eq = probes[p].equation
        for k in range(2):
            tr = apply_sequence_fast(eq, list(combo), random.Random(6000 + 31 * i + k),
                                     track_idx=True, illegal="skip", hard_stop=True,
                                     render_states=False)
            out.append(str(tr["states"][-1]))
    res = tuple(out)
    _CALC_SIG_CACHE[combo] = res
    return res


def _sim(a, b):
    return sum(x == y for x, y in zip(a, b)) / max(1, len(a))


class DiverseCalcBank(MacroBank):
    def __init__(self, cap=8, prefix="CALC"):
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
        sig = calc_signature(combo, self.probes)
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


def run_round_calc(base, probes, rng, rno, bank):
    k = 16 if rno == 1 else 12
    micro = [evaluate_calc(s, probes) for s in batch(base, rng, k, bank, "bank")]
    # Eligible = uses calculus (calc_score > 0: resolved at least one
    # Deriv). The strict all-7 gate is reported, not required for
    # selection — the loop improves calc_score gradually.
    elig = [v for v in micro if v["calc_score"] > 0]
    ok = sorted(elig, key=rank_calc)
    macro = []
    for par in ok[:4]:
        macro += [evaluate_calc(s, probes) for s in batch(par["seq"], rng, 2, bank, "bank")]
    allv = micro + macro
    cands = sorted([v for v in allv if v["calc_score"] > 0], key=rank_calc)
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
            "champ_calc_score": round(champ["calc_score"], 3) if champ else None,
            "champ_calc_pass": round(champ["calc_pass"], 3) if champ else None,
            "champ_bounty": champ["bounty"] if champ else None,
            "champ_punch": champ["punch"] if champ else None,
            "killed_variants": sum(1 for v in allv if v["kills"]), "banked": added,
            "bank_size": len(bank.entries)}, champ


def run_engine_e(seed, probes):
    bank = DiverseCalcBank()
    bank.probes = probes
    rng = random.Random(seed)
    # Seed the base in calculus territory: expand the Deriv first, then
    # do polynomial work. (Starting from M0, which contains no calculus
    # move, the loop never finds a calculus-using sequence in 6 rounds.)
    base, rounds = ("DERIV_EXPAND", "EXPAND_POW", "COLLECT"), []
    try:
        for r in range(1, N_ROUNDS + 1):
            rec, champ = run_round_calc(base, probes, rng, r, bank)
            rounds.append(rec)
            if champ:
                base = champ["seq"]
        # Final: the champion's per-probe table.
        final = evaluate_calc(base, probes)
        return {"seed": seed, "rounds": rounds, "final_champ": list(base),
                "final_per_probe": {p: {"pass": final["per"][p]["pass"],
                                        "bounty": final["per"][p]["bounty"],
                                        "deriv_resolved": final["per"][p]["deriv_resolved"]}
                                    for p in CALC_ORDER},
                "final_calc_pass": round(final["calc_pass"], 3),
                "final_calc_score": round(final["calc_score"], 3),
                "final_bounty": final["bounty"],
                "bank": bank.snapshot()}
    finally:
        bank.uninstall()


if __name__ == "__main__":
    probes = build_calc7()
    out = []
    for s in SEEDS:
        t0 = time.time()
        r = run_engine_e(s, probes)
        r["secs"] = round(time.time() - t0, 1)
        out.append(r)
        last = r["rounds"][-1]
        print(f"s={s} champ={r['final_champ']} calc_pass={r['final_calc_pass']} "
              f"calc_score={r['final_calc_score']} bounty={r['final_bounty']} "
              f"bank={len(r['bank'])} ({r['secs']}s)")
        print(f"   per-probe: { {p: (v['pass'], v['bounty']) for p, v in r['final_per_probe'].items()} }")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS}")
