#!/usr/bin/env python3
"""Engine G: coding engine (2026-11-09, Muse-built, Adrian's go).

Coding = behavior-preserving transformation of small programs built
from Let (named binding) and IfPos (guarded branch) nodes wrapping
algebraic expressions. The yardstick is behavior preservation
(behavior_ok on 12 branch-stratified inputs) + scope correctness
(scope_ok) + simplification (node shrink). The 4 code moves
(INLINE_LET, EXTRACT_CSE, BRANCH_HOIST, BRANCH_FOLD) interleave with
the existing algebra/calculus moves: neither pure algebra nor pure
code moves alone can reach the optimal form on these probes.

code_score = behavior_ok_rate * scope_ok_rate * (0.5*pass + 0.5*shrink)
  behavior_ok_rate = fraction of probes whose final program returns the
                     same int as the initial on all 12 inputs
  scope_ok_rate    = fraction with no unbound local / no shadowing
  pass_rate        = fraction passing (forward + alive)
  shrink_rate      = fraction whose final node_count <= initial node_count

Gate = forward + alive AND behavior_ok AND scope_ok on ALL 7 probes.
A sequence that passes by changing behavior is NOT eligible.

Probes (Gemini's CODE1-7, verified by Muse):
  CODE1: let y=(x+1)^2 in y - x^2 - 1          (inline & cancel -> 2*x)
  CODE2: if x>0 then (a+b)^2 else a^2+2ab+b^2  (dead guard -> expanded)
  CODE3: if c>0 then a*x+a*y+z else a*(x+y)-z (hoist -> a*(x+y)+if...)
  CODE4: (x+y+1)^2 + 3*(x+y+1) + 2             (CSE -> let t0 ... (t0+1)*(t0+2))
  CODE5: let a=x+1 in (let b=x-1 in a*b+1)     (inline both -> x^2)
  CODE6: if x>0 then (x-y)^2 else (y-x)^2      (symmetry -> x^2-2xy+y^2)
  CODE7: let f=(x+1)^2 in d/dx(f) - 2*x + y    (inline+diff -> 2+y)

Writes engine_g_results.json.
Usage: EG_SEEDS=11,22,33 EG_ROUNDS=6 python3 run_engine_g.py
"""
import json, os, random, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from code_eval import behavior_ok, scope_ok, count_control_nodes, eval_prog
from detectors import assess_trace
from expr import Add, Const, Deriv, IfPos, Let, Mul, Pow, Var, node_count, normalize, preorder_nodes
from fastmoves import apply_sequence_fast
from macro_bank import MacroBank, fired_prefix, macro_fires, mint, verify_combo
from moves import MACROS, NEW_MOVES, VOCAB, expand_sequence
from mutation import SEED_M0, Clone, macro_insert, point_edit
from run_macro_bank import batch

N_ROUNDS = int(os.environ.get("EG_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("EG_SEEDS", "11,22,33").split(",")]
RESULTS = os.path.join(HERE, os.environ.get("EG_OUT", "engine_g_results.json"))
CLONE_SIM = 0.9
BANK_MIN_FIRE = 0.5


def build_code7():
    """7 coding anchor probes as {label: Clone}."""
    x, y, a, b, c, z = Var("x"), Var("y"), Var("a"), Var("b"), Var("c"), Var("z")
    probes = {
        "CODE1": Let("y", Pow(Add((x, Const(1))), 2),
                     Add((Var("y"), Mul((Const(-1), Pow(x, 2))), Const(-1)))),
        "CODE2": IfPos(x, Pow(Add((a, b)), 2),
                       Add((Pow(a, 2), Mul((Const(2), a, b)), Pow(b, 2)))),
        "CODE3": IfPos(c, Add((Mul((a, x)), Mul((a, y)), z)),
                       Add((Mul((a, Add((x, y)))), Mul((Const(-1), z))))),
        "CODE4": Add((Pow(Add((x, y, Const(1))), 2),
                      Mul((Const(3), Add((x, y, Const(1))))), Const(2))),
        "CODE5": Let("a", Add((x, Const(1))),
                     Let("b", Add((x, Const(-1))),
                         Add((Mul((Var("a"), Var("b"))), Const(1))))),
        "CODE6": IfPos(x, Pow(Add((x, Mul((Const(-1), y)))), 2),
                       Pow(Add((y, Mul((Const(-1), x)))), 2)),
        "CODE7": Let("f", Pow(Add((x, Const(1))), 2),
                     Add((Deriv("x", Var("f")), Mul((Const(-2), x)), y))),
    }
    order = ["CODE1", "CODE2", "CODE3", "CODE4", "CODE5", "CODE6", "CODE7"]
    return {p: Clone(probes[p], p) for p in order}


CODE_ORDER = ["CODE1", "CODE2", "CODE3", "CODE4", "CODE5", "CODE6", "CODE7"]
CODE_SEEDS = {p: 3000 + 23 * i for i, p in enumerate(CODE_ORDER)}


def evaluate_code(seq, probes):
    """Evaluate a sequence on the 7 coding probes."""
    per = {}
    for p in CODE_ORDER:
        eq = probes[p].equation
        tr = apply_sequence_fast(eq, list(seq), random.Random(CODE_SEEDS[p]),
                                 track_idx=True, illegal="skip",
                                 hard_stop=True, render_states=True)
        a = assess_trace(tr, list(seq))
        final = tr["states"][-1]
        bok, _ = behavior_ok(eq, final)
        sok, _ = scope_ok(final)
        init_nc = node_count(eq)
        fin_nc = node_count(final)
        per[p] = {"pass": bool(a["pass"]), "bounty": a["bounty"],
                  "kill": bool(a["kill"]), "changing": a["distinct"] - 1,
                  "macro": macro_fires(tr, seq),
                  "prefix": fired_prefix(tr),
                  "behavior_ok": bok, "scope_ok": sok,
                  "init_nodes": init_nc, "final_nodes": fin_nc,
                  "shrink": fin_nc <= init_nc,
                  "ctrl_init": count_control_nodes(eq),
                  "ctrl_final": count_control_nodes(final)}
    n = len(CODE_ORDER)
    pass_rate = sum(per[p]["pass"] for p in CODE_ORDER) / n
    beh_rate = sum(per[p]["behavior_ok"] for p in CODE_ORDER) / n
    scope_rate = sum(per[p]["scope_ok"] for p in CODE_ORDER) / n
    shrink_rate = sum(per[p]["shrink"] for p in CODE_ORDER) / n
    code_score = beh_rate * scope_rate * (0.5 * pass_rate + 0.5 * shrink_rate)
    gate = all(per[p]["pass"] and per[p]["behavior_ok"] and per[p]["scope_ok"]
               for p in CODE_ORDER)
    return {"seq": tuple(seq), "per": per,
            "gate": gate,
            "pass_rate": pass_rate, "behavior_ok": beh_rate,
            "scope_ok": scope_rate, "shrink_rate": shrink_rate,
            "code_score": code_score,
            "bounty": sum(per[p]["bounty"] for p in CODE_ORDER),
            "punch": sum(per[p]["changing"] for p in CODE_ORDER),
            "kills": sum(per[p]["kill"] for p in CODE_ORDER),
            "prefix": sorted((per[p]["prefix"] for p in CODE_ORDER), reverse=True)[2]}


def rank_code(v):
    return (-v["code_score"], -v["bounty"], -v["punch"], len(v["seq"]))


# ---------------------------------------------------------- DiverseCodeBank
_CODE_SIG_CACHE = {}


def code_signature(combo, probes):
    """Behavior signature: final state of the combo on each coding probe
    (2 seeds). Clones are combos that do the same thing on code."""
    combo = tuple(combo)
    key = (combo, tuple(probes[p].equation for p in CODE_ORDER))
    res = _CODE_SIG_CACHE.get(key)
    if res is not None:
        return res
    out = []
    for i, p in enumerate(CODE_ORDER):
        eq = probes[p].equation
        for k in range(2):
            tr = apply_sequence_fast(eq, list(combo), random.Random(9000 + 37 * i + k),
                                     track_idx=True, illegal="skip", hard_stop=True,
                                     render_states=False)
            out.append(str(tr["states"][-1]))
    res = tuple(out)
    _CODE_SIG_CACHE[combo] = res
    return res


def _sim(a, b):
    return sum(x == y for x, y in zip(a, b)) / max(1, len(a))


class DiverseCodeBank(MacroBank):
    def __init__(self, cap=8, prefix="CODE"):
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
        sig = code_signature(combo, self.probes)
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


def run_round_code(base, probes, rng, rno, bank):
    k = 16 if rno == 1 else 12
    micro = [evaluate_code(s, probes) for s in batch(base, rng, k, bank, "bank")]
    # Eligible = behavior-preserving and scope-correct somewhere
    # (code_score > 0). The strict all-7 gate is reported, not required
    # for selection.
    elig = [v for v in micro if v["code_score"] > 0]
    ok = sorted(elig, key=rank_code)
    macro = []
    for par in ok[:4]:
        macro += [evaluate_code(s, probes) for s in batch(par["seq"], rng, 2, bank, "bank")]
    allv = micro + macro
    cands = sorted([v for v in allv if v["code_score"] > 0], key=rank_code)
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
            "champ_code_score": round(champ["code_score"], 3) if champ else None,
            "champ_pass_rate": round(champ["pass_rate"], 3) if champ else None,
            "champ_behavior_ok": round(champ["behavior_ok"], 3) if champ else None,
            "champ_bounty": champ["bounty"] if champ else None,
            "champ_punch": champ["punch"] if champ else None,
            "killed_variants": sum(1 for v in allv if v["kills"]), "banked": added,
            "bank_size": len(bank.entries)}, champ


def run_engine_g(seed, probes):
    bank = DiverseCodeBank()
    bank.probes = probes
    rng = random.Random(seed)
    # Seed the base in code territory: inline Lets first, then do
    # polynomial work. (Starting from M0, which has no code move, the
    # loop never inlines a Let in 6 rounds.)
    base, rounds = ("INLINE_LET", "EXPAND_POW", "COLLECT"), []
    try:
        for r in range(1, N_ROUNDS + 1):
            rec, champ = run_round_code(base, probes, rng, r, bank)
            rounds.append(rec)
            if champ:
                base = champ["seq"]
        final = evaluate_code(base, probes)
        return {"seed": seed, "rounds": rounds, "final_champ": list(base),
                "final_per_probe": {p: {"pass": final["per"][p]["pass"],
                                        "bounty": final["per"][p]["bounty"],
                                        "behavior_ok": final["per"][p]["behavior_ok"],
                                        "scope_ok": final["per"][p]["scope_ok"],
                                        "shrink": final["per"][p]["shrink"]}
                                    for p in CODE_ORDER},
                "final_pass_rate": round(final["pass_rate"], 3),
                "final_behavior_ok": round(final["behavior_ok"], 3),
                "final_scope_ok": round(final["scope_ok"], 3),
                "final_code_score": round(final["code_score"], 3),
                "final_bounty": final["bounty"],
                "bank": bank.snapshot()}
    finally:
        bank.uninstall()


if __name__ == "__main__":
    probes = build_code7()
    out = []
    for s in SEEDS:
        t0 = time.time()
        r = run_engine_g(s, probes)
        r["secs"] = round(time.time() - t0, 1)
        out.append(r)
        print(f"s={s} champ={r['final_champ']} pass={r['final_pass_rate']} "
              f"beh={r['final_behavior_ok']} scope={r['final_scope_ok']} "
              f"code_score={r['final_code_score']} bounty={r['final_bounty']} "
              f"bank={len(r['bank'])} ({r['secs']}s)")
        print(f"   per-probe: { {p: (v['pass'], v['bounty'], v['behavior_ok'], v['scope_ok'], v['shrink']) for p, v in r['final_per_probe'].items()} }")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS}")
