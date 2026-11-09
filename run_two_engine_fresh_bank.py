#!/usr/bin/env python3
"""Two-engine fresh run with a FIXED Engine B bank (2026-11-07, Claude, speed-optimized).

Writes two_engine_fresh_bank_results.json.
Usage: TEFB_SEEDS=11,22,33,44,55 TEFB_ROUNDS=50 python3 run_two_engine_fresh_bank.py
"""
import json, os, random, statistics as st, sys, time
from functools import lru_cache
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_two_engine_fresh as R
from run_two_engine_fresh import *            # unchanged Engine A/B pieces
import run_transfer, expr, fastmoves
from expr import *
from fastmoves import apply_sequence_fast, MOVE_REQ_MASK, _sites, _nparams, _actions_tuple, apply_unchecked
from moves import MACROS, expand_sequence
from run_transfer import TRAIN_BLOCKS, TRAIN_POOL, REAL_MIN, PADDING

N_ROUNDS = int(os.environ.get("TEFB_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("TEFB_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, os.environ.get("TEFB_OUT", "two_engine_fresh_bank_results.json"))
TAKE = int(os.environ.get("TEFB_TAKE", 3))          # max banked per round
MAX_VERIFY = int(os.environ.get("TEFB_VERIFY", 6))  # max candidates verified per round
CLONE_SIM = 0.9

# ---------------------------------------------------------- Speed optimizations
_SIG_CACHE = {}
_SHARED_RNG = random.Random()
_RNG_SEED = _SHARED_RNG.seed
_RNG_RANDBELOW = _SHARED_RNG._randbelow


@lru_cache(maxsize=1 << 18)
def _apply_real_expanded(eq, expanded_seq, seed):
    """Fast direct evaluation of an expanded single-move sequence on (eq, seed)
    under illegal='skip', hard_stop=True. Avoids building step/trace dicts."""
    cur = eq
    seen = {eq}
    rs = 0
    kill = False
    seeded = False
    for single in expanded_seq:
        req = MOVE_REQ_MASK.get(single, 0)
        if req and not (cur._mask & req):
            continue
        acts = _actions_tuple(cur, single)
        if not acts:
            continue
        if not seeded:
            _RNG_SEED(seed)
            seeded = True
        action = acts[_RNG_RANDBELOW(len(acts))]
        try:
            new = apply_unchecked(cur, *action)
        except Exception:
            kill = True
            break
        changed = (new != cur)
        cur = new
        if not kill and (not cur._ok or cur._rank == 0):
            kill = True
        if changed and single not in PADDING and cur not in seen:
            rs += 1
        seen.add(cur)
        if cur._nc > MAX_NODES or cur._dp > MAX_DEPTH:
            kill = True
            break
    final_changed = (cur != eq)
    return {
        "real_pass": bool((not kill) and rs >= REAL_MIN and final_changed),
        "kill": bool(kill),
        "real": rs,
    }


def fast_apply_real(eq, seq, seed):
    expanded = seq if isinstance(seq, tuple) and all(m not in MACROS for m in seq) else tuple(expand_sequence(list(seq)))
    # Strip leading moves that cannot fire on eq so sequences differing only by leading no-op moves share cache
    i = 0
    n = len(expanded)
    em = eq._mask
    while i < n:
        req = MOVE_REQ_MASK.get(expanded[i], 0)
        if req and not (em & req):
            i += 1
        else:
            break
    if i > 0:
        expanded = expanded[i:]
    return _apply_real_expanded(eq, expanded, seed)


def fast_score_fam(seq, groups, seeds=2, base=7000):
    """Fast worst-block transfer (bit-identical to run_transfer.score_fam, including int 0/1 preservation)."""
    expanded = tuple(expand_sequence(list(seq)))
    per = []
    kills = 0
    real_sum = 0
    real_n = 0
    for gi, shapes in enumerate(groups):
        n_res = len(shapes) * seeds
        pass_cnt = 0
        b_gi = base + 131 * gi
        for i, eq in enumerate(shapes):
            b_i = b_gi + 31 * i
            for k in range(seeds):
                r = fast_apply_real(eq, expanded, b_i + k)
                if r["real_pass"]:
                    pass_cnt += 1
                if r["kill"]:
                    kills += 1
                real_sum += r["real"]
        per.append(1 if pass_cnt == n_res else (0 if pass_cnt == 0 else pass_cnt / n_res))
        real_n += n_res
    mean_tr = 1 if all(x == 1 for x in per) else (0 if all(x == 0 for x in per) else st.mean(per))
    mean_real = (real_sum // real_n) if (real_sum % real_n == 0) else (real_sum / real_n)
    return {
        "transfer": min(per),
        "mean_tr": mean_tr,
        "kills": kills,
        "mean_real": mean_real,
        "per": per,
    }


def install_optimizations():
    run_transfer.apply_real = fast_apply_real
    run_transfer.score_fam = fast_score_fam
    R.score_fam = fast_score_fam


install_optimizations()
score_fam = fast_score_fam


# Fixed reference shapes (one RNG, never reused for training/cross-tests):
# used only to measure how similar two macros' behaviour is.
_REF = None
def _ref_shapes():
    global _REF
    if _REF is None:
        g = draw_shapes_by_block(random.Random(4242), TRAIN_BLOCKS, 2, set(), TRAIN_POOL)
        _REF = [eq for grp in g for eq in grp]
    return _REF


def signature(combo):
    combo = tuple(combo)
    res = _SIG_CACHE.get(combo)
    if res is not None:
        return res
    out = []
    for i, eq in enumerate(_ref_shapes()):
        for k in range(2):
            tr = apply_sequence_fast(eq, list(combo), random.Random(5000 + 31 * i + k),
                                     track_idx=True, illegal="skip", hard_stop=True,
                                     render_states=False)
            out.append(str(tr["states"][-1]))
    res = tuple(out)
    _SIG_CACHE[combo] = res
    return res


def sim(a, b):
    return sum(x == y for x, y in zip(a, b)) / max(1, len(a))


def move_types(combo):
    return set(expand_sequence(list(combo)))


class DiverseFreshBank(MacroBank):
    def __init__(self, cap=8, prefix="FRESH"):
        super().__init__(cap=cap, prefix=prefix)
        self.sigs = {}

    def _max_sim(self, sig, skip=None):
        best, who = 0.0, None
        for n, s in self.sigs.items():
            if n == skip or n not in self.entries:
                continue
            x = sim(sig, s)
            if x > best:
                best, who = x, n
        return best, who

    def _replaceability(self, name):
        return self._max_sim(self.sigs[name], skip=name)[0]

    def _only_holder(self, name):
        mine = move_types(self.entries[name]["combo"])
        others = set()
        for n, e in self.entries.items():
            if n != name:
                others |= move_types(e["combo"])
        return mine - others

    def add(self, combo, punch, fire_rate, born):
        combo = tuple(combo)
        if self.known(combo):
            return None, "known"
        sig = signature(combo)
        top, twin = self._max_sim(sig)
        if twin is not None and top >= CLONE_SIM:
            if punch > self.entries[twin]["punch"]:
                self._remove(twin)                      # stronger clone replaces weaker
            else:
                return None, "clone"
        if len(self.entries) >= self.cap:
            mytypes = move_types(combo)
            ranked = sorted(self.entries, key=lambda n: (-self._replaceability(n),
                                                         self.entries[n]["punch"]))
            victim = None
            for n in ranked:
                if self._only_holder(n) - mytypes:      # protect last holder of a move type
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


def crunch_fresh_multi(pool_conf, bank, rno, srng, used):
    """pool_conf: [(eval_dict, seq)] from Engine B's confirm step, best first."""
    cands, seen = [], set()
    for v, s in pool_conf:
        if v["kills"] > 0:
            continue
        ex = expand_sequence(list(s))
        L = min(v["prefix"], len(ex))
        if L < 3:
            continue
        c = tuple(ex[:L])
        if c in seen or bank.known(c):
            continue
        seen.add(c)
        cands.append(c)
    V = draw_shapes_by_block(srng, TRAIN_BLOCKS, 1, used, TRAIN_POOL)
    scored, why = [], {}
    for c in cands[:MAX_VERIFY]:
        sc = score_fam(c, V, seeds=2, base=9300)
        if sc["kills"] > 0:
            why["kill"] = why.get("kill", 0) + 1
        elif sc["transfer"] < 1.0 / len(TRAIN_BLOCKS):
            why["low_transfer"] = why.get("low_transfer", 0) + 1
        else:
            scored.append((max(1.0, sc["mean_tr"] * len(c)), c, sc))
    scored.sort(key=lambda t: (-t[0], t[1]))
    banked = []
    for punch, c, sc in scored[:TAKE]:
        name, r = bank.add(c, punch, sc["transfer"], rno)
        if name:
            banked.append(name)
        else:
            why[r] = why.get(r, 0) + 1
    return {"banked": banked, "novel_candidates": len(cands), "verified_ok": len(scored),
            "rejected": why}


def micro_phase_fresh_multi(base, probes, rng, rno, bank, srng, used):
    """Identical to micro_phase_fresh_fb but also returns the confirmed pool."""
    A = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
    B = draw_shapes_by_block(srng, TRAIN_BLOCKS, 3, used, TRAIN_POOL)
    cands = [tuple(base)] + batch(base, rng, 20, bank, "bank")
    scr = sorted(((score_fam(s, A), s) for s in cands),
                 key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
    kids = []
    for _, p in scr[:4]:
        kids += batch(p, rng, 2, bank, "bank")
    pool = [s for _, s in scr[:4]] + kids + [tuple(base)]
    pool = list(dict.fromkeys(pool))
    conf = sorted(((evaluate_fresh(s, B, probes), s) for s in pool),
                  key=lambda t: (rank_fresh_fb(t[0]), len(t[1])))
    champ = conf[0][0] if conf else None
    return champ, conf, A, B


def run_line(line, seed, probes, held):
    market = Marketplace()
    bank_a = MacroBank(cap=8, prefix="CRUNCH")
    bank_b = DiverseFreshBank(cap=8, prefix="FRESH")
    rng = random.Random(seed)
    srng = random.Random(1000 + seed + (0 if line == "m0" else 500))
    used = set()
    base_a = base_b = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            # ---- Engine A: unchanged
            micro_a, champ_a = micro_phase_a(base_a, probes, rng, rno, bank_a, market)
            if champ_a is not None:
                crunch_micro_champ(champ_a, probes, bank_a, rno)
            _, macro_a = macro_phase_a(probes, bank_a, market)
            if macro_a is not None:
                base_a = (macro_a["seq"][0],)
            elif champ_a is not None:
                base_a = tuple(champ_a["seq"])
            # ---- Engine B: same search, NEW banking
            micro_b, conf_b, A_b, B_b = micro_phase_fresh_multi(base_b, probes, rng, rno,
                                                                bank_b, srng, used)
            cr = ({"banked": [], "reason": "no micro champion"} if micro_b is None else
                  crunch_fresh_multi(conf_b, bank_b, rno, srng, used))
            _, macro_b = macro_phase_fresh_fb(probes, bank_b, B_b)
            if macro_b is not None:
                base_b = (macro_b["seq"][0],)
            elif micro_b is not None:
                base_b = tuple(micro_b["seq"])
            X = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
            Hb = draw_shapes_by_block(srng, HELD_OUT_BLOCKS, 2, used, TRAIN_POOL)
            rounds.append({
                "round": rno,
                "champ_b": macro_b["seq"][0] if macro_b else None,
                "crunch_b": cr,
                "bank_b": sorted(bank_b.entries),
                "cross": {"a_on_fresh": cross_a_on_fresh(base_a, X),
                           "a_on_unseen": cross_a_on_fresh(base_a, Hb),
                           "b_on_gate": cross_b_on_gate(base_b, probes),
                           "b_on_unseen": cross_a_on_fresh(base_b, Hb)}})
        sigs = {n: bank_b.sigs[n] for n in bank_b.entries}
        names = list(sigs)
        pair = [sim(sigs[a], sigs[b]) for i, a in enumerate(names) for b in names[i + 1:]]
        types = set()
        for e in bank_b.entries.values():
            types |= move_types(e["combo"])
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_a": list(base_a), "final_b": list(base_b),
                "bank_b": bank_b.snapshot(),
                "bank_b_mean_pair_sim": round(sum(pair) / len(pair), 3) if pair else None,
                "bank_b_move_types": sorted(types),
                "held_out_a": held_out(base_a, bank_a, held),
                "final_b_on_gate": cross_b_on_gate(base_b, probes)}
    finally:
        bank_a.uninstall()
        bank_b.uninstall()


def _worker_task(args):
    line, s, probes, held, n_rounds, take, max_verify = args
    global N_ROUNDS, TAKE, MAX_VERIFY
    N_ROUNDS = n_rounds
    TAKE = take
    MAX_VERIFY = max_verify
    return run_line(line, s, probes, held)


def main():
    t0 = time.time()
    probes, held = build_probes(), held_out_probes()
    out = {"method": "two_engine_fresh_bank", "take": TAKE, "runs": []}
    workers = int(os.environ.get("TEFB_WORKERS", min(os.cpu_count() or 1, 2)))
    tasks = []
    for line in ("m0", "l0"):
        for s in SEEDS:
            tasks.append((line, s, probes, held, N_ROUNDS, TAKE, MAX_VERIFY))

    if workers > 1:
        with mp.Pool(workers, initializer=install_optimizations, maxtasksperchild=1) as pool:
            for r in pool.imap(_worker_task, tasks, chunksize=1):
                out["runs"].append(r)
                json.dump(out, open(RESULTS, "w"), indent=1)
                last = r["rounds"][-1]["cross"]
                print(f"{r['line']} s={r['seed']} B={r['final_b']} bankB={len(r['bank_b'])} "
                      f"held_a={r['held_out_a']['champ_pass']:.2f} "
                      f"A_fresh={last['a_on_fresh']['transfer']} A_unseen={last['a_on_unseen']['transfer']} "
                      f"B_gate={last['b_on_gate']['bounty']} B_unseen={last['b_on_unseen']['transfer']} "
                      f"types={len(r['bank_b_move_types'])} pairsim={r['bank_b_mean_pair_sim']}",
                      flush=True)
    else:
        for t in tasks:
            r = _worker_task(t)
            out["runs"].append(r)
            json.dump(out, open(RESULTS, "w"), indent=1)
            last = r["rounds"][-1]["cross"]
            print(f"{r['line']} s={r['seed']} B={r['final_b']} bankB={len(r['bank_b'])} "
                  f"held_a={r['held_out_a']['champ_pass']:.2f} "
                  f"A_fresh={last['a_on_fresh']['transfer']} A_unseen={last['a_on_unseen']['transfer']} "
                  f"B_gate={last['b_on_gate']['bounty']} B_unseen={last['b_on_unseen']['transfer']} "
                  f"types={len(r['bank_b_move_types'])} pairsim={r['bank_b_mean_pair_sim']}",
                  flush=True)

    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()