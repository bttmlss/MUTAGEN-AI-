#!/usr/bin/env python3
"""Four-engine run: Engine A = gate probes, Engine B = fresh shapes,
Engine C = shape-fitness, Engine D = simplification (with fixed SIMP bank).

Adrian's go (2026-11-07): "lets do a number of things. both in that order"
— step 1 is Simplification as Engine D (Claude's recommendation, verified
by Muse: best shrink 8.6% vs 29% possible, graded signal, pulls against
everything else the loop does).

  Engine A = shipped marketplace loop on the 7 gate probes, PROFIT
  ranking (bounty - avg_cost, highest wins), separate CRUNCH bank,
  has a Marketplace. Unchanged from run_two_engine_fresh_bank.py.

  Engine B = fresh-shape engine. New shapes every round from the
  transfer block generator, ranking by WORST-BLOCK transfer
  (score_fam), WITH FEEDBACK (combined = transfer + gate_bounty/7).
  Separate FRESH bank (DiverseFreshBank, Claude's fix), no
  Marketplace. Unchanged from run_two_engine_fresh_bank.py.

  Engine C = shape-fitness engine. Ranks by MEAN BALANCED
  shape-fitness of the equations a sequence produces on the 7 gate
  probes (highest wins). Separate SHAPE bank (standard MacroBank,
  cap 8), no Marketplace. Unchanged from run_three_engine.py.

  Engine D = simplification engine. Ranks by MEAN SHRINK of the
  equations a sequence produces on the 7 BLOATED gate probes
  (highest wins). The bloated probes are the gate probes expanded
  by the fixed bloat (run_simplify.bloat, deterministic), so there
  is headroom to shrink (best found 8.6%, 29% possible). Separate
  SIMP bank (DiverseSimpBank, cap 8), no Marketplace.

Engine D Bank Fix (Gemini, 2026-11-07):
  OLD: crunch_micro_champ computed a single candidate prefix from the
       micro champion on the REGULAR gate probes (under illegal='stop')
       and verified it on the regular probes. Because Engine D's micro
       champions start with a 2-move expansion header (EXPAND_POW,
       DISTRIBUTE) followed by lexicon/shrinking moves that have no site
       on compact regular probes, 37.0% of rounds halted at L=2 ("prefix
       too short"), 30.4% failed regular-probe dense verification
       ("fire_rate < 0.50"), and 30.0% were rejected as "already known"
       (18.0% from cross-bank MACROS.values() collisions with Engines A/C
       and 12.0% from frozen leading prefixes across micro-advance rounds).
       Worse, 5 of the 6 combos banked in the baseline actually GREW the
       bloated probes (up to -0.457 shrink).
  NEW: (1) Candidate extraction on the BLOATED probes (under illegal='skip')
           across all eligible micro variants (crunch_simp_multi): extracts
           bloated-probe prefixes, active changing subsequences, and
           gate-header-preserved shrinking body windows.
       (2) Verification on the BLOATED probes + regular gate eligibility
           (verify_combo_simp): requires gate pass + 0 kills on regular
           probes, 0 kills + numeric value_ok + strictly positive
           mean_shrink > 0 on the bloated probes, and multi-seed shrink
           fire_rate >= min_fire (1/7 for lexicon combos, 2/7 for core
           combos) across 35 bloated-probe trials, with punch scored by
           mean_shrink * 100.
       (3) DiverseSimpBank: bank-local known() check (no cross-bank blockage
           from CRUNCH/FRESH/SHAPE), behavioral signature on the 7 bloated
           probes to prevent functional clones (CLONE_SIM = 0.9), and
           monotonic shrink-aware eviction with last-holder move-type
           protection.

Cross-test after every round: each engine's champion on the other
engines' targets (A/B/C on simplification, D on gate + fresh +
unseen + shape). Mutual reflection, four ways.

New runner; no machinery modified. Banks and markets stay separate.
Writes four_engine_results.json.

Usage: TE4_SEEDS=11,22,33,44,55 TE4_ROUNDS=50 python3 run_four_engine.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
"""
import json, os, random, statistics as st, sys, time
from functools import lru_cache
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_two_engine_fresh_bank as FB
from run_two_engine_fresh_bank import *            # Engine A/B pieces + bank fix + speedup
import expr, fastmoves, moves, run_transfer, run_shape
from detectors import assess_trace
from expr import node_count
from fastmoves import apply_sequence_fast
from macro_bank import MAX_COMBO, MIN_COMBO, MacroBank, combo_ok_shape
from moves import MACROS, expand_sequence
from run_shape import evaluate_shape, rank_shape   # Engine C ranking
from shape_fitness import mean_shape_fitness
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import held_out
from run_simplify import bloat, run_seq           # Engine D: bloated probes + shrink measure
from run_transfer import ALL_LEXICON

N_ROUNDS = int(os.environ.get("TE4_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("TE4_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, os.environ.get("TE4_OUT", "four_engine_results.json"))
PROBE_ORDER = ["SYNTH", "SYNTH2", "SYNTH3", "SYNTH4", "E0", "E1", "E2"]
TAKE_D = int(os.environ.get("TE4_TAKE_D", 3))
MAX_VERIFY_D = int(os.environ.get("TE4_VERIFY_D", 8))
STOCK_COMBOS = {tuple(MACROS[k]) for k in STOCK_MACROS}

_RUN_SEQ_CACHE = {}
_orig_run_seq = run_seq


def _cached_run_seq(seq, eq):
    key = (tuple(expand_sequence(list(seq))), eq)
    r = _RUN_SEQ_CACHE.get(key)
    if r is None:
        if len(_RUN_SEQ_CACHE) > 200000:
            _RUN_SEQ_CACHE.clear()
        r = _RUN_SEQ_CACHE[key] = _orig_run_seq(seq, eq)
    return r


run_seq = _cached_run_seq


def install_four_engine_optimizations():
    install_optimizations()

    @lru_cache(maxsize=1 << 17)
    def subtree_preorder_rel(root):
        out = [((), root)]
        if isinstance(root, expr.Add):
            children = root.terms
        elif isinstance(root, expr.Mul):
            children = root.factors
        elif isinstance(root, expr.Pow):
            children = (root.base,)
        else:
            return tuple(out)
        for i, c in enumerate(children):
            for p, n in subtree_preorder_rel(c):
                out.append(((i,) + p, n))
        return tuple(out)

    expr._preorder_rel = subtree_preorder_rel

    def fast_preorder_nodes(root, path=()):
        rel = subtree_preorder_rel(root)
        return rel if not path else [(path + p, n) for p, n in rel]

    expr.preorder_nodes = fast_preorder_nodes
    moves.preorder_nodes = fast_preorder_nodes
    moves._add_cancel_candidates = fastmoves._add_cancel_cached


install_four_engine_optimizations()


# ========================================================== Engine D Bank Fix
_SIMP_SIG_CACHE = {}
_VERIFY_SIMP_CACHE = {}


def simp_signature(combo, bloated):
    """Behavioral signature of a candidate macro on the 7 bloated gate probes."""
    combo = tuple(combo)
    res = _SIMP_SIG_CACHE.get(combo)
    if res is not None:
        return res
    out = []
    for i, name in enumerate(PROBE_ORDER):
        eq = bloated[name]["eq"]
        for k in range(2):
            tr = apply_sequence_fast(
                eq, list(combo), random.Random(5000 + 31 * i + k),
                track_idx=True, illegal="skip", hard_stop=True, render_states=False
            )
            out.append(str(tr["states"][-1]))
    res = tuple(out)
    _SIMP_SIG_CACHE[combo] = res
    return res


class DiverseSimpBank(MacroBank):
    """Redundancy-aware macro bank for Engine D (SIMP).
    - Uses bank-local known() check (stock macros + own entries) so CRUNCH,
      FRESH, and SHAPE entries in other engines do not block SIMP admission.
    - Deduplicates functional clones via bloated-probe signatures (CLONE_SIM=0.9),
      replacing an existing twin only when the new combo achieves higher shrink.
    - Protects the last holder of any move type and evicts the lowest-shrink /
      most-replaceable entry when full.
    """
    def __init__(self, cap=8, prefix="SIMP", bloated=None):
        super().__init__(cap=cap, prefix=prefix)
        self.sigs = {}
        self.bloated = bloated

    def known(self, combo):
        combo = tuple(combo)
        return combo in STOCK_COMBOS or any(e["combo"] == combo for e in self.entries.values())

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
        sig = simp_signature(combo, self.bloated)
        top, twin = self._max_sim(sig)
        if twin is not None and top >= CLONE_SIM:
            if punch > self.entries[twin]["punch"]:
                self._remove(twin)
            else:
                return None, "clone"
        if len(self.entries) >= self.cap:
            mytypes = move_types(combo)
            ranked = sorted(
                self.entries,
                key=lambda n: (self.entries[n]["punch"], -self._replaceability(n))
            )
            victim = None
            for n in ranked:
                if self._only_holder(n) - mytypes:
                    continue
                victim = n
                break
            if victim is None:
                return None, "protected"
            if self.entries[victim]["punch"] >= punch:
                return None, "full"
            self._remove(victim)
        self._n += 1
        name = f"{self.prefix}{self._n}"
        self.entries[name] = {
            "combo": combo,
            "punch": punch,
            "fire_rate": fire_rate,
            "born": born,
        }
        self.sigs[name] = sig
        MACROS[name] = combo
        self._all.add(name)
        return name, None

    def uninstall(self):
        super().uninstall()
        self.sigs.clear()


def verify_combo_simp(combo, probes, bloated):
    """Verify a candidate combo on the regular gate probes (gate + 0 kills)
    and on the 7 bloated gate probes (0 kills, numeric value_ok, strictly
    positive mean_shrink > 0, and multi-seed shrink fire_rate >= min_fire).
    """
    combo = tuple(combo)
    res = _VERIFY_SIMP_CACHE.get(combo)
    if res is not None:
        return dict(res)
    ev = evaluate(combo, probes)
    if not ev["gate"] or ev["kills"] > 0:
        out = {
            "ok": False,
            "reason": "no_gate",
            "fire_rate": 0.0,
            "punch": 0.0,
            "mean_shrink": 0.0,
            "kills": ev["kills"],
            "value_ok": True,
            "min_fire": 0.5,
        }
        _VERIFY_SIMP_CACHE[combo] = out
        return dict(out)
    per_shrink = []
    kills = 0
    vok = True
    for name in PROBE_ORDER:
        b = bloated[name]
        r = run_seq(combo, b["eq"])
        sh = (b["nodes_bloated"] - r["nodes_out"]) / b["nodes_bloated"]
        per_shrink.append(sh)
        kills += int(r["kill"])
        vok = vok and r["value_ok"]
    mean_shrink = st.mean(per_shrink)
    fires, total = 0, 0
    for pi, name in enumerate(sorted(PROBE_ORDER)):
        b = bloated[name]
        eq = b["eq"]
        nb = b["nodes_bloated"]
        for k in range(5):
            total += 1
            tr = apply_sequence_fast(
                eq, list(combo), random.Random(880000 + 1000 * pi + k),
                track_idx=True, illegal="skip", hard_stop=True, render_states=False
            )
            a = assess_trace(tr, list(combo))
            if a["kill"]:
                kills += 1
            else:
                out_nc = node_count(tr["states"][-1])
                if a["changing_steps"] >= 1 and out_nc < nb:
                    fires += 1
    fr = fires / max(1, total)
    has_lex = any(m in ALL_LEXICON for m in combo)
    min_fire = (1.0 / 7.0) if has_lex else (2.0 / 7.0)
    punch = round(mean_shrink * 100.0, 2)
    reason = None
    if kills > 0 or not vok:
        reason = "kill"
    elif mean_shrink <= 0.0:
        reason = "no_shrink"
    elif fr < min_fire:
        reason = "low_fire"
    out = {
        "ok": reason is None,
        "reason": reason,
        "fire_rate": fr,
        "punch": punch,
        "mean_shrink": round(mean_shrink, 3),
        "kills": kills,
        "value_ok": vok,
        "min_fire": min_fire,
    }
    _VERIFY_SIMP_CACHE[combo] = out
    return dict(out)


def extract_bloated_candidates(seq, bloated):
    """Extract candidate macros from a sequence based on its execution on the
    7 bloated gate probes (under illegal='skip'):
      1. Bloated-probe prefixes ex[:L] for L in MAX_COMBO..MIN_COMBO.
      2. Active bloated-probe subsequence prefixes (moves that actually changed
         >=1 bloated probe, stripping dead skipped steps).
      3. Gate-header + shrinking body windows (keeping the 2-move gate header
         ex[:2] prepended to sliding/tail shrinking windows from the body of
         long multi-move champions so every candidate still passes the regular
         probe gate while harvesting novel shrinking combinations).
    """
    ex = expand_sequence(list(seq))
    if len(ex) < MIN_COMBO:
        return []
    active_idx = set()
    for name in PROBE_ORDER:
        b = bloated[name]
        tr = apply_sequence_fast(
            b["eq"], list(ex), random.Random(777),
            track_idx=True, illegal="skip", hard_stop=True, render_states=False
        )
        for stp in tr["steps"]:
            if stp["changed"]:
                active_idx.add(stp["idx"])
    out = []
    for L in range(min(len(ex), MAX_COMBO), MIN_COMBO - 1, -1):
        out.append(tuple(ex[:L]))
    active_ex = [ex[i] for i in sorted(active_idx)]
    for L in range(min(len(active_ex), MAX_COMBO), MIN_COMBO - 1, -1):
        out.append(tuple(active_ex[:L]))
    hdr = tuple(ex[:2])
    body = ex[2:]
    if len(body) > MAX_COMBO - 2:
        for offset in range(1, len(body) - (MAX_COMBO - 2) + 1):
            out.append(hdr + tuple(body[offset : offset + (MAX_COMBO - 2)]))
    act_body = [ex[i] for i in sorted(active_idx) if i >= 2]
    for L in range(min(len(act_body), MAX_COMBO - 2), 0, -1):
        if len(hdr) + L >= MIN_COMBO:
            out.append(hdr + tuple(act_body[:L]))
            if len(act_body) > L:
                out.append(hdr + tuple(act_body[-L:]))
    return list(dict.fromkeys(out))


def crunch_simp_multi(micro_vars, micro_champ, probes, bloated, bank, rno):
    """Collect bloated-probe candidate prefixes/sub-combos from all eligible
    micro variants of Engine D, verify on the bloated probes (+ regular gate),
    and bank up to TAKE_D of the strongest shrinking combos per round."""
    if micro_champ is None:
        return {"banked": [], "reason": "no micro champion"}
    elig = [v for v in micro_vars if v["gate"] and v["simp_kills"] == 0 and v["simp_value_ok"]]
    elig.sort(key=rank_simp)
    cands, seen = [], set()
    for v in elig:
        for c in extract_bloated_candidates(v["seq"], bloated):
            if c in seen or not combo_ok_shape(c) or bank.known(c):
                continue
            seen.add(c)
            cands.append(c)
    scored, why = [], {}
    for c in cands:
        if len(scored) >= MAX_VERIFY_D:
            break
        v = verify_combo_simp(c, probes, bloated)
        if not v["ok"]:
            r = v["reason"]
            why[r] = why.get(r, 0) + 1
        else:
            scored.append((v["punch"], c, v))
    scored.sort(key=lambda t: (-t[0], len(t[1]), t[1]))
    banked = []
    for punch, c, v in scored[:TAKE_D]:
        name, r = bank.add(c, punch, v["fire_rate"], rno)
        if name:
            banked.append(name)
        else:
            why[r] = why.get(r, 0) + 1
    return {
        "banked": banked,
        "novel_candidates": len(cands),
        "verified_ok": len(scored),
        "rejected": why,
    }


# ---------------------------------------------------------- Engine D (simplification)
def build_bloated(probes):
    """Deterministic bloated probes (same every run: fixed bloat seed)."""
    out = {}
    for name in PROBE_ORDER:
        n_b, eq_b = bloat(probes[name].equation)
        out[name] = {"eq": eq_b, "nodes_bloated": n_b,
                     "nodes_compact": len(probes[name].equation.__str__()) and __import__("expr").node_count(probes[name].equation)}
    return out


def evaluate_simp(seq, probes, bloated):
    """Gate eligibility (regular probes) + mean shrink (bloated probes)."""
    v = evaluate(seq, probes)
    per, kills, vok = [], 0, True
    for name in PROBE_ORDER:
        b = bloated[name]
        r = run_seq(seq, b["eq"])
        shrink = (b["nodes_bloated"] - r["nodes_out"]) / b["nodes_bloated"]
        per.append(round(shrink, 3))
        kills += int(r["kill"])
        vok = vok and r["value_ok"]
    v = dict(v)
    v["seq"] = tuple(seq)
    v["mean_shrink"] = round(st.mean(per), 3)
    v["shrink_per"] = per
    v["simp_kills"] = kills
    v["simp_value_ok"] = vok
    return v


def rank_simp(v):
    """Highest mean shrink first; ties -> fewer simp kills, then fewer items."""
    return (-v["mean_shrink"], v["simp_kills"], len(v["seq"]))


def micro_phase_d(base, probes, bloated, rng, rno, bank):
    k = 16 if rno == 1 else 12
    variants = [evaluate_simp(s, probes, bloated) for s in batch(base, rng, k, bank, "bank")]
    # NOTE: Engine D drops macro_gate in the micro phase only. Shrinking
    # sequences are FACTOR/COLLECT-heavy and contain no firing macro, so
    # macro_gate would filter out exactly the sequences D needs to learn.
    # The gate (forward+alive) still applies, as do no-simp-kills and
    # value_ok. The macro phase keeps macro_gate (single macros must fire).
    elig = [v for v in variants if v["gate"] and v["simp_kills"] == 0 and v["simp_value_ok"]]
    cands = sorted(elig, key=rank_simp)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase_d(probes, bloated, bank):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_simp((name,), probes, bloated) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"] and v["simp_kills"] == 0 and v["simp_value_ok"]]
    cands = sorted(elig, key=rank_simp)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- Engine C (shape-fitness, unchanged)
def micro_phase_c(base, probes, rng, rno, bank):
    k = 16 if rno == 1 else 12
    variants = [evaluate_shape(s, probes) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_shape)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase_c(probes, bank):
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_shape((name,), probes) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_shape)
    champ = cands[0] if cands else None
    return variants, champ


# ---------------------------------------------------------- cross-tests
def cross_c_on_gate(seq_c, probes):
    v = evaluate(seq_c, probes)
    return {"gate": v["gate"], "macro_gate": v["macro_gate"],
            "bounty": v["bounty"], "punch": v["punch"]}


def cross_shape(seq, probes):
    mean_fit, min_fit, per = mean_shape_fitness(seq, probes, "BALANCED")
    return {"shape_mean": round(mean_fit, 2), "shape_min": round(min_fit, 2)}


def cross_simp(seq, bloated):
    per = []
    for name in PROBE_ORDER:
        b = bloated[name]
        r = run_seq(seq, b["eq"])
        per.append(round((b["nodes_bloated"] - r["nodes_out"]) / b["nodes_bloated"], 3))
    return {"mean_shrink": round(st.mean(per), 3), "shrink_per": per}


# ---------------------------------------------------------- one line
def run_line(line, seed, probes, held):
    bloated = build_bloated(probes)
    market = Marketplace()
    bank_a = MacroBank(cap=8, prefix="CRUNCH")
    bank_b = DiverseFreshBank(cap=8, prefix="FRESH")
    bank_c = MacroBank(cap=8, prefix="SHAPE")
    bank_d = DiverseSimpBank(cap=8, prefix="SIMP", bloated=bloated)
    rng = random.Random(seed); rng_d = random.Random(seed * 7919 + 17)
    srng = random.Random(1000 + seed + (0 if line == "m0" else 500))
    used = set()
    base_a = base_b = base_c = base_d = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            _hid = {k: MACROS.pop(k) for k in [k for k in MACROS if k.startswith('SIMP')]}  # DIAG: hide D's macros from A/B/C
            # ---- Engine A: unchanged (marketplace, PROFIT)
            micro_a, champ_a = micro_phase_a(base_a, probes, rng, rno, bank_a, market)
            if champ_a is not None:
                crunch_micro_champ(champ_a, probes, bank_a, rno)
            _, macro_a = macro_phase_a(probes, bank_a, market)
            if macro_a is not None:
                base_a = (macro_a["seq"][0],)
            elif champ_a is not None:
                base_a = tuple(champ_a["seq"])
            # ---- Engine B: unchanged (fresh shapes + feedback, DiverseFreshBank)
            micro_b, conf_b, A_b, B_b = micro_phase_fresh_multi(base_b, probes, rng, rno,
                                                                bank_b, srng, used)
            cr = ({"banked": [], "reason": "no micro champion"} if micro_b is None else
                  crunch_fresh_multi(conf_b, bank_b, rno, srng, used))
            _, macro_b = macro_phase_fresh_fb(probes, bank_b, B_b)
            if macro_b is not None:
                base_b = (macro_b["seq"][0],)
            elif micro_b is not None:
                base_b = tuple(micro_b["seq"])
            # ---- Engine C: shape-fitness (mean BALANCED, SHAPE bank)
            micro_c_vars, micro_c = micro_phase_c(base_c, probes, rng, rno, bank_c)
            if micro_c is not None:
                crunch_micro_champ(micro_c, probes, bank_c, rno)
            _, macro_c = macro_phase_c(probes, bank_c)
            if macro_c is not None:
                base_c = (macro_c["seq"][0],)
            elif micro_c is not None:
                base_c = tuple(micro_c["seq"])
            # ---- Engine D: simplification (mean shrink on bloated probes, DiverseSimpBank)
            MACROS.update(_hid)  # DIAG: restore before D
            micro_d_vars, micro_d = micro_phase_d(base_d, probes, bloated, rng_d, rno, bank_d)
            crunch_d = crunch_simp_multi(micro_d_vars, micro_d, probes, bloated, bank_d, rno)
            _, macro_d = macro_phase_d(probes, bloated, bank_d)
            # NOTE: D advances to the BETTER of macro champ / micro champ by
            # shrink, not macro-first. Single macros are structurally bad at
            # simplification (mostly expansion moves that grow the equation),
            # while multi-move micro champs can shrink. Macro-first advance
            # would keep resetting D to a growing stock macro.
            if macro_d is not None and micro_d is not None:
                base_d = (macro_d["seq"][0],) if macro_d["mean_shrink"] >= micro_d["mean_shrink"] else tuple(micro_d["seq"])
            elif macro_d is not None:
                base_d = (macro_d["seq"][0],)
            elif micro_d is not None:
                base_d = tuple(micro_d["seq"])
            # ---- Cross-test: mutual reflection, four ways
            X = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
            Hb = draw_shapes_by_block(srng, HELD_OUT_BLOCKS, 2, used, TRAIN_POOL)
            rounds.append({
                "round": rno,
                "champ_a": list(base_a), "champ_b": list(base_b),
                "champ_c": list(base_c), "champ_d": list(base_d),
                "crunch_d": crunch_d,
                "bank_c": sorted(bank_c.entries), "bank_d": sorted(bank_d.entries),
                "cross": {"a_on_fresh": cross_a_on_fresh(base_a, X),
                           "a_on_unseen": cross_a_on_fresh(base_a, Hb),
                           "a_on_shape": cross_shape(base_a, probes),
                           "a_on_simp": cross_simp(base_a, bloated),
                           "b_on_gate": cross_b_on_gate(base_b, probes),
                           "b_on_unseen": cross_a_on_fresh(base_b, Hb),
                           "b_on_shape": cross_shape(base_b, probes),
                           "b_on_simp": cross_simp(base_b, bloated),
                           "c_on_gate": cross_c_on_gate(base_c, probes),
                           "c_on_fresh": cross_a_on_fresh(base_c, X),
                           "c_on_unseen": cross_a_on_fresh(base_c, Hb),
                           "c_on_shape": cross_shape(base_c, probes),
                           "c_on_simp": cross_simp(base_c, bloated),
                           "d_on_gate": cross_c_on_gate(base_d, probes),
                           "d_on_fresh": cross_a_on_fresh(base_d, X),
                           "d_on_unseen": cross_a_on_fresh(base_d, Hb),
                           "d_on_shape": cross_shape(base_d, probes),
                           "d_on_simp": cross_simp(base_d, bloated)}})
        sigs_d = {n: bank_d.sigs[n] for n in bank_d.entries}
        names_d = list(sigs_d)
        pair_d = [sim(sigs_d[a], sigs_d[b]) for i, a in enumerate(names_d) for b in names_d[i + 1:]]
        types_d = set()
        for e in bank_d.entries.values():
            types_d |= move_types(e["combo"])
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_a": list(base_a), "final_b": list(base_b),
                "final_c": list(base_c), "final_d": list(base_d),
                "bank_c": bank_c.snapshot(), "bank_d": bank_d.snapshot(),
                "bank_d_mean_pair_sim": round(sum(pair_d) / len(pair_d), 3) if pair_d else None,
                "bank_d_move_types": sorted(types_d),
                "held_out_a": held_out(base_a, bank_a, held),
                "held_out_c": held_out(base_c, bank_c, held),
                "held_out_d": held_out(base_d, bank_d, held),
                "final_b_on_gate": cross_b_on_gate(base_b, probes),
                "final_c_on_gate": cross_c_on_gate(base_c, probes),
                "final_d_on_gate": cross_c_on_gate(base_d, probes),
                "final_d_simp": cross_simp(base_d, bloated),
                "final_d_shape": cross_shape(base_d, probes)}
    finally:
        bank_a.uninstall()
        bank_b.uninstall()
        bank_c.uninstall()
        bank_d.uninstall()
        expr._preorder_rel.cache_clear()
        fastmoves._sites.cache_clear()
        fastmoves._nparams.cache_clear()
        _RUN_SEQ_CACHE.clear()
        _SIMP_SIG_CACHE.clear()
        _VERIFY_SIMP_CACHE.clear()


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
    out = {"method": "four_engine_simp_bank", "take": TAKE, "take_d": TAKE_D, "runs": []}
    workers = int(os.environ.get("TE4_WORKERS", min(os.cpu_count() or 1, 2)))
    tasks = []
    for line in ("m0", "l0"):
        for s in SEEDS:
            tasks.append((line, s, probes, held, N_ROUNDS, TAKE, MAX_VERIFY))

    if workers > 1:
        with mp.Pool(workers, initializer=install_four_engine_optimizations, maxtasksperchild=1) as pool:
            for r in pool.imap(_worker_task, tasks, chunksize=1):
                out["runs"].append(r)
                json.dump(out, open(RESULTS, "w"), indent=1)
                last = r["rounds"][-1]["cross"]
                print(f"{r['line']} s={r['seed']} A={r['final_a']} B={r['final_b']} C={r['final_c']} D={r['final_d']} "
                      f"bankD={len(r['bank_d'])} held_a={r['held_out_a']['champ_pass']:.2f} "
                      f"held_d={r['held_out_d']['champ_pass']:.2f} "
                      f"D_simp={last['d_on_simp']['mean_shrink']} D_gate={last['d_on_gate']['bounty']} "
                      f"A_simp={last['a_on_simp']['mean_shrink']} B_simp={last['b_on_simp']['mean_shrink']} "
                      f"C_simp={last['c_on_simp']['mean_shrink']}",
                      flush=True)
    else:
        for t in tasks:
            r = _worker_task(t)
            out["runs"].append(r)
            json.dump(out, open(RESULTS, "w"), indent=1)
            last = r["rounds"][-1]["cross"]
            print(f"{r['line']} s={r['seed']} A={r['final_a']} B={r['final_b']} C={r['final_c']} D={r['final_d']} "
                  f"bankD={len(r['bank_d'])} held_a={r['held_out_a']['champ_pass']:.2f} "
                  f"held_d={r['held_out_d']['champ_pass']:.2f} "
                  f"D_simp={last['d_on_simp']['mean_shrink']} D_gate={last['d_on_gate']['bounty']} "
                  f"A_simp={last['a_on_simp']['mean_shrink']} B_simp={last['b_on_simp']['mean_shrink']} "
                  f"C_simp={last['c_on_simp']['mean_shrink']}",
                  flush=True)

    json.dump(out, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
