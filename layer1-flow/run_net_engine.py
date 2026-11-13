#!/usr/bin/env python3
"""Single-net prediction machine engine (2026-11-08).

Replaces the retired ABC three-net layer with ONE net whose sole job is to:
  1. Choose a mutation (variants of the base sequence, one edit each).
  2. BEFORE that mutation runs through the machine (the scorer), predict its
     shape: the 4-axis Gaussian distribution (mean + spread on A bounty,
     B transfer, C shape, D shrink) of the proposed units on the 1-10 rubric.

Arms:
  random = run_macro_bank.batch() (the shipped random sampler, control)
  net    = single EditPolicy + NetProposer, trained on shape prediction accuracy

Usage:
  NET_ARMS=random,net NET_SEEDS=11 NET_ROUNDS=6 python3 run_net_engine.py
  python3 run_net_engine.py pretrain
  python3 run_net_engine.py summarize f1.json f2.json ...
"""
import json, os, random, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import run_two_engine_fresh_bank as FB
from run_two_engine_fresh_bank import (DiverseFreshBank, crunch_fresh_multi, macro_phase_fresh_fb,
                                       evaluate_fresh, rank_fresh_fb, draw_shapes_by_block,
                                       TRAIN_BLOCKS, TRAIN_POOL, HELD_OUT_BLOCKS, BASES, batch,
                                       build_probes, held_out_probes, score_fam)
import run_macro_bank as RMB
from run_macro_bank import PROBE_ORDER
import expr, fastmoves
from moves import MACROS, expand_sequence
from shape_fitness import mean_shape_fitness
import net_policy as NP
from net_policy import EditPolicy, apply_edit, build_pstate
from net_tokens import (TokenBook, Provenance, GATE_CELLS, FAMILY_CELLS, UNSEEN_CELLS, RUBRIC_AXES,
                        grid_vector, grid_kind, token_class, html_report)
from scorer_rubric import (score_four_strips, grade_sequence, actual_distribution,
                           score_shape_prediction)

ROUNDS = int(os.environ.get("NET_ROUNDS", 50))
SEEDS = [int(s) for s in os.environ.get("NET_SEEDS", "11,22,33,44,55").split(",")]
ARMS = [a for a in os.environ.get("NET_ARMS", "random,net").split(",") if a in ("random", "net", "net_warm", "net_frozen")]
OUTDIR = os.path.join(HERE, "net_runs")
LR = float(os.environ.get("NET_LR", 5e-3))
KL = float(os.environ.get("NET_KL", 0.02))
HIDDEN = int(os.environ.get("NET_HIDDEN", 48))
PROBE_EVERY = int(os.environ.get("NET_PROBE_EVERY", 5))
INIT = os.environ.get("NET_INIT", "")
TAG = os.environ.get("NET_TAG", "")

_GLOBAL_SG_CACHE = {}


# ------------------------------------------------------------------ transfer score + shared grid
def reward(cells18, kills):
    """Strip B transfer score used by the scorer's cross-examination grid."""
    g, f = cells18[:len(GATE_CELLS)], cells18[len(GATE_CELLS):]
    return 0.5 * (sum(f) / len(f)) + 0.5 * (sum(g) / len(g)) - (0.5 if kills > 0 else 0.0)


def shared_grid(seq, probes, bloated):
    """One strip per engine's yardstick for the SHARED GRID:
    A bounty per probe (n) + C shape-fitness per probe (n, /100) + D shrink per bloated probe (n).
    Returns a (3n,) numpy array, n = probe count. Cached by (seq, expanded_seq) across rounds and lines."""
    seq = tuple(seq)
    ex_seq = tuple(expand_sequence(list(seq)))
    key = (seq, ex_seq)
    cached = _GLOBAL_SG_CACHE.get(key)
    if cached is not None:
        return cached
    from fastmoves import apply_sequence_fast
    from expr import node_count as _node_count
    ev = RMB.evaluate(seq, probes)
    a_strip = [float(ev["per"][p]["bounty"]) for p in PROBE_ORDER]
    _, _, per_c = mean_shape_fitness(seq, probes, "BALANCED")
    c_strip = [float(per_c[p]) / 100.0 for p in PROBE_ORDER]
    d_strip = []
    for name in PROBE_ORDER:
        b = bloated[name]
        tr = apply_sequence_fast(b["eq"], list(ex_seq), random.Random(777), track_idx=False,
                                 illegal='skip', hard_stop=True, render_states=False)
        d_strip.append((b["nodes_bloated"] - _node_count(tr['states'][-1])) / b["nodes_bloated"])
    res = np.array(a_strip + c_strip + d_strip, dtype=float)
    if len(_GLOBAL_SG_CACHE) > 100000:
        _GLOBAL_SG_CACHE.clear()
    _GLOBAL_SG_CACHE[key] = res
    return res


def build_bloated(probes):
    """Deterministic bloated probes (fixed bloat seed)."""
    from run_simplify import bloat
    import expr as _expr
    out = {}
    for name in PROBE_ORDER:
        n_b, eq_b = bloat(probes[name].equation)
        out[name] = {"eq": eq_b, "nodes_bloated": n_b,
                     "nodes_compact": _expr.node_count(probes[name].equation)}
    return out


class Scorer:
    """Scores sequences on one set of fresh shape groups (cached per round
    by both raw sequence and expanded sequence)."""
    def __init__(self, shapes, probes, base=7000):
        self.shapes, self.probes, self.base, self.c = shapes, probes, base, {}
        self.sc_by_exp = {}

    def info(self, seq):
        seq = tuple(seq)
        v = self.c.get(seq)
        if v is None:
            ex_seq = tuple(expand_sequence(list(seq)))
            sc = self.sc_by_exp.get(ex_seq)
            if sc is None:
                sc = self.sc_by_exp[ex_seq] = score_fam(ex_seq, self.shapes, seeds=2, base=self.base)
            ev = RMB.evaluate(seq, self.probes)
            cells = [float(ev["per"][p]["pass"]) for p in PROBE_ORDER] + [float(x) for x in sc["per"]]
            v = self.c[seq] = {"sc": sc, "ev": ev, "cells": cells,
                               "R": reward(cells, sc["kills"]), "kills": sc["kills"]}
        return v


def pool_predicted_shapes(weighted_preds):
    """Combines group-level 4-axis Gaussian predictions [(pred_shape, n_units), ...]
    into the round-level predicted 4-axis Gaussian shape before scoring."""
    if not weighted_preds:
        z = {k: 5.5 for k in RUBRIC_AXES}
        s = {k: 1.15 for k in RUBRIC_AXES}
        return {"mean": z, "spread": s, "mean_vector": [5.5] * 4, "spread_vector": [1.15] * 4}
    tot = sum(max(1, w) for _, w in weighted_preds)
    mean_acc = np.zeros(4, dtype=float)
    var_acc = np.zeros(4, dtype=float)
    for pred, w in weighted_preds:
        wt = max(1, w) / tot
        m = np.asarray(pred["mean_vector"], dtype=float)
        sp = np.asarray(pred["spread_vector"], dtype=float)
        mean_acc += wt * m
        var_acc += wt * (sp ** 2 + m ** 2)
    spread_acc = np.sqrt(np.maximum(0.35 ** 2, var_acc - mean_acc ** 2))
    return {
        "mean": {k: round(float(mean_acc[i]), 4) for i, k in enumerate(RUBRIC_AXES)},
        "spread": {k: round(float(spread_acc[i]), 4) for i, k in enumerate(RUBRIC_AXES)},
        "mean_vector": [round(float(x), 4) for x in mean_acc],
        "spread_vector": [round(float(x), 4) for x in spread_acc],
    }


# ------------------------------------------------------------------ proposers
class RandomProposer:
    """Control arm: uses run_macro_bank.batch() (exact prior sampling, untrained neutral shape prior)."""
    def __init__(self, rng, bank, probes=None, bloated=None):
        self.rng, self.bank = rng, bank
        self.probes = probes
        self.bloated = bloated
        self._sg = {}
        self.predictions = {}

    def get_shared(self, seq):
        if self.probes is None:
            return np.zeros(3 * len(PROBE_ORDER))
        if self.bloated is None:
            self.bloated = build_bloated(self.probes)
        return shared_grid(seq, self.probes, self.bloated)

    def predict_shape(self, seq=None, cells18=None):
        """Untrained neutral prior shape (midpoint 5.5 on each 1..10 axis, spread 1.15)."""
        anchor = [5.5, 5.5, 5.5, 5.5]
        sp = [1.15, 1.15, 1.15, 1.15]
        return {
            "mean": {k: anchor[i] for i, k in enumerate(RUBRIC_AXES)},
            "spread": {k: sp[i] for i, k in enumerate(RUBRIC_AXES)},
            "mean_vector": list(anchor),
            "spread_vector": list(sp),
        }

    def propose(self, seq, k, cells18, gid, rno):
        cands = batch(seq, self.rng, k, self.bank, "bank")
        pred = self.predict_shape(seq, cells18)
        self.predictions[gid] = (None, [], pred)
        return [(c, {"parent": tuple(seq), "gid": gid, "predicted_shape": pred}) for c in cands]


class NetProposer:
    """Single-net proposer:
      1. Chooses a mutation (batch of one-edit sequences) and assigns each unit a color ID.
      2. BEFORE that mutation runs through the machine, predicts the 4-axis Gaussian shape
         (mean + spread on A, B, C, D) of those units."""
    def __init__(self, policy, nprng, bank, probes, book, prov, tag):
        self.policy, self.nprng, self.bank, self.probes = policy, nprng, bank, probes
        self.book, self.prov, self.tag = book, prov, tag
        self.pstates = {}
        self.predictions = {}
        self._sg = {}
        self.bloated = build_bloated(probes)

    def get_shared(self, seq):
        return shared_grid(seq, self.probes, self.bloated)

    def predict_shape(self, ps, rows=None):
        return self.policy.predict_shape(ps, rows=rows)

    def propose(self, seq, k, cells18, gid, rno):
        shared = self.get_shared(seq)
        ps = build_pstate(seq, cells18, self.bank, self.probes, self.book,
                          engine_id="B", shared=shared)
        self.pstates[gid] = ps
        self.policy.forward(ps)
        sampled = self.policy.sample_batch(ps, k, self.nprng, {tuple(seq)})
        rows = [r for _, _, r, _, _ in sampled]
        # Step 2: Predict the 4-axis shape BEFORE the mutation runs through the machine
        pred_shape = self.policy.predict_shape(ps, rows=rows)
        self.predictions[gid] = (ps, rows, pred_shape)
        out = []
        for edit, child, row, q_mix, q_net in sampled:
            eid = self.book.next_id(self.tag, rno)
            self.book.register_unit(eid, edit, child)
            self.prov.derive(seq, child, edit, eid)
            out.append((child, {"edit": edit, "eid": eid, "row": row, "q_mix": q_mix,
                                "q_net": q_net, "gid": gid, "parent": tuple(seq),
                                "child": tuple(child), "predicted_shape": pred_shape}))
        return out


# Expose NetProposer on net_policy as well for direct import
NP.NetProposer = NetProposer


# ------------------------------------------------------------------ micro phase (Engine B, proposer injected)
def micro_phase(base, probes, rno, bank, srng, used, prop, book, tag):
    A = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
    B = draw_shapes_by_block(srng, TRAIN_BLOCKS, 3, used, TRAIN_POOL)
    S = Scorer(A, probes)
    base = tuple(base)
    S.info(base)
    gen1 = prop.propose(base, 20, S.info(base)["cells"], f"r{rno}:base", rno)
    cands = [base] + [c for c, _ in gen1]
    scr = sorted(((S.info(s)["sc"], s) for s in cands),
                 key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
    kids_meta = []
    kids = []
    for gi, (_, p) in enumerate(scr[:4]):
        got = prop.propose(p, 2, S.info(p)["cells"], f"r{rno}:p{gi}", rno)
        kids += [c for c, _ in got]
        kids_meta += got
    pool = [s for _, s in scr[:4]] + kids + [base]
    pool = list(dict.fromkeys(pool))
    conf = sorted(((evaluate_fresh(s, B, probes), s) for s in pool),
                  key=lambda t: (rank_fresh_fb(t[0]), len(t[1])))
    champ = conf[0][0] if conf else None

    # ---- Cross-examination rubric grading & shape prediction scoring
    bloated = getattr(prop, "bloated", None) or build_bloated(probes)
    get_shared = getattr(prop, "get_shared", None)

    all_proposals = [("g1", child, meta) for child, meta in gen1] + [("g2", child, meta) for child, meta in kids_meta]
    unit_grades = []
    by_gid_grades = {}
    for _gen, child, meta in all_proposals:
        sh = get_shared(child) if get_shared is not None else shared_grid(child, probes, bloated)
        ug = grade_sequence(child, probes, bloated, S, shared=sh)
        unit_grades.append(ug)
        by_gid_grades.setdefault(meta.get("gid", f"r{rno}:base"), []).append(ug)

    # Pool the predictions made BEFORE the mutations ran through the machine
    round_preds = []
    shape_groups = []
    if hasattr(prop, "predictions"):
        for gid, g_grades in by_gid_grades.items():
            if gid in prop.predictions:
                ps_g, rows_g, pred_g = prop.predictions[gid]
                round_preds.append((pred_g, len(g_grades)))
                if ps_g is not None:
                    shape_groups.append((ps_g, rows_g, actual_distribution(g_grades)))

    round_pred_shape = pool_predicted_shapes(round_preds)
    round_actual_dist = actual_distribution(unit_grades)
    round_score = score_shape_prediction(round_pred_shape, round_actual_dist)
    unit_accs = round_score["unit_accuracies"]
    mean_unit_acc = st.mean(unit_accs) if unit_accs else 0.0

    # Identify the sequence that made it through the machine with the best 4-axis distribution
    best_idx = round_actual_dist["best_unit_idx"]
    best_rubric_seq = list(all_proposals[best_idx][1]) if best_idx is not None else list(base)

    stats_rows, batch_items = [], []
    for idx, (gen, child, meta) in enumerate(all_proposals):
        par = meta["parent"]
        ci = S.info(child)
        pi_ = S.info(par)
        delta = ci["R"] - pi_["R"]
        ug = unit_grades[idx]
        u_acc = unit_accs[idx] if idx < len(unit_accs) else round_score["reward"]
        u_band = round_score["unit_bands"][idx] if idx < len(round_score["unit_bands"]) else round_score["band"]
        stats_rows.append((gen, ci["R"], delta, ci["kills"] > 0))
        if "edit" in meta:
            kind = grid_kind(ci["cells"], pi_["cells"])
            tok = meta["edit"][3]
            book.see_variant(child, ci["cells"])
            # Brightness tracks prediction accuracy (centered around 0.5 so [0, 1] maps to [-0.5, +0.5])
            acc_credit = u_acc - 0.5
            book.record_unit_rubric(meta["eid"], meta["edit"], ug, acc_credit, kind=kind)
            batch_items.append(dict(
                gid=meta["gid"],
                delta=u_acc,              # REINFORCE trains on prediction accuracy
                transfer_delta=delta,
                pred_acc=u_acc,
                pred_acc_centered=u_acc - mean_unit_acc,
                unit_band=u_band,
                rubric=ug,
                meta=meta,
                R=ci["R"],
                Rp=pi_["R"],
                cells=ci["cells"],
                kind=kind,
                gen=gen,
                child=tuple(child),
            ))

    shape_eval = {
        "predicted_shape": {
            "mean": round_pred_shape["mean"],
            "spread": round_pred_shape["spread"],
        },
        "actual_distribution": {
            "mean": round_actual_dist["mean"],
            "spread": round_actual_dist["spread"],
            "mean_combined": round_actual_dist["mean_combined"],
            "max_combined": round_actual_dist["max_combined"],
            "best_rubric_seq": best_rubric_seq,
            "n_units": round_actual_dist["n_units"],
        },
        "band_hit": round_score["band"],
        "reward": round_score["reward"],
        "z_score": round_score["z_score"],
        "frac_within_1sd": round_score["frac_within_1sd"],
        "frac_within_2sd": round_score["frac_within_2sd"],
        "frac_within_3sd": round_score["frac_within_3sd"],
        "shape_groups": shape_groups,
    }
    return champ, conf, A, B, S, base, stats_rows, batch_items, shape_eval


def summarise_props(rows):
    out = {}
    for g in ("g1", "g2"):
        r = [x for x in rows if x[0] == g]
        if r:
            out[g] = {"n": len(r), "mean_R": round(st.mean(x[1] for x in r), 4),
                      "mean_delta": round(st.mean(x[2] for x in r), 4),
                      "frac_improve": round(st.mean(x[2] > 1e-9 for x in r), 3),
                      "frac_kill": round(st.mean(x[3] for x in r), 3)}
    return out


# ------------------------------------------------------------------ cross tests
def cross_all(seq, probes, X, Hb):
    ev = RMB.evaluate(seq, probes)
    sx = score_fam(seq, X, seeds=2, base=9400)
    sh = score_fam(seq, Hb, seeds=2, base=9400)
    mean_fit, min_fit, _ = mean_shape_fitness(seq, probes, "BALANCED")
    grid = grid_vector([float(ev["per"][p]["pass"]) for p in PROBE_ORDER], sx["per"], sh["per"])
    return {"gate": bool(ev["gate"]), "gate_bounty": ev["bounty"],
            "fresh": round(sx["transfer"], 3), "fresh_mean": round(sx["mean_tr"], 3), "fresh_kills": sx["kills"],
            "unseen": round(sh["transfer"], 3), "unseen_mean": round(sh["mean_tr"], 3), "unseen_kills": sh["kills"],
            "shape": round(mean_fit, 2), "grid21": grid}


def matched_probe(policy, ps, X, probes):
    """Policy evaluation at a fixed state on shapes X."""
    SX = Scorer(X, probes, base=9400)
    Rp = SX.info(ps.seq)["R"]
    Rv = np.array([SX.info(apply_edit(ps.seq, e))["R"] for e in ps.edits])
    pn = policy.forward(ps)
    p0 = ps.p0
    d = Rv - Rp
    return {"n_edits": len(ps.edits), "R_base": round(float(Rp), 4),
            "E_R_prior": round(float(p0 @ Rv), 4), "E_R_net": round(float(pn @ Rv), 4),
            "E_delta_prior": round(float(p0 @ d), 4), "E_delta_net": round(float(pn @ d), 4),
            "P_improve_prior": round(float(p0[d > 1e-9].sum()), 4),
            "P_improve_net": round(float(pn[d > 1e-9].sum()), 4),
            "best_edit_R": round(float(Rv.max()), 4)}


# ------------------------------------------------------------------ one line
def run_line(arm, line, seed, probes, policy=None, tag=""):
    if arm not in ("random", "net", "net_warm", "net_frozen"):
        raise ValueError(f"Unsupported arm '{arm}'. Only 'random' and 'net' are supported (ABC layer is retired).")
    bank = DiverseFreshBank(cap=8, prefix="FRESH")
    rng = random.Random(seed)
    srng = random.Random(1000 + seed + (0 if line == "m0" else 500))
    used = set()
    book, prov = TokenBook(), Provenance()
    base = BASES[line]
    prov.root(base)
    learn = arm in ("net", "net_warm")

    if arm == "random":
        prop = RandomProposer(rng, bank, probes=probes)
        policy_ret = None
    else:
        if policy is None:
            policy = EditPolicy(seed=seed, hidden=HIDDEN, lr=LR, kl_coef=KL)
            if arm in ("net_warm", "net_frozen") and INIT:
                policy.load(INIT)
        prop = NetProposer(policy, np.random.default_rng(7919 * seed + 13), bank, probes, book, prov,
                           f"{arm}-{line}-{seed}")
        policy_ret = policy

    os.makedirs(OUTDIR, exist_ok=True)
    ledger = open(os.path.join(OUTDIR, f"{tag}{arm}_{line}_{seed}.ledger.jsonl"), "w") if arm != "random" else None
    rounds = []
    try:
        for rno in range(1, ROUNDS + 1):
            t0 = time.time()
            if hasattr(prop, "predictions"):
                prop.predictions.clear()
            champ, conf, A, B, S, base_in, prows, items, shape_eval = micro_phase(
                base, probes, rno, bank, srng, used, prop, book, arm
            )
            train = None
            shape_train = None
            if arm != "random" and items:
                # Train proposal distribution via REINFORCE on shape prediction accuracy
                bi = [{"gid": it["gid"], "delta": it["pred_acc"]} for it in items]
                advs = policy.advantages(bi)
                groups, by = [], {}
                for it, b in zip(items, bi):
                    w = it["meta"]["q_net"] / it["meta"]["q_mix"]
                    by.setdefault(it["gid"], []).append((it["meta"]["row"], w, advs[id(b)]))
                    it["adv"] = advs[id(b)]
                for gid, samples in by.items():
                    groups.append((prop.pstates[gid], samples))
                if learn:
                    train = policy.update(groups)
                    shape_train = policy.update_shape(shape_eval["shape_groups"])
                    policy.observe_round(shape_eval["actual_distribution"])
                if ledger:
                    for it in items:
                        m = it["meta"]
                        ledger.write(json.dumps({
                            "eid": m["eid"], "round": rno, "gen": it["gen"], "parent": list(m["parent"]),
                            "edit": [m["edit"][0], m["edit"][1], m["edit"][2], m["edit"][3]],
                            "tok_class": token_class(m["edit"][3]) if m["edit"][3] else None,
                            "q_net": round(m["q_net"], 6), "q_mix": round(m["q_mix"], 6),
                            "rubric_axes": it["rubric"]["axes"],
                            "rubric_combined": it["rubric"]["combined"],
                            "pred_acc": round(it["pred_acc"], 4),
                            "unit_band": it["unit_band"],
                            "round_band": shape_eval["band_hit"],
                            "round_reward": shape_eval["reward"],
                            "R": round(it["R"], 4), "R_parent": round(it["Rp"], 4),
                            "delta": round(it["transfer_delta"], 4),
                            "adv": round(it["adv"], 3), "kind": it["kind"],
                            "cells18": [round(c, 3) for c in it["cells"]]}) + "\n")

            # ---- crunch / macro / advance: adopted code, unchanged
            cr = ({"banked": [], "reason": "no micro champion"} if champ is None else
                  crunch_fresh_multi(conf, bank, rno, srng, used))
            _, macro_b = macro_phase_fresh_fb(probes, bank, B)
            if macro_b is not None:
                nb = (macro_b["seq"][0],)
            elif champ is not None:
                nb = tuple(champ["seq"])
            else:
                nb = tuple(base)
            X = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
            Hb = draw_shapes_by_block(srng, HELD_OUT_BLOCKS, 2, used, TRAIN_POOL)
            rec = {
                "round": rno,
                "base_in": list(base),
                "champ": list(nb),
                "predicted_shape": shape_eval["predicted_shape"],
                "actual_distribution": shape_eval["actual_distribution"],
                "band_hit": shape_eval["band_hit"],
                "reward": shape_eval["reward"],
                "z_score": shape_eval["z_score"],
                "cross": cross_all(nb, probes, X, Hb),
                "props": summarise_props(prows),
                "bank": sorted(bank.entries),
                "banked": cr.get("banked"),
                "secs": round(time.time() - t0, 2),
            }

            if arm != "random" and prop.pstates:
                ps0 = prop.pstates[f"r{rno}:base"]
                mt = policy.metrics(ps0)
                byop, bycls = policy.class_mass(ps0)
                rec["net"] = {
                    "train": train,
                    "shape_train": shape_train,
                    "predicted_shape": shape_eval["predicted_shape"],
                    "actual_distribution": shape_eval["actual_distribution"],
                    "band_hit": shape_eval["band_hit"],
                    "reward": shape_eval["reward"],
                    "z_score": shape_eval["z_score"],
                    "state_metrics": {k: round(v, 4) for k, v in mt.items()},
                    "op_mass": {k: round(v, 3) for k, v in byop.items()},
                    "class_mass": {k: round(v, 3) for k, v in bycls.items()},
                }
                if PROBE_EVERY and rno % PROBE_EVERY == 0:
                    rec["net"]["matched_probe"] = matched_probe(policy, ps0, X, probes)
            rounds.append(rec)
            base = nb
        tt = book.table()
        champs = {f"{arm}-{line}-{seed}": list(base)}
        if arm != "random":
            html_report(book, champs, os.path.join(OUTDIR, f"{tag}{arm}_{line}_{seed}.colours.html"),
                        title=f"{arm} {line} seed {seed}: token colours")
        return {"arm": arm, "line": line, "seed": seed, "rounds": rounds, "final": list(base),
                "final_provenance": prov.of(base), "bank": bank.snapshot(),
                "token_table": tt if arm != "random" else None}, policy_ret
    finally:
        if ledger:
            ledger.close()
        bank.uninstall()


# ------------------------------------------------------------------ summary
def _lines(d):
    return d["runs"]


def table_row(runs, last_k=None):
    def pick(r, key):
        rs = r["rounds"] if last_k is None else r["rounds"][-last_k:]
        return st.mean(x["cross"][key] for x in rs)
    return {k: round(st.mean(pick(r, k) for r in runs), 3)
            for k in ("gate_bounty", "fresh", "unseen", "shape")}


def paired_boot(a, b, n=4000, seed=1):
    """mean(b-a) over lines with a bootstrap 95% interval (lines are the unit)."""
    diffs = [y - x for x, y in zip(a, b)]
    rs = random.Random(seed)
    means = sorted(st.mean(rs.choice(diffs) for _ in diffs) for _ in range(n))
    return round(st.mean(diffs), 4), (round(means[int(0.025 * n)], 4), round(means[int(0.975 * n)], 4))


def summarize(paths):
    data = {}
    for p in paths:
        d = json.load(open(p))
        for r in d["runs"]:
            data.setdefault(r["arm"], []).append(r)
    for arm in data:
        data[arm].sort(key=lambda r: (r["line"], r["seed"]))
    print(f"{'arm':12s} {'lines':>5s} | final round: gate fresh unseen shape | mean of last 10 rounds | mean of all rounds")
    for arm, runs in data.items():
        f, l10, al = table_row(runs, 1), table_row(runs, 10), table_row(runs)
        print(f"{arm:12s} {len(runs):5d} | {f['gate_bounty']:.2f} {f['fresh']:.2f} {f['unseen']:.2f} {f['shape']:.1f}"
              f" | {l10['gate_bounty']:.2f} {l10['fresh']:.2f} {l10['unseen']:.2f} {l10['shape']:.1f}"
              f" | {al['gate_bounty']:.2f} {al['fresh']:.2f} {al['unseen']:.2f} {al['shape']:.1f}")
    for arm, runs in data.items():
        all_rounds = [x for r in runs for x in r["rounds"] if "reward" in x]
        if all_rounds:
            mean_rew = st.mean(x["reward"] for x in all_rounds)
            bands = {}
            for x in all_rounds:
                b = x["band_hit"]
                bands[b] = bands.get(b, 0) + 1
            print(f"  {arm:10s} prediction accuracy: mean reward={mean_rew:.4f}, band counts={bands}")


# ------------------------------------------------------------------ main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize(sys.argv[2:])
        return
    probes = build_probes()
    os.makedirs(OUTDIR, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "pretrain":
        seeds = [int(s) for s in os.environ.get("NET_TRAIN_SEEDS", "101,102,103,104").split(",")]
        out = os.environ.get("NET_SAVE", os.path.join(OUTDIR, "pretrained.npz"))
        policy = EditPolicy(seed=0, hidden=HIDDEN, lr=LR, kl_coef=KL)
        for line in ("m0", "l0"):
            for s in seeds:
                r, policy = run_line("net", line, s, probes, policy=policy, tag="pretrain_")
                last = r["rounds"][-1]["cross"]
                print(f"pretrain {line} {s} final={r['final']} gate={last['gate_bounty']} fresh={last['fresh']} "
                      f"unseen={last['unseen']}", flush=True)
        policy.save(out)
        print("saved", out)
        return
    out_path = os.path.join(HERE, os.environ.get("NET_OUT", f"net_engine_results{TAG}.json"))
    if os.path.exists(out_path) and not os.environ.get("NET_FORCE"):
        sys.exit(f"{out_path} exists; baselines stay frozen. Set NET_OUT to a new name.")
    res = {"method": "single_net_prediction_machine", "rounds": ROUNDS, "lr": LR, "kl": KL, "hidden": HIDDEN, "runs": []}
    t0 = time.time()
    for arm in ARMS:
        for line in ("m0", "l0"):
            for s in SEEDS:
                r, _ = run_line(arm, line, s, probes, tag=TAG)
                res["runs"].append(r)
                json.dump(res, open(out_path, "w"), indent=2)
                c = r["rounds"][-1]["cross"]
                mean_pred_rew = st.mean(x["reward"] for x in r["rounds"])
                bands = [x["band_hit"] for x in r["rounds"]]
                print(f"{arm:10s} {line} s={s} final={r['final']} gate={c['gate_bounty']} fresh={c['fresh']} "
                      f"unseen={c['unseen']} shape={c['shape']} pred_rew={mean_pred_rew:.3f} bands={bands} ({time.time() - t0:.0f}s)",
                      flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
