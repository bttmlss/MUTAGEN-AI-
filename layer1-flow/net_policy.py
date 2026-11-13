#!/usr/bin/env python3
"""net_policy: single-net policy and 4-axis shape prediction machine (2026-11-08).

Hand-written forward + backward, numpy only (no torch).

WHAT THE SINGLE NET DOES EACH ROUND (in this order):
  1. It CHOOSES a mutation — a set of sequences (variants of the base sequence,
     one edit each: replace, insert, delete, swap).
  2. BEFORE that mutation runs through the machine, it PROPOSES ITS SHAPE —
     its guess of the 4-axis Gaussian distribution (mean grade 1..10 on each
     of the 4 axes A, B, C, D plus per-axis spread/std) of those units after
     they go through the machine.

THE PRIOR (untrained net == prior exactly):
  prior_edit_probs() computes in closed form the exact probability the baseline
  random propose(arm="bank") gives every edit. The net is a residual on it:
      pi(edit) = softmax( log p0(edit) + c(edit) ),   c = S_MAX * tanh(s / S_MAX)
  Output weights start at zero, so an untrained net proposes with the exact
  baseline distribution and starts its shape prediction at the neutral rubric
  midpoint (5.5 on each 1..10 axis, spread 1.0).

TRAINING (prediction accuracy only):
  REINFORCE updates the proposal distribution using the percentile accuracy score
  of the shape prediction, and the shape prediction head updates toward the
  actual 4-axis rubric distribution.
"""
import math

import numpy as np

from moves import MACROS, MOVE_ORDER, VOCAB, expand_sequence
from net_tokens import CLASSES, GATE_CELLS, N_LEARN, RUBRIC_AXES

OPS = ["replace", "insert", "delete", "swap"]
LMAX = 24            # inserts are not offered beyond this length
S_MAX = 4.0          # bound on the learned log-odds shift
EPS_MIX = 0.05       # sample from (1-eps)*pi + eps*p0
ENGINES = ["A", "B", "C", "D"]
N_ENGINES = len(ENGINES)
SHARED_A = len(GATE_CELLS)   # one bounty value per gate probe
SHARED_C = len(GATE_CELLS)   # one shape-fitness value per gate probe
SHARED_D = len(GATE_CELLS)   # one shrink value per gate probe
SHARED_DIM = SHARED_A + SHARED_C + SHARED_D
TOKEN_DIM = len(CLASSES) + 4 + len(MOVE_ORDER)       # colour facts (10) + type histogram (17)
ACTION_DIM = 4 + 3 + 3 * TOKEN_DIM
STATE_DIM = N_ENGINES + 4 + len(MOVE_ORDER) + N_LEARN + 7 + 3 + SHARED_DIM
N_AXES = len(RUBRIC_AXES)

# ---- moving anchor for the shape prediction (target-drift fix, 2026-11-09)
# The score distribution drifts over a run (means saturate upward, spreads collapse),
# so the shape head predicts a BOUNDED RESIDUAL around a moving anchor instead of an
# absolute value around the neutral midpoint.  The anchor is a count-adaptive EMA of
# the round-level actual mean/spread: alpha_n = max(ANCHOR_ALPHA, 1/n), i.e. a plain
# running mean for the first few rounds, then an exponential forget.  Round 1 (n=0)
# anchors at the neutral midpoint, so the untrained prediction is unchanged.
ANCHOR_ALPHA = 0.3
RES_MEAN = 1.5       # max |mean shift| the head may add (grade points)
RES_SPREAD = 0.4     # max log-spread shift the head may add
SHAPE_LR = 0.004     # head step size (legacy 4e-2 saturated the tanh and froze the head)
SPREAD_LO, SPREAD_HI = 0.35, 4.0


# ------------------------------------------------------------------ edits + exact prior
def apply_edit(seq, edit):
    op, i, j, tok = edit
    s = list(seq)
    if op == "replace":
        s[i] = tok
    elif op == "insert":
        s.insert(i, tok)
    elif op == "delete":
        del s[i]
    elif op == "swap":
        s[i], s[j] = s[j], s[i]
    return tuple(s)


def prior_edit_probs(seq, live_bank):
    """{edit: probability} under run_macro_bank.propose(seq, rng, bank, 'bank'), with
    identity edits removed and the rest renormalised. Edits are (op, i, j, token)."""
    seq = tuple(seq)
    L = len(seq)
    live = list(live_bank)
    nb = len(live)
    macro_keys = list(MACROS.keys())
    nV, nM = len(VOCAB), len(macro_keys)
    if nb:
        w_pe, w_mi, w_bs, w_bi = 0.45, 0.10, 0.15, 0.30
    else:
        w_pe, w_mi, w_bs, w_bi = 0.45, 0.55, 0.0, 0.0
    nops = 3 + (1 if L > 1 else 0)
    pe = w_pe / nops
    mass = {}

    def add(key, m):
        mass[key] = mass.get(key, 0.0) + m
    for i in range(L):
        for t in VOCAB:
            add(("replace", i, -1, t), pe / (L * nV))
    for i in range(L + 1):
        for t in VOCAB:
            add(("insert", i, -1, t), pe / ((L + 1) * nV))
    if L > 1:
        for i in range(L):
            add(("delete", i, -1, None), pe / L)
    for i in range(L):
        for j in range(L):
            add(("swap", i, j, None), pe / (L * L))
    for i in range(L + 1):
        for t in macro_keys:
            add(("insert", i, -1, t), w_mi / ((L + 1) * nM))
    if nb:
        for i in range(L):
            for t in live:
                add(("replace", i, -1, t), w_bs / (L * nb))
        for i in range(L + 1):
            for t in live:
                add(("insert", i, -1, t), w_bi / ((L + 1) * nb))
    out = {}
    for e, m in mass.items():
        op, i, j, t = e
        if op == "replace" and seq[i] == t:
            continue
        if op == "swap" and (i == j or seq[i] == seq[j]):
            continue
        if op == "insert" and L >= LMAX:
            continue
        out[e] = m
    z = sum(out.values())
    return {e: m / z for e, m in out.items()}


# ------------------------------------------------------------------ features
_HIST_CACHE = {}


def type_hist(name):
    """17-dim normalised histogram of the singles a token expands to (cached per definition)."""
    combo = tuple(MACROS[name]) if name in MACROS else None
    key = (name, combo)
    h = _HIST_CACHE.get(key)
    if h is None:
        ex = expand_sequence([name])
        h = np.zeros(len(MOVE_ORDER))
        for m in ex:
            if m in MOVE_ORDER:
                h[MOVE_ORDER.index(m)] += 1
        h /= max(1.0, h.sum())
        _HIST_CACHE[key] = h
    return h


def seq_hist(seq):
    ex = expand_sequence(list(seq))
    h = np.zeros(len(MOVE_ORDER))
    for m in ex:
        if m in MOVE_ORDER:
            h[MOVE_ORDER.index(m)] += 1
    return h / max(1.0, h.sum()), len(ex)


_SHAPE_CACHE = {}


def shape_descriptors(seq, probes):
    """7 dims: what the sequence leaves on the gate probes (from shape_fitness descriptors)."""
    import random as _r
    from expr import depth, node_count
    from fastmoves import apply_sequence_fast
    from run_design_b import PROBE_TEST_SEEDS
    from run_macro_bank import PROBE_ORDER
    from shape_fitness import extract_term_descriptors
    key = (tuple(seq), tuple(tuple(MACROS[t]) if t in MACROS else None for t in seq))
    v = _SHAPE_CACHE.get(key)
    if v is not None:
        return v
    acc = np.zeros(7)
    for p in PROBE_ORDER:
        eq = probes[p].equation
        tr = apply_sequence_fast(eq, list(seq), _r.Random(PROBE_TEST_SEEDS[p]), track_idx=True,
                                 hard_stop=True, render_states=False)
        fin = tr["states"][-1]
        terms = extract_term_descriptors(fin)
        nt = max(1, len(terms))
        acc += np.array([
            min(3.0, node_count(fin) / max(1, node_count(eq))),
            depth(fin) / 10.0,
            sum(t["factor_count"] for t in terms) / nt / 4.0,
            sum(t["is_factored_group"] for t in terms) / nt,
            sum(t["is_symmetric_pair"] for t in terms) / nt,
            sum(t["power_order"] for t in terms) / nt / 4.0,
            nt / 10.0])
    v = acc / len(PROBE_ORDER)
    if len(_SHAPE_CACHE) > 20000:
        _SHAPE_CACHE.clear()
    _SHAPE_CACHE[key] = v
    return v


def bank_summary(bank_entries):
    if not bank_entries:
        return np.zeros(3)
    pun = [e["punch"] for e in bank_entries.values()]
    fr = [e["fire_rate"] for e in bank_entries.values()]
    cov = np.zeros(len(MOVE_ORDER))
    for e in bank_entries.values():
        for m in expand_sequence(list(e["combo"])):
            if m in MOVE_ORDER:
                cov[MOVE_ORDER.index(m)] = 1.0
    return np.array([sum(pun) / len(pun) / 14.0, sum(fr) / len(fr), cov.mean()])


def engine_onehot(engine_id):
    """One-hot for which engine strip anchor the state features represent."""
    oh = np.zeros(N_ENGINES)
    if engine_id in ENGINES:
        oh[ENGINES.index(engine_id)] = 1.0
    return oh


def state_features(seq, cells18, bank, probes, engine_id="B", shared=None):
    """x for the net: engine-ID one-hot, sequence, the sequence's own grid
    (the cross-examination), shape, bank, and the SHARED GRID."""
    h, exlen = seq_hist(seq)
    nbank = sum(1 for t in seq if t in bank.entries)
    head = np.array([min(len(seq), 8) / 8.0, min(exlen, 16) / 16.0,
                     len(bank.entries) / 8.0, min(nbank, 4) / 4.0])
    if shared is None:
        shared = np.zeros(SHARED_DIM)
    return np.concatenate([engine_onehot(engine_id), head, h, np.asarray(cells18, float),
                           shape_descriptors(seq, probes), bank_summary(bank.entries),
                           np.asarray(shared, float)])


# ------------------------------------------------------------------ per-state prepared object
class PState:
    """Everything about one (sequence, grid, bank) state the net needs to score its edits."""
    def __init__(self, seq, x, edits, p0, A):
        self.seq, self.x, self.edits, self.p0, self.A = tuple(seq), x, edits, p0, A
        self.logp0 = np.log(p0)
        self.cache = None          # filled by forward


def build_pstate(seq, cells18, bank, probes, book, engine_id="B", shared=None):
    seq = tuple(seq)
    prior = prior_edit_probs(seq, list(bank.entries))
    edits = list(prior)
    p0 = np.array([prior[e] for e in edits])
    names = sorted({e[3] for e in edits if e[3] is not None} | set(seq))
    tf = {t: np.concatenate([np.array(book.features(t)), type_hist(t)]) for t in names}
    zero = np.zeros(TOKEN_DIM)
    L = len(seq)
    A = np.zeros((len(edits), ACTION_DIM))
    for r, (op, i, j, t) in enumerate(edits):
        row = A[r]
        row[OPS.index(op)] = 1.0
        row[4] = i / max(1, L)
        row[5] = 1.0 if i == 0 else 0.0
        row[6] = 1.0 if i >= L else 0.0
        o = 7
        row[o:o + TOKEN_DIM] = tf[t] if t is not None else zero
        row[o + TOKEN_DIM:o + 2 * TOKEN_DIM] = tf[seq[i]] if i < L else zero
        row[o + 2 * TOKEN_DIM:o + 3 * TOKEN_DIM] = tf[seq[j]] if (op == "swap") else zero
    x = state_features(seq, cells18, bank, probes, engine_id, shared)
    return PState(seq, x, edits, p0, A)


# ------------------------------------------------------------------ the single net
class EditPolicy:
    def __init__(self, seed=0, hidden=48, lr=5e-3, kl_coef=0.02, wd=1e-4, clip=1.0,
                 eps_mix=EPS_MIX):
        rs = np.random.RandomState(seed)
        self.H = hidden
        self.params = {
            "Ws": rs.randn(STATE_DIM, hidden) / math.sqrt(STATE_DIM),
            "Wa": rs.randn(ACTION_DIM, hidden) / math.sqrt(ACTION_DIM),
            "b": np.zeros(hidden),
            "v": np.zeros(hidden),          # zero => untrained net == baseline prior exactly
        }
        # Shape prediction head (4-axis mean in [1, 10] + 4-axis spread in [0.35, 4.0]).
        # Zero-initialized so an untrained net starts at the neutral rubric midpoint
        # (5.5 on each axis, spread 1.15) and learns the true shape from experience.
        self.shape_params = {
            "Wm": np.zeros((hidden, N_AXES)),
            "bm": np.zeros(N_AXES),
            "Wsp": np.zeros((hidden, N_AXES)),
            "bsp": np.zeros(N_AXES),
        }
        self.lr, self.kl_coef, self.wd, self.clip, self.eps_mix = lr, kl_coef, wd, clip, eps_mix
        # moving anchor (neutral until a round has been observed)
        self.anchor_m = np.full(N_AXES, 5.5)
        self.anchor_s = np.full(N_AXES, 1.15)
        self.anchor_n = 0
        self.m = {k: np.zeros_like(p) for k, p in self.params.items()}
        self.vv = {k: np.zeros_like(p) for k, p in self.params.items()}
        self.shape_m = {k: np.zeros_like(p) for k, p in self.shape_params.items()}
        self.shape_vv = {k: np.zeros_like(p) for k, p in self.shape_params.items()}
        self.t = 0
        self.shape_t = 0
        self.sigma = None                    # running std of raw advantages
        self.history = []
        self.shape_history = []

    # ---- forward (proposal distribution)
    def forward(self, ps, params=None):
        P = params or self.params
        pre = (ps.x @ P["Ws"])[None, :] + ps.A @ P["Wa"] + P["b"]
        h = np.tanh(pre)
        s = h @ P["v"]
        c = S_MAX * np.tanh(s / S_MAX)
        z = ps.logp0 + c
        z = z - z.max()
        pi = np.exp(z)
        pi /= pi.sum()
        ps.cache = (h, s, c, pi)
        return pi

    def pi_net(self, ps):
        return self.forward(ps)

    def pi_mix(self, ps):
        return (1 - self.eps_mix) * self.forward(ps) + self.eps_mix * ps.p0

    # ---- shape prediction (made BEFORE the mutation runs through the machine)
    def _pooled_hidden(self, ps, rows=None):
        if ps.cache is None:
            self.forward(ps)
        h, _s, _c, pi = ps.cache
        if rows is not None and len(rows) > 0:
            return h[np.asarray(rows, dtype=int)].mean(axis=0)
        return pi @ h

    def predict_shape(self, ps, rows=None):
        """Predicts the 4-axis Gaussian distribution (mean grade 1..10 per axis +
        spread/std per axis) for the units about to be run through the machine."""
        hbar = self._pooled_hidden(ps, rows=rows)
        SP = self.shape_params
        raw_m = hbar @ SP["Wm"] + SP["bm"]
        mean_vec = np.clip(self.anchor_m + RES_MEAN * np.tanh(raw_m), 1.0, 10.0)

        raw_sp = hbar @ SP["Wsp"] + SP["bsp"]
        spread_vec = np.clip(self.anchor_s * np.exp(RES_SPREAD * np.tanh(raw_sp)), SPREAD_LO, SPREAD_HI)

        return {
            "mean": {k: round(float(mean_vec[i]), 4) for i, k in enumerate(RUBRIC_AXES)},
            "spread": {k: round(float(spread_vec[i]), 4) for i, k in enumerate(RUBRIC_AXES)},
            "mean_vector": [round(float(x), 4) for x in mean_vec],
            "spread_vector": [round(float(x), 4) for x in spread_vec],
        }

    def update_shape(self, shape_groups, steps=4):
        """Updates the shape prediction head (Wm, bm, Wsp, bsp) toward the actual
        4-axis distribution of proposed units.
        shape_groups: list of (ps, rows, actual_dist_dict)."""
        valid = [(ps, rows, ad) for ps, rows, ad in shape_groups if ad.get("n_units", 0) > 0]
        if not valid:
            return {"shape_loss": 0.0, "n_groups": 0}
        SP = self.shape_params
        tot_units = sum(max(1, ad["n_units"]) for _, _, ad in valid)
        lr_shape = SHAPE_LR
        b1, b2 = 0.9, 0.999
        first_loss = 0.0
        last_loss = 0.0
        for step_idx in range(steps):
            grads = {k: np.zeros_like(p) for k, p in SP.items()}
            total_loss = 0.0
            for ps, rows, actual_dist in valid:
                wt = max(1, actual_dist["n_units"]) / tot_units
                hbar = self._pooled_hidden(ps, rows=rows)
                raw_m = hbar @ SP["Wm"] + SP["bm"]
                th_m = np.tanh(raw_m)
                mean_pred = np.clip(self.anchor_m + RES_MEAN * th_m, 1.0, 10.0)

                raw_sp = hbar @ SP["Wsp"] + SP["bsp"]
                th_sp = np.tanh(raw_sp)
                spread_pred = np.clip(self.anchor_s * np.exp(RES_SPREAD * th_sp), SPREAD_LO, SPREAD_HI)

                mean_targ = np.asarray(actual_dist["mean_vector"], dtype=float)
                spread_targ = np.clip(np.asarray(actual_dist["spread_vector"], dtype=float), 0.35, 4.0)

                diff_m = mean_pred - mean_targ
                diff_sp = spread_pred - spread_targ
                total_loss += wt * 0.5 * float(np.mean(diff_m ** 2 + diff_sp ** 2))

                d_raw_m = wt * diff_m * RES_MEAN * (1.0 - th_m * th_m) / N_AXES
                grads["bm"] += d_raw_m
                grads["Wm"] += np.outer(hbar, d_raw_m)

                d_raw_sp = wt * diff_sp * spread_pred * RES_SPREAD * (1.0 - th_sp * th_sp) / N_AXES
                grads["bsp"] += d_raw_sp
                grads["Wsp"] += np.outer(hbar, d_raw_sp)

            if step_idx == 0:
                first_loss = total_loss
            last_loss = total_loss
            self.shape_t += 1
            for k, p in SP.items():
                self.shape_m[k] = b1 * self.shape_m[k] + (1 - b1) * grads[k]
                self.shape_vv[k] = b2 * self.shape_vv[k] + (1 - b2) * (grads[k] ** 2)
                mh = self.shape_m[k] / (1 - b1 ** self.shape_t)
                vh = self.shape_vv[k] / (1 - b2 ** self.shape_t)
                p -= lr_shape * mh / (np.sqrt(vh) + 1e-8)

        st = {"shape_loss": round(last_loss, 4), "shape_loss_start": round(first_loss, 4), "n_groups": len(valid)}
        self.shape_history.append(st)
        return st

    def observe_round(self, actual_dist):
        """Advances the moving anchor with the round's actual 4-axis distribution.
        Call once per round, AFTER the round has been scored and the head trained,
        so the next round's prediction is anchored on recent reality."""
        if not actual_dist or actual_dist.get("n_units", 0) <= 0:
            return
        if "mean_vector" in actual_dist:
            m = np.asarray(actual_dist["mean_vector"], dtype=float)
            sp = np.asarray(actual_dist["spread_vector"], dtype=float)
        else:   # recorded form: {"mean": {axis: v}, "spread": {axis: v}}
            m = np.array([actual_dist["mean"][k] for k in RUBRIC_AXES], dtype=float)
            sp = np.array([actual_dist["spread"][k] for k in RUBRIC_AXES], dtype=float)
        sp = np.clip(sp, SPREAD_LO, SPREAD_HI)
        self.anchor_n += 1
        a = max(ANCHOR_ALPHA, 1.0 / self.anchor_n)
        if self.anchor_n == 1:
            a = 1.0
        self.anchor_m = (1.0 - a) * self.anchor_m + a * m
        self.anchor_s = (1.0 - a) * self.anchor_s + a * sp

    # ---- sampling
    def sample_batch(self, ps, k, nprng, seen, bank_ok=None):
        """k edits from pi_mix, de-duplicated against `seen` (4 tries each, like batch()).
        Returns [(edit, child, row, q_mix, q_net)]; `seen` is updated."""
        pm = self.pi_mix(ps)
        pn = ps.cache[3]
        out = []
        for _ in range(k):
            cand = None
            for _t in range(4):
                r = int(nprng.choice(len(pm), p=pm))
                child = apply_edit(ps.seq, ps.edits[r])
                cand = (ps.edits[r], child, r, float(pm[r]), float(pn[r]))
                if child not in seen:
                    break
            if cand[1] not in seen:
                seen.add(cand[1])
                out.append(cand)
        return out

    # ---- metrics
    def metrics(self, ps):
        pn = self.forward(ps)
        p0 = ps.p0
        kl = float(np.sum(pn * (np.log(pn + 1e-12) - np.log(p0))))
        ent = float(-np.sum(pn * np.log(pn + 1e-12)))
        ent0 = float(-np.sum(p0 * np.log(p0)))
        return {"kl_to_prior": kl, "entropy": ent, "entropy_prior": ent0,
                "tv_to_prior": float(0.5 * np.abs(pn - p0).sum()), "max_prob": float(pn.max())}

    def class_mass(self, ps):
        """probability mass by (op) and by new-token class: how the move distribution looks."""
        from net_tokens import token_class
        pn = self.forward(ps)
        byop, bycls = {}, {}
        for p, (op, i, j, t) in zip(pn, ps.edits):
            byop[op] = byop.get(op, 0.0) + float(p)
            if t is not None:
                c = token_class(t)
                bycls[c] = bycls.get(c, 0.0) + float(p)
        return byop, bycls

    # ---- gradient
    def loss_and_grads(self, groups):
        """groups: list of (ps, [(row, weight, advantage)]). Returns (loss, grads dict, n).
        loss = -sum w*A*log pi(a) + kl_coef * sum_states KL(pi||p0), normalised by #samples."""
        P = self.params
        grads = {k: np.zeros_like(p) for k, p in P.items()}
        n = sum(len(g[1]) for g in groups)
        if n == 0:
            return 0.0, grads, 0
        loss = 0.0
        for ps, samples in groups:
            pi = self.forward(ps)
            h, s, c, _ = ps.cache
            logpi = np.log(pi + 1e-300)
            dz = np.zeros_like(pi)
            for row, w, adv in samples:
                loss -= w * adv * logpi[row]
                dz += -w * adv * (-pi)
                dz[row] += -w * adv
            kl = float(np.sum(pi * (logpi - ps.logp0)))
            loss += self.kl_coef * kl * len(samples)
            dz += self.kl_coef * len(samples) * pi * (logpi - ps.logp0 - kl)
            ds = dz * (1.0 - (c / S_MAX) ** 2)
            grads["v"] += h.T @ ds
            dpre = (ds[:, None] * P["v"][None, :]) * (1.0 - h * h)
            grads["b"] += dpre.sum(0)
            grads["Wa"] += ps.A.T @ dpre
            grads["Ws"] += np.outer(ps.x, dpre.sum(0))
        for k in grads:
            grads[k] /= n
        return loss / n, grads, n

    def advantages(self, batch):
        """batch: list of dict(group_id, delta). Leave-one-out baseline inside a group,
        divided by a running std (EMA) of the raw deltas; clipped to +-3."""
        by = {}
        for b in batch:
            by.setdefault(b["gid"], []).append(b)
        advs = {}
        raw = []
        for gid, items in by.items():
            for it in items:
                if len(items) > 1:
                    base = (sum(o["delta"] for o in items) - it["delta"]) / (len(items) - 1)
                else:
                    base = 0.0
                a = it["delta"] - base
                advs[id(it)] = a
                raw.append(a)
        if raw:
            sd = float(np.std(raw))
            self.sigma = sd if self.sigma is None else 0.9 * self.sigma + 0.1 * sd
        scale = (self.sigma or 0.0) + 0.02
        return {k: max(-3.0, min(3.0, a / scale)) for k, a in advs.items()}

    def update(self, groups):
        """One Adam step. groups as in loss_and_grads. Returns stats dict."""
        loss, g, n = self.loss_and_grads(groups)
        if n == 0:
            return {"loss": 0.0, "n": 0, "grad_norm": 0.0}
        for k in ("Ws", "Wa", "v"):
            g[k] = g[k] + self.wd * self.params[k]
        gn = math.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if gn > self.clip:
            for k in g:
                g[k] *= self.clip / gn
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k, p in self.params.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g[k]
            self.vv[k] = b2 * self.vv[k] + (1 - b2) * g[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.vv[k] / (1 - b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        st = {"loss": float(loss), "n": n, "grad_norm": float(gn)}
        self.history.append(st)
        return st

    # ---- persistence
    def save(self, path):
        np.savez(
            path,
            **self.params,
            **{f"shape_{k}": v for k, v in self.shape_params.items()},
            sigma=np.array([self.sigma if self.sigma is not None else -1.0]),
        )

    def load(self, path):
        d = np.load(path)
        for k in self.params:
            self.params[k] = d[k].copy()
        for k in self.shape_params:
            sk = f"shape_{k}"
            if sk in d:
                self.shape_params[k] = d[sk].copy()
        s = float(d["sigma"][0])
        self.sigma = None if s < 0 else s
        self.m = {k: np.zeros_like(p) for k, p in self.params.items()}
        self.vv = {k: np.zeros_like(p) for k, p in self.params.items()}
        self.shape_m = {k: np.zeros_like(p) for k, p in self.shape_params.items()}
        self.shape_vv = {k: np.zeros_like(p) for k, p in self.shape_params.items()}
        self.t = 0
        self.shape_t = 0
