#!/usr/bin/env python3
"""Net-picks-the-move (Adrian's design, 2026-11-10).

The correction: the net has to PICK THE MOVE, not just predict which
random sequence is best. The old system had the net as a PREDICTOR
(random sampling spawned the sequences, the net graded them). Here
the net is an ACTOR: at each step it chooses one move from VOCAB,
and the candidate sequence is built entirely by the net's picks.

Architecture:
  - ACTION SPACE: the 50 VOCAB moves (39 singles + 11 macros) plus
    STOP (action 50). STOP ends the build early, so the net can build
    short sequences (needed for lean). STOP is masked at step 0 (a
    sequence needs at least one move). Documented choice: STOP is
    the 51st action, not a VOCAB move.
  - STATE: a fixed 57-dim feature vector, all pre-evaluation (the
    net never sees a candidate's measured score before picking):
      pos = t / max_len (where the build is)
      last move one-hot (50 dims; all zeros at t=0)
      distinct moves in the partial sequence / max_len
      expanded singles in the partial sequence / (max_len * 3)
      yardstick flag (0 = fat, 1 = lean)
      base length / 5, base bounty / 4.0, base size / 300
    The base stats are measured once per round (the base is the
    champion, already evaluated); the net conditions on them.
  - POLICY: a small numpy MLP (57 -> 32 tanh -> 51 logits), softmax
    over the 51 actions. Starts near-uniform (small random init), so
    exploration is high before training; training sharpens it.
  - SEQUENCE BUILDING: build_sequence starts from an empty partial
    sequence and appends the net's picks, one per step, up to
    max_len=5 (M0 is length 3; 3-5 matches the brief). The sequence
    is NOT a variant of the base — it is built from scratch, with
    the base as conditioning context in the state.
  - TOURNAMENT: the net builds 3 sequences (3 independent rollouts)
    per tournament. They compete on the SAME gate (forward+alive on
    all 8 probes) and the SAME yardsticks as the ABC system (micro:
    fat, biggest size wins; macro: lean, highest PROFIT wins via the
    live Marketplace). There is NO prediction step — the net already
    acted by picking the moves. The winner is the measured-best
    among gate-passers. If none pass, the tournament stalls and the
    base stays champion (recorded, not guarded — there is no random
    batch to guard).
  - LEARNING: REINFORCE. Per built sequence: reward +1 if it wins
    its tournament, 0 if it passes the gate but does not win, -1 if
    it fails the gate. Baseline = mean reward of the 3 sequences in
    that tournament (so a win is +2/3, a pass-not-win is -1/3, and
    an all-fail tournament gives zero advantage and no gradient —
    no contrast to learn from). Adam update on the MLP.
  - CYCLE: fat-then-lean, same as the ABC system. Micro (fatten,
    biggest) -> macro (lean, profit) -> micro -> macro. The lean
    champion becomes the next base. A shadow RANDOM policy (uniform
    over the 51 actions) builds 3 sequences from the same base in
    each tournament, so every round has a paired net-vs-random
    comparison on the same base (win = net champion beats random
    champion on the yardstick; 0.5 on a tie or when neither passes).

Constraints (from the brief):
  - Do NOT modify any existing file. Reuse evaluate_candidate, the
    gate, the Marketplace, and VOCAB via import.
  - ONE net that picks moves (not three). No minimalist/maximalist.
  - Deterministic runs use PYTHONHASHSEED=0.
"""
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import evaluate_candidate
from marketplace import Marketplace
from moves import VOCAB, expand_sequence
from mutation import SEED_M0, DONOR_D0

N_MOVES = len(VOCAB)            # 50
STOP_IDX = N_MOVES              # 50: the STOP action
N_ACTIONS = N_MOVES + 1         # 51
MAX_LEN = 5                     # build up to 5 moves (M0 is 3)
VOCAB_INDEX = {m: i for i, m in enumerate(VOCAB)}

# State layout: pos(1) + last-move one-hot(50) + distinct(1) +
# expanded(1) + yardstick(1) + base_len(1) + base_bounty(1) + base_size(1)
STATE_DIM = 1 + N_MOVES + 1 + 1 + 1 + 1 + 1 + 1   # 57


def _sample_categorical(rng, probs):
    """Sample an index from a categorical distribution using the
    stdlib rng (random.Random has no `p` argument)."""
    r = rng.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += float(p)
        if r < c:
            return i
    return len(probs) - 1


def state_features(partial, yardstick, base_stats, max_len=MAX_LEN):
    """Fixed 57-dim state for one build step. partial is the tuple of
    moves built so far; yardstick is 'fat' or 'lean'; base_stats is
    {'len': int, 'bounty': float, 'size': int} for the tournament
    base (measured once per round). All pre-evaluation."""
    partial = tuple(partial)
    pos = len(partial) / float(max_len)
    last = np.zeros(N_MOVES)
    if partial:
        last[VOCAB_INDEX[partial[-1]]] = 1.0
    distinct = len(set(partial)) / float(max_len)
    expanded = len(expand_sequence(list(partial))) / float(max_len * 3)
    yflag = 0.0 if yardstick == "fat" else 1.0
    base_len = base_stats.get("len", 3) / 5.0
    base_bounty = base_stats.get("bounty", 0.0) / 4.0
    base_size = base_stats.get("size", 0) / 300.0
    return np.concatenate([
        np.array([pos]),
        last,
        np.array([distinct, expanded, yflag, base_len, base_bounty, base_size]),
    ])


def base_stats_of(seq, probes):
    """Measured stats of a base sequence (evaluated once per round):
    length, bounty, size. The base is the champion, already measured
    in the previous round; this is the same evaluation, not a peek
    at a candidate."""
    ev = evaluate_candidate(seq, probes)
    return {"len": len(tuple(seq)), "bounty": float(ev["total_bounty_6"]),
            "size": int(ev["size"]), "gate_pass": bool(ev["gate_pass"])}


class MovePickerPolicy:
    """One net that picks moves: state -> distribution over the 51
    actions (50 VOCAB moves + STOP). Small numpy MLP, REINFORCE
    with Adam. Starts near-uniform."""

    def __init__(self, seed=0, hidden=32, lr=0.02, state_dim=STATE_DIM):
        self.hidden = hidden
        self.lr = lr
        self.state_dim = state_dim
        rs = np.random.RandomState(seed)
        self.params = {
            "W1": rs.randn(state_dim, hidden) / math.sqrt(state_dim),
            "b1": np.zeros(hidden),
            "W2": rs.randn(hidden, N_ACTIONS) / math.sqrt(hidden),
            "b2": np.zeros(N_ACTIONS),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def _forward(self, state):
        h = np.tanh(state @ self.params["W1"] + self.params["b1"])
        logits = h @ self.params["W2"] + self.params["b2"]
        return h, logits

    def probs(self, state):
        """Softmax distribution over the 51 actions."""
        _, logits = self._forward(np.asarray(state, dtype=float))
        z = logits - logits.max()
        e = np.exp(z)
        return e / e.sum()

    def pick(self, state, rng, greedy=False):
        """The net's move choice: argmax (greedy) or a sample from
        its distribution. Returns an action index 0..50."""
        p = self.probs(state)
        if greedy:
            return int(np.argmax(p))
        return int(_sample_categorical(rng, p))

    def reinforce(self, steps, lr=None):
        """REINFORCE on a list of (state, action_idx, advantage).
        Gradient of log pi(action|state) times advantage, averaged
        over steps, Adam update. Returns the mean advantage and the
        mean log-prob of the taken actions (before the update)."""
        if not steps:
            return {"mean_advantage": 0.0, "mean_logprob": 0.0, "n": 0}
        lr = self.lr if lr is None else lr
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        tot_adv = 0.0
        tot_lp = 0.0
        for state, action, adv in steps:
            state = np.asarray(state, dtype=float)
            h, logits = self._forward(state)
            z = logits - logits.max()
            e = np.exp(z)
            p = e / e.sum()
            tot_lp += float(np.log(max(p[action], 1e-12)))
            tot_adv += float(adv)
            dlogits = -p
            dlogits[action] += 1.0
            dlogits *= float(adv)
            grads["W2"] += np.outer(h, dlogits)
            grads["b2"] += dlogits
            dh = (dlogits @ self.params["W2"].T) * (1.0 - h ** 2)
            grads["W1"] += np.outer(state, dh)
            grads["b1"] += dh
        n = len(steps)
        for k in grads:
            grads[k] /= n
        # Adam ASCENT: grads are d(advantage * log pi) / dtheta, and
        # REINFORCE maximizes expected reward, so we ascend. (A plain
        # descent here would drive winning moves' probability DOWN —
        # the exact sign error t4 guards against.)
        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            g = grads[k]
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * (g * g)
            mh = self._m[k] / (1 - b1 ** self._t)
            vh = self._v[k] / (1 - b2 ** self._t)
            self.params[k] += lr * mh / (np.sqrt(vh) + eps)
        return {"mean_advantage": tot_adv / n, "mean_logprob": tot_lp / n, "n": n}


class UniformMovePolicy:
    """Shadow random baseline: uniform over the 51 actions. Does not
    learn. Used for the paired net-vs-random comparison."""

    def probs(self, state):
        return np.full(N_ACTIONS, 1.0 / N_ACTIONS)

    def pick(self, state, rng, greedy=False):
        return int(rng.randrange(N_ACTIONS))


class StubMovePolicy:
    """Deterministic policy for tests: always picks the same move
    (or cycles a fixed list). Proves the built sequence comes from
    the policy's picks, not from random draws."""

    def __init__(self, picks):
        if isinstance(picks, str):
            picks = [picks]
        self.picks = list(picks)
        self._i = 0

    def reset(self):
        self._i = 0

    def probs(self, state):
        p = np.zeros(N_ACTIONS)
        name = self.picks[self._i % len(self.picks)]
        p[VOCAB_INDEX[name] if name != "STOP" else STOP_IDX] = 1.0
        return p

    def pick(self, state, rng, greedy=False):
        name = self.picks[self._i % len(self.picks)]
        self._i += 1
        return STOP_IDX if name == "STOP" else VOCAB_INDEX[name]


def build_sequence(policy, base_stats, yardstick, max_len=MAX_LEN, rng=None,
                   greedy=False):
    """Build one candidate sequence step by step, entirely by the
    policy's move picks. Returns (sequence_tuple, steps) where steps
    is a list of (state, action_idx) for REINFORCE. STOP is masked
    at step 0 (a sequence needs at least one move); otherwise the
    policy's pick — argmax or sample — decides, including STOP."""
    if rng is None:
        rng = random.Random(0)
    reset = getattr(policy, "reset", None)
    if callable(reset):
        reset()
    partial = []
    steps = []
    for t in range(max_len):
        state = state_features(partial, yardstick, base_stats, max_len)
        # The move comes from the POLICY's pick (argmax or sample) —
        # never from a separate random draw. That is the whole design:
        # the net picks the move.
        action = int(policy.pick(state, rng, greedy=greedy))
        if t == 0 and action == STOP_IDX:
            # Mask STOP at step 0: a sequence needs >= 1 move. Take
            # the policy's best non-STOP action instead.
            probs = np.asarray(policy.probs(state), dtype=float).copy()
            probs[STOP_IDX] = 0.0
            action = int(np.argmax(probs))
        if action == STOP_IDX:
            break
        steps.append((state, action))
        partial.append(VOCAB[action])
    return tuple(partial), steps


def _rewards(evals, winner_idx):
    """Per-sequence REINFORCE reward: +1 win, 0 pass-not-win,
    -1 gate-fail."""
    out = []
    for i, e in enumerate(evals):
        if not e["gate_pass"]:
            out.append(-1.0)
        elif i == winner_idx:
            out.append(1.0)
        else:
            out.append(0.0)
    return out


class NetMoveTournament:
    """A tournament over 3 NET-BUILT sequences. No prediction step —
    the net already acted by picking the moves. The winner is the
    measured-best among gate-passers (fat: biggest size; lean:
    highest PROFIT via the live Marketplace, ties leaner then fewer
    moves — the same measured-best rule as ABCTournament). If none
    pass, the tournament stalls (winner None) and the base stays
    champion."""

    def __init__(self, probes, market=None):
        self.probes = probes
        self.market = market

    def run(self, base_seq, sequences, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(sequences) == 3, "a tournament has exactly 3 sequences"
        base_seq = tuple(base_seq)
        seqs = [tuple(s) for s in sequences]
        evals = [evaluate_candidate(s, self.probes, label=f"{label}-{i}")
                 for i, s in enumerate(seqs)]
        if yardstick == "lean":
            market = self.market if self.market is not None else Marketplace()
            if self.market is None:
                self.market = market
            for i, s in enumerate(seqs):
                market.record(s)
                evals[i]["avg_cost"] = market.avg_cost(s)
                evals[i]["profit"] = market.profit(evals[i]["total_bounty_6"], s)
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        winner_idx = None
        if eligible:
            if yardstick == "fat":
                winner_idx = max(eligible, key=lambda i: (evals[i]["size"], -i))
            else:
                winner_idx = max(
                    eligible,
                    key=lambda i: (evals[i]["profit"], -evals[i]["size"],
                                   -len(evals[i]["seq"]), -i))
        rewards = _rewards(evals, winner_idx)
        return {
            "label": label,
            "yardstick": yardstick,
            "base_seq": base_seq,
            "sequences": seqs,
            "evals": evals,
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_seq": seqs[winner_idx] if winner_idx is not None else None,
            "rewards": rewards,
            "gate_pass_count": len(eligible),
            "stall": winner_idx is None,
        }


def _random_sequences(policy, base_stats, yardstick, max_len, rng, k=3):
    """k sequences built by the shadow random policy (uniform)."""
    out = []
    for _ in range(k):
        s, _ = build_sequence(policy, base_stats, yardstick, max_len=max_len,
                              rng=rng)
        out.append(s)
    return out


def _beats(net_eval, rand_eval, yardstick):
    """Paired win: 1.0 if the net champion beats the random champion
    on the yardstick, 0.5 on a tie (or when neither passes), 0.0 if
    worse. A pass beats a fail regardless of the yardstick value."""
    if net_eval is None and rand_eval is None:
        return 0.5
    if net_eval is None:
        return 0.0
    if rand_eval is None:
        return 1.0
    if yardstick == "fat":
        nv, rv = net_eval["size"], rand_eval["size"]
    else:
        nv, rv = net_eval["profit"], rand_eval["profit"]
    if nv > rv:
        return 1.0
    if nv < rv:
        return 0.0
    return 0.5


def _train_on_tournament(policy, built, tourney):
    """REINFORCE the policy on one tournament's step records.
    built: list of (sequence, steps). Baseline = mean reward of the
    3 sequences, so a win is +2/3 and a pass-not-win is -1/3; an
    all-fail tournament gives zero advantage and no gradient."""
    rewards = tourney["rewards"]
    baseline = float(sum(rewards)) / len(rewards) if rewards else 0.0
    steps = []
    for (_, st), r in zip(built, rewards):
        adv = r - baseline
        for state, action in st:
            steps.append((state, action, adv))
    if not steps:
        return {"mean_advantage": 0.0, "mean_logprob": 0.0, "n": 0}
    return policy.reinforce(steps)


def run_net_move_cycle(base_seq, policy, probes, rng, rounds=20, label="cycle",
                       max_len=MAX_LEN):
    """Fat-then-lean cycle where the NET picks the moves. Each round:
    micro (net builds 3, fat yardstick) -> macro (net builds 3, lean
    yardstick, profit via the live Marketplace). The lean champion
    becomes the next base. A shadow uniform-random policy builds 3
    from the same base in each tournament for the paired comparison.
    Returns a list of per-round records."""
    base = tuple(base_seq)
    market = Marketplace()
    tourney = NetMoveTournament(probes, market=market)
    rand_policy = UniformMovePolicy()
    records = []
    for rno in range(1, rounds + 1):
        bstats = base_stats_of(base, probes)
        # MICRO: the net builds 3 sequences (fat yardstick).
        micro_built = [build_sequence(policy, bstats, "fat", max_len=max_len, rng=rng)
                       for _ in range(3)]
        micro = tourney.run(base, [s for s, _ in micro_built], "fat",
                            label=f"{label}-r{rno}-micro")
        _train_on_tournament(policy, micro_built, micro)
        fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
        fat_eval = (micro["evals"][micro["winner_idx"]]
                    if micro["winner_idx"] is not None else
                    evaluate_candidate(base, probes))
        # Shadow random micro, same base.
        rand_micro_seqs = _random_sequences(rand_policy, bstats, "fat", max_len, rng)
        rand_micro = tourney.run(base, rand_micro_seqs, "fat",
                                 label=f"{label}-r{rno}-rand-micro")
        rand_fat_eval = (rand_micro["evals"][rand_micro["winner_idx"]]
                         if rand_micro["winner_idx"] is not None else None)
        micro_win = _beats(
            micro["evals"][micro["winner_idx"]] if micro["winner_idx"] is not None else None,
            rand_fat_eval, "fat")
        # MACRO: the net builds 3 sequences (lean yardstick, profit).
        fstats = {"len": len(fat_champ),
                  "bounty": float(fat_eval["total_bounty_6"]),
                  "size": int(fat_eval["size"])}
        macro_built = [build_sequence(policy, fstats, "lean", max_len=max_len, rng=rng)
                       for _ in range(3)]
        macro = tourney.run(fat_champ, [s for s, _ in macro_built], "lean",
                            label=f"{label}-r{rno}-macro")
        _train_on_tournament(policy, macro_built, macro)
        lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
        lean_eval = (macro["evals"][macro["winner_idx"]]
                     if macro["winner_idx"] is not None else fat_eval)
        # Shadow random macro, same fat champion.
        rand_macro_seqs = _random_sequences(rand_policy, fstats, "lean", max_len, rng)
        rand_macro = tourney.run(fat_champ, rand_macro_seqs, "lean",
                                 label=f"{label}-r{rno}-rand-macro")
        rand_lean_eval = (rand_macro["evals"][rand_macro["winner_idx"]]
                          if rand_macro["winner_idx"] is not None else None)
        macro_win = _beats(
            macro["evals"][macro["winner_idx"]] if macro["winner_idx"] is not None else None,
            rand_lean_eval, "lean")
        records.append({
            "round": rno,
            "base_in": base,
            "fat_champ": fat_champ,
            "fat_size": int(fat_eval["size"]),
            "fat_bounty": float(fat_eval["total_bounty_6"]),
            "fat_gate": bool(fat_eval["gate_pass"]),
            "micro_gate_pass": int(micro["gate_pass_count"]),
            "micro_stall": bool(micro["stall"]),
            "micro_win": float(micro_win),
            "rand_micro_gate_pass": int(rand_micro["gate_pass_count"]),
            "rand_fat_size": (int(rand_fat_eval["size"])
                              if rand_fat_eval is not None else None),
            "lean_champ": lean_champ,
            "lean_size": int(lean_eval["size"]),
            "lean_bounty": float(lean_eval["total_bounty_6"]),
            "lean_profit": (float(lean_eval["profit"])
                            if "profit" in lean_eval else None),
            "lean_gate": bool(lean_eval["gate_pass"]),
            "macro_gate_pass": int(macro["gate_pass_count"]),
            "macro_stall": bool(macro["stall"]),
            "macro_win": float(macro_win),
            "rand_macro_gate_pass": int(rand_macro["gate_pass_count"]),
            "rand_lean_profit": (float(rand_lean_eval["profit"])
                                 if rand_lean_eval is not None and "profit" in rand_lean_eval
                                 else None),
            "rand_lean_size": (int(rand_lean_eval["size"])
                               if rand_lean_eval is not None else None),
            "market_snapshot": market.snapshot(),
        })
        base = lean_champ
    return records
