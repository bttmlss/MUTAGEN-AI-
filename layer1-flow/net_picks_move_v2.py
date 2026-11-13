#!/usr/bin/env python3
"""net_picks_move_v2 -- Issue 4: get the net-picks-the-move system out of the
stall regime. NEW FILE; net_picks_move.py is untouched and imported.

Diagnosis (measured): from-scratch sequences pass the 8-probe gate ~7-10% of
the time, so with 3 sequences per tournament ~70-75% of early tournaments are
ALL-FAIL. All-fail gives every sequence reward -1; the baseline is the mean
reward, so every advantage is exactly 0 and the policy gets NO gradient. The
net can only start learning when a tournament happens to contain a pass.

Three candidate fixes, each switchable, all built on the shipped cycle:
  shaped      failed sequences get partial credit for the number of gate
              probes they pass: reward = -1 + shape_w * k/8 (k = probes passed
              of the 8 gate probes). A pass is unchanged (0 / +1). All-fail
              tournaments with different k now have contrast -> gradient.
  curriculum  the first j moves are teacher-forced from the base (M0-derived)
              sequence and the net branches out after them; j anneals to 0 over
              `curr_rounds`. Only the net's own picks receive gradient. After
              the schedule ends the net builds from scratch, as shipped.
  rounds      just train longer (more rounds), no other change.
The shadow random policy, tournaments, yardsticks and gate are the shipped ones.
"""
import math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np

import abc_tournament as _at
from abc_tournament import evaluate_candidate
from marketplace import Marketplace
from moves import VOCAB
from net_picks_move import (MAX_LEN, N_ACTIONS, STOP_IDX, UniformMovePolicy, MovePickerPolicy,
                            NetMoveTournament, _beats, _random_sequences, base_stats_of,
                            state_features, build_sequence)

GATE_PROBES = list(_at.GATE_PROBES)


def probes_passed(ev):
    """k = number of the 8 gate probes the candidate passes (forward+alive)."""
    return sum(1 for p in GATE_PROBES if ev["per_probe"][p]["pass"])


def build_sequence_forced(policy, base_stats, yardstick, forced_prefix, max_len=MAX_LEN, rng=None):
    """Like net_picks_move.build_sequence but the first len(forced_prefix) moves
    are given (teacher-forced). Returns (sequence, steps); steps hold ONLY the
    net's own picks (no gradient flows to forced moves)."""
    rng = rng or random.Random(0)
    partial = list(forced_prefix)[:max_len - 1]
    steps = []
    for t in range(len(partial), max_len):
        state = state_features(partial, yardstick, base_stats, max_len)
        action = int(policy.pick(state, rng))
        if not partial and action == STOP_IDX:
            probs = np.asarray(policy.probs(state), float).copy(); probs[STOP_IDX] = 0.0
            action = int(np.argmax(probs))
        if action == STOP_IDX:
            break
        steps.append((state, action))
        partial.append(VOCAB[action])
    return tuple(partial), steps


def shaped_rewards(evals, winner_idx, shape_w):
    """+1 win, 0 pass-not-win; failures get -1 + shape_w * k/8."""
    out = []
    for i, e in enumerate(evals):
        if e["gate_pass"]:
            out.append(1.0 if i == winner_idx else 0.0)
        else:
            out.append(-1.0 + shape_w * probes_passed(e) / float(len(GATE_PROBES)))
    return out


def train_on(policy, built, rewards):
    base = float(sum(rewards)) / len(rewards)
    steps = []
    for (_, st), r in zip(built, rewards):
        for state, action in st:
            steps.append((state, action, r - base))
    if not steps:
        return {"mean_advantage": 0.0, "n": 0}
    # NOTE: no skip on all-zero advantages. The shipped cycle still calls
    # reinforce() then (Adam momentum keeps moving the weights), and the
    # all-switches-off path must be record-identical to the shipped cycle.
    return policy.reinforce(steps)


def _forced_len(base, rno, curr_rounds, rng):
    if curr_rounds <= 0:
        return 0
    frac = max(0.0, 1.0 - (rno - 1) / float(curr_rounds))
    hi = int(math.ceil(len(base) * frac))
    return rng.randint(0, hi) if hi > 0 else 0


def run_net_move_cycle_v2(base_seq, policy, probes, rng, rounds=20, label="cycle",
                          max_len=MAX_LEN, shaped=False, shape_w=1.0, curr_rounds=0,
                          learn=True, shadow=True):
    """Copy of net_picks_move.run_net_move_cycle with the three switches.
    shaped=False, curr_rounds=0 reproduces the shipped cycle (verified in the
    tests: same records). learn=False freezes the policy (evaluation phase)."""
    base = tuple(base_seq)
    market = Marketplace()
    tourney = NetMoveTournament(probes, market=market)
    rand_policy = UniformMovePolicy()
    records = []
    for rno in range(1, rounds + 1):
        bstats = base_stats_of(base, probes)
        # ---- MICRO
        micro_built = []
        for _ in range(3):
            j = _forced_len(base, rno, curr_rounds, rng)
            micro_built.append(build_sequence_forced(policy, bstats, "fat", base[:j], max_len, rng)
                               if j > 0 else build_sequence(policy, bstats, "fat", max_len=max_len, rng=rng))
        micro = tourney.run(base, [s for s, _ in micro_built], "fat", label=f"{label}-r{rno}-micro")
        if learn:
            rw = shaped_rewards(micro["evals"], micro["winner_idx"], shape_w) if shaped else micro["rewards"]
            train_on(policy, micro_built, rw)
        fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
        fat_eval = (micro["evals"][micro["winner_idx"]] if micro["winner_idx"] is not None
                    else evaluate_candidate(base, probes))
        rand_fat_eval = None; micro_win = 0.5
        if shadow:
            rm = tourney.run(base, _random_sequences(rand_policy, bstats, "fat", max_len, rng), "fat",
                             label=f"{label}-r{rno}-rand-micro")
            rand_fat_eval = rm["evals"][rm["winner_idx"]] if rm["winner_idx"] is not None else None
            micro_win = _beats(micro["evals"][micro["winner_idx"]] if micro["winner_idx"] is not None else None,
                               rand_fat_eval, "fat")
        # ---- MACRO
        fstats = {"len": len(fat_champ), "bounty": float(fat_eval["total_bounty_6"]), "size": int(fat_eval["size"])}
        macro_built = []
        for _ in range(3):
            j = _forced_len(fat_champ, rno, curr_rounds, rng)
            macro_built.append(build_sequence_forced(policy, fstats, "lean", fat_champ[:j], max_len, rng)
                               if j > 0 else build_sequence(policy, fstats, "lean", max_len=max_len, rng=rng))
        macro = tourney.run(fat_champ, [s for s, _ in macro_built], "lean", label=f"{label}-r{rno}-macro")
        if learn:
            rw = shaped_rewards(macro["evals"], macro["winner_idx"], shape_w) if shaped else macro["rewards"]
            train_on(policy, macro_built, rw)
        lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
        lean_eval = (macro["evals"][macro["winner_idx"]] if macro["winner_idx"] is not None else fat_eval)
        rand_lean_eval = None; macro_win = 0.5
        if shadow:
            rM = tourney.run(fat_champ, _random_sequences(rand_policy, fstats, "lean", max_len, rng), "lean",
                             label=f"{label}-r{rno}-rand-macro")
            rand_lean_eval = rM["evals"][rM["winner_idx"]] if rM["winner_idx"] is not None else None
            macro_win = _beats(macro["evals"][macro["winner_idx"]] if macro["winner_idx"] is not None else None,
                               rand_lean_eval, "lean")
        records.append({
            "round": rno, "base_in": base, "fat_champ": fat_champ, "fat_size": int(fat_eval["size"]),
            "micro_gate_pass": int(micro["gate_pass_count"]), "micro_stall": bool(micro["stall"]),
            "micro_win": float(micro_win),
            "lean_champ": lean_champ, "lean_size": int(lean_eval["size"]),
            "macro_gate_pass": int(macro["gate_pass_count"]), "macro_stall": bool(macro["stall"]),
            "macro_win": float(macro_win),
            "rand_micro_gate_pass": 0 if not shadow else int(rm["gate_pass_count"]),
            "rand_macro_gate_pass": 0 if not shadow else int(rM["gate_pass_count"]),
            "micro_probe_k": [probes_passed(e) for e in micro["evals"]],
            "macro_probe_k": [probes_passed(e) for e in macro["evals"]],
        })
        base = lean_champ
    return records


def summarize(records):
    n = len(records)
    if not n:
        return {}
    return {
        "n_rounds": n,
        "stalls": sum(r["micro_stall"] for r in records) + sum(r["macro_stall"] for r in records),
        "n_tournaments": 2 * n,
        "micro_gate_pass": sum(r["micro_gate_pass"] for r in records) / (3.0 * n),
        "macro_gate_pass": sum(r["macro_gate_pass"] for r in records) / (3.0 * n),
        "rand_micro_gate_pass": sum(r["rand_micro_gate_pass"] for r in records) / (3.0 * n),
        "rand_macro_gate_pass": sum(r["rand_macro_gate_pass"] for r in records) / (3.0 * n),
        "win": sum(r["micro_win"] + r["macro_win"] for r in records) / (2.0 * n),
    }
