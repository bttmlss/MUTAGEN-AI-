#!/usr/bin/env python3
"""Engine G with Coding D's reduction path.

New file. Does not modify run_engine_g.py or the Coding D loop.

G's yardstick stays: a result is eligible only when it agrees with
the starting program on behavior and its scope is still correct.

What this adds, and only this:

- The programs are bloated, so the five D moves have sites. G's own
  CODE probes do not, and this file does not pretend they do.
- Each round tries every single move that has a site. There is no
  bridge archive. An expansion is not installed.
- When two results both pass the yardstick, the one that
  Pareto-dominates on (N, L, B, D) is the one that advances. A
  result that does not dominate the current program is refused.
- A move is banked only when that one move fired, behavior and
  scope still hold, and the result dominates the program it was
  applied to.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_eval import behavior_ok, scope_ok
from code_simplify_moves import ALL_MOVE_NAMES, move_results, count_sites
from expr import render

D_MOVES = ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
           "IDENTITY_REDUCE", "BRANCH_FOLD")


def passes_yardstick(start, final):
    """G's check: same behavior as the program we started from,
    and the result is still in scope."""
    ok, _ = behavior_ok(start, final)
    if not ok:
        return False
    sok, _ = scope_ok(final)
    return sok


def candidates(tree):
    """Every one-move result that actually changes `tree`.

    Returns a list of (move_name, result_tree). Order follows
    ALL_MOVE_NAMES, then the order move_results returns sites.
    """
    out = []
    for name in ALL_MOVE_NAMES:
        for result in move_results(tree, name):
            if result != tree:
                out.append((name, result))
    return out


def choose(start, current, options):
    """Pick the next program, or None to keep `current`.

    `options` is a list of (move, tree). A result is eligible when
    it passes the yardstick against `start` and its complexity
    vector Pareto-dominates `current`. Among those, the winner is
    the one not dominated by another eligible result. Ties break
    toward fewer nodes, then the earlier option.
    """
    cur_vec = complexity_vector(current)
    eligible = []
    for move, tree in options:
        if not passes_yardstick(start, tree):
            continue
        vec = complexity_vector(tree)
        if not dominates(vec, cur_vec):
            continue
        eligible.append((move, tree, vec))
    if not eligible:
        return None
    winners = []
    for item in eligible:
        if any(dominates(other[2], item[2]) for other in eligible):
            continue
        winners.append(item)
    winners.sort(key=lambda item: (item[2][0], item[2][1], item[2][2], item[2][3]))
    return winners[0]


class ReductionBank:
    """Moves that fired, kept behavior and scope, and dominated."""

    def __init__(self):
        self.entries = {}

    def consider(self, move, before, after):
        if after == before:
            return False
        if not passes_yardstick(before, after):
            return False
        if not dominates(complexity_vector(after), complexity_vector(before)):
            return False
        rec = self.entries.setdefault(move, {"fires": 0})
        rec["fires"] += 1
        return True

    def snapshot(self):
        return {name: dict(rec) for name, rec in self.entries.items()}


def reduce_program(bloated, rounds=4):
    """Reduce one bloated program. The starting program is the
    champion until a strictly dominating result passes the yardstick.
    """
    start = bloated
    current = bloated
    bank = ReductionBank()
    history = []
    for rno in range(1, rounds + 1):
        options = candidates(current)
        for move, tree in options:
            bank.consider(move, current, tree)
        picked = choose(start, current, options)
        if picked is None:
            history.append({"round": rno, "advanced": False,
                            "sites": len(options)})
            break
        move, tree, vec = picked
        current = tree
        history.append({"round": rno, "advanced": True, "move": move,
                        "vector": list(vec), "sites": len(options)})
    return {"start_vector": list(complexity_vector(start)),
            "final_vector": list(complexity_vector(current)),
            "final": render(current),
            "dominated": dominates(complexity_vector(current),
                                   complexity_vector(start))
            or complexity_vector(current) == complexity_vector(start),
            "improved": dominates(complexity_vector(current),
                                  complexity_vector(start)),
            "behavior_ok": passes_yardstick(start, current),
            "bank": bank.snapshot(),
            "rounds": history}


def site_report(tree):
    return {name: count_sites(tree, name) for name in D_MOVES}


def run(seed=11, rounds=4):
    """One challenge per training family, on a clean program that
    can host that family's bloat."""
    jobs = (("C1", "identity"), ("C4", "branch"),
            ("C3", "binding"), ("C1", "mixed"))
    out = []
    for clean, family in jobs:
        bloated, _clean = generate_challenge(clean, family, seed)
        rec = reduce_program(bloated, rounds=rounds)
        rec["clean"] = clean
        rec["family"] = family
        rec["seed"] = seed
        rec["d_sites"] = site_report(bloated)
        out.append(rec)
    return out
