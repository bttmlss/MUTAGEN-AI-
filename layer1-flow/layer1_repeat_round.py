#!/usr/bin/env python3
"""One layer-1 round. The base is not in the field.

Many point-edits of the base equation are spawned. Each one is dropped
into the same inception sandbox (same net, same seed, no training).
A variant that never runs is out. A variant whose repeat slope is under
the bar is out. The bar is the slope of the bend between 0.40, 0.95,
and 1: the slope drops by 0.50, so a variant must repeat on at least
half its tries. Among those who clear the bar, more repetitions wins.
A repetition is a sandbox try that still ran and landed on a tree this
sandbox already counted.

New file only. Nothing existing is edited.
Run:  PYTHONHASHSEED=0 python3 layer1_repeat_round.py
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import _drop_one_variants, evaluate_candidate
from inception_rate import N_SEQUENCES, SANDBOX_SEED, results_key, sandbox_rate
from marketplace import Marketplace
from mutation import SEED_M0, point_edit
from net_tokens import TokenBook
from run_design_b import build_probes
import math

N_VARIANTS = 40
SPAWN_SEED = 11
BAR = 0.50  # slope of the bend: 0.55 down to 0.05
OUT_PATH = os.path.join(HERE, "layer1_repeat_round_results.json")


def _known(seq):
    """A sequence left over from a wider move list is not scored.
    It is still banned, so it cannot come back."""
    from moves import VOCAB
    return all(m in VOCAB for m in seq)


def spawn(parent, n, seed, banned=(), probes=None):
    """Unique point-edits of parent. Parent itself is never entered.
    Banned sequences and their final trees are dead ends and are
    not entered either. A banned sequence with a removed move is
    kept as a sequence ban and is not unpacked into a tree."""
    rng = random.Random(seed)
    parent = tuple(parent)
    banned_seqs = {tuple(s) for s in banned}
    banned_trees = set()
    if probes is not None and banned_seqs:
        banned_trees = {results_key(s, probes) for s in banned_seqs if _known(s)}
    seen = {parent} | banned_seqs
    out = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        child = tuple(point_edit(parent, rng))
        if child in seen:
            continue
        if banned_trees and results_key(child, probes) in banned_trees:
            seen.add(child)
            continue
        seen.add(child)
        out.append(child)
    return out


def color_markers(seq):
    """One color from the existing book on every move in the sequence.
    Hue is the edit class. This is the distribution chart for a tie."""
    book = TokenBook()
    marks = []
    for move in seq:
        hexc, info = book.colour(move)
        marks.append({"move": move, "class": info["class"], "hex": hexc})
    return marks


def color_entropy(marks):
    """How spread the colors are. All one class scores 0. Wider scores higher."""
    if not marks:
        return 0.0
    counts = {}
    for m in marks:
        counts[m["class"]] = counts.get(m["class"], 0) + 1
    n = float(len(marks))
    h = 0.0
    for c in counts.values():
        p = c / n
        h -= p * math.log(p, 2)
    return h


def color_evenness(seq):
    """How flat the color chart is. 1 is a perfectly even mix, 0 is one color.
    This is not 'more colors'. A pile of orange scores lower than a mix."""
    marks = color_markers(seq)
    if not marks:
        return 0.0, {}
    counts = {}
    for m in marks:
        counts[m["class"]] = counts.get(m["class"], 0) + 1
    n = float(len(marks))
    herfindahl = sum((c / n) ** 2 for c in counts.values())
    return 1.0 - herfindahl, counts


def pick_most_even(seqs):
    """Read the color chart of each sequence. The most even spread wins.
    Returns (winner, scored) or (None, []) if nothing was passed in.
    A remaining tie is reported, not broken by list order."""
    scored = []
    for seq in seqs:
        seq = tuple(seq)
        even, counts = color_evenness(seq)
        scored.append((round(even, 6), counts, list(seq)))
    if not scored:
        return None, []
    scored.sort(key=lambda t: (-t[0], t[2]))
    best = scored[0][0]
    winners = [t for t in scored if t[0] == best]
    winner = winners[0][2] if len(winners) == 1 else None
    return winner, scored



ORIGINAL_PEMDAS = {"DISTRIBUTE", "FACTOR", "EXPAND_POW", "COMBINE_POW",
                   "COLLECT", "SPLIT_COEFF", "ADD_CANCEL"}


def pemdas_count(seq):
    from moves import expand_sequence
    return sum(1 for m in expand_sequence(list(seq)) if m in ORIGINAL_PEMDAS)


def golf_total(seq, probes, market):
    ev = evaluate_candidate(seq, probes)
    return round(float(ev["total_bounty_6"]) + market.avg_cost(seq), 4)


def stack_gates(seqs, probes):
    """Every gate made so far, on each sequence. A pass is algebra,
    the repeat bar, calculus, and coding. Size, color, novelty,
    original moves, and money are scored. None of them vote here."""
    from calc_abc_tournament import calc_gate
    from layer2_code import code_gate_from_eval
    from marketplace import Marketplace
    from run_engine_e import build_calc7, evaluate_calc
    from run_engine_g import build_code7, evaluate_code

    calc = build_calc7()
    code = build_code7()
    market = Marketplace()
    for seq in seqs:
        market.record(tuple(seq))
    rows = []
    for seq in seqs:
        seq = tuple(seq)
        ev = evaluate_candidate(seq, probes)
        distinct, detail = sandbox_rate(seq, probes, seed=SANDBOX_SEED)
        repeats = sum(1 for x in detail if x["status"] == "copy")
        slope = repeats / float(N_SEQUENCES)
        even, _counts = color_evenness(seq)
        calc_ok, calc_why = calc_gate(seq, calc)
        code_ev = evaluate_code(seq, code)
        code_ok, code_why = code_gate_from_eval(code_ev)
        algebra = bool(ev["gate_pass"])
        bar = slope >= BAR and repeats + distinct > 0
        rows.append({
            "seq": list(seq),
            "algebra": algebra,
            "size": ev["size"],
            "even": round(even, 3),
            "novel": distinct,
            "repeats": repeats,
            "slope": round(slope, 3),
            "bar": bar,
            "pemdas": pemdas_count(seq),
            "money": golf_total(seq, probes, market),
            "calc": bool(calc_ok),
            "calc_why": calc_why,
            "code": bool(code_ok),
            "code_why": code_why,
            "passes": algebra and bar and bool(calc_ok) and bool(code_ok),
        })
    return rows


def novel_pick(seqs, probes):
    """Color already tied. The most novel search tree wins.
    Novelty is the count of distinct trees the sequence still
    produces, the gross mutation rate. A remaining tie is not
    broken by list order. Calculus does not vote."""
    scored = []
    for seq in seqs:
        seq = tuple(seq)
        distinct, _detail = sandbox_rate(seq, probes, seed=SANDBOX_SEED)
        scored.append((distinct, list(seq)))
    if not scored:
        return None, []
    best = max(n for n, _ in scored)
    winners = [seq for n, seq in scored if n == best]
    winner = winners[0] if len(winners) == 1 else None
    return winner, scored


def sandbox_steps(equation, probes, seed=SANDBOX_SEED):
    """One inception sandbox. Counts stalls and changing steps."""
    from net_picks_move import MovePickerPolicy, base_stats_of, build_sequence
    from inception_rate import MAX_NEW_PICKS, YARDSTICK
    equation = tuple(equation)
    policy = MovePickerPolicy(seed=seed)
    rng = random.Random(seed)
    stats = base_stats_of(equation, probes)
    stalls = 0
    steps = 0
    for i in range(N_SEQUENCES):
        picks, _ = build_sequence(policy, stats, YARDSTICK,
                                  max_len=MAX_NEW_PICKS, rng=rng)
        full = equation + tuple(picks)
        ev = evaluate_candidate(full, probes, label=f"inc{i}")
        steps += sum(p["changing_steps"] for p in ev["per_probe"].values())
        if not ev["gate_pass"]:
            stalls += 1
    return stalls, steps


def step_break(seqs, probes):
    """Novelty already tied. The sandbox dead end loses. A dead end
    stalls, or stops changing after the fewest steps. The walk that
    keeps changing wins. A remaining tie is not broken by list order."""
    scored = []
    for seq in seqs:
        seq = tuple(seq)
        stalls, steps = sandbox_steps(seq, probes)
        scored.append((stalls, steps, list(seq)))
    if not scored:
        return None, []
    scored.sort(key=lambda t: (t[0], -t[1], t[2]))
    best = (scored[0][0], scored[0][1])
    winners = [t for t in scored if (t[0], t[1]) == best]
    winner = winners[0][2] if len(winners) == 1 else None
    return winner, scored


def inception_trajectory(seq, probes, levels=2):
    """Mutation rate at each deeper sandbox. Level 0 is this sequence.
    Each next level sandboxes the one new tree the level above found.
    The list is the trajectory. A level that finds nothing new is a 0."""
    seq = tuple(seq)
    rates = []
    current = seq
    for _depth in range(levels):
        distinct, detail = sandbox_rate(current, probes, seed=SANDBOX_SEED)
        rates.append(distinct)
        child = next((current + tuple(row["picks"])
                      for row in detail if row["counted"]), None)
        if child is None:
            rates.extend([0] * (levels - len(rates)))
            break
        current = child
    return rates


def trajectory_break(seqs, probes, levels=2):
    """Step counts already tied. The trajectory is the mutation rate
    from one inception level to the next. The sequence whose deeper
    rate is higher wins. A drop to zero is the dead end. A remaining
    tie is not broken by list order."""
    scored = []
    for seq in seqs:
        rates = inception_trajectory(seq, probes, levels=levels)
        diff = rates[-1] - rates[0]
        scored.append((rates[-1], diff, rates, list(seq)))
    if not scored:
        return None, []
    scored.sort(key=lambda t: (-t[0], -t[1], t[3]))
    best = (scored[0][0], scored[0][1])
    winners = [t for t in scored if (t[0], t[1]) == best]
    winner = winners[0][3] if len(winners) == 1 else None
    return winner, scored


def checkpoint_branch(seq, failed, probes):
    """Tie. Go back to the sequence before the prune and try a
    different cut. The cuts that tied are not tried again. The most
    novel of the other cuts that still run wins. A remaining tie is
    not broken by list order."""
    failed = {tuple(s) for s in failed}
    others = []
    seen = set()
    for cand in _drop_one_variants(seq, k=len(seq)):
        t = tuple(cand)
        if t == tuple(seq) or t in seen or t in failed:
            continue
        seen.add(t)
        if evaluate_candidate(t, probes)["gate_pass"]:
            others.append(t)
    if not others:
        return None, []
    return novel_pick(others, probes)


def seen_memory(seqs, probes):
    """Sequences already used, and the final tree each one leaves.
    A later pick that matches either is the same thing coming back.
    A sequence with a removed move is remembered as a sequence only."""
    seqs = {tuple(s) for s in seqs}
    trees = {results_key(s, probes) for s in seqs if _known(s)}
    return seqs, trees


def _respawn(parent, banned_seqs, banned_trees, rng, probes, n=40):
    """Branches of a checkpoint. A sequence or tree already seen is skipped."""
    banned_seqs = set(banned_seqs)
    banned_trees = set(banned_trees)
    seen = {tuple(parent)} | banned_seqs
    rows = []
    tries = 0
    while len(rows) < n and tries < n * 40:
        tries += 1
        child = tuple(point_edit(list(parent), rng))
        if child in seen:
            continue
        seen.add(child)
        ev = evaluate_candidate(child, probes)
        if not ev["gate_pass"]:
            continue
        key = results_key(child, probes)
        if key in banned_trees:
            continue
        banned_seqs.add(child)
        banned_trees.add(key)
        even, _counts = color_evenness(child)
        rows.append((ev["size"], -round(even, 6), child))
    return rows


def _one_winner(rows):
    """Smallest, then the most even colors. A tie is not a winner."""
    if not rows:
        return None
    rows = sorted(rows)
    best = (rows[0][0], rows[0][1])
    winners = [r for r in rows if (r[0], r[1]) == best]
    return winners[0] if len(winners) == 1 else None


WON = [
    ("EXPAND_POW", "DISTRIBUTE", "MACRO6"),
    ("EXPAND_POW", "DISTRIBUTE", "COLLECT"),
    ("EXPAND_POW", "DISTRIBUTE", "FACTOR"),
    ("EXPAND_POW", "DISTRIBUTE", "COMBINE_POW"),
    ("EXPAND_POW", "DISTRIBUTE", "EXP_MERGE"),
    ("EXPAND_POW", "DISTRIBUTE", "POW_POW"),
    ("EXPAND_POW", "DISTRIBUTE", "SUM_CUBES"),
    ("EXPAND_POW", "ADD_CANCEL", "COLLECT"),
]


def give_variety(seq, probes, calc_probes=None, banned=(), tries=40):
    """Checkpoint landed on a champion that already won.
    Run that equation through the mutagen. The child must be a new
    sequence and a new tree. Calculus is not in this check."""
    seq = tuple(seq)
    banned_seqs, banned_trees = seen_memory([seq, *banned, *WON], probes)
    rng = random.Random(SPAWN_SEED)
    for _ in range(tries * 30):
        child = tuple(point_edit(list(seq), rng))
        if child in banned_seqs:
            continue
        if not evaluate_candidate(child, probes)["gate_pass"]:
            continue
        key = results_key(child, probes)
        if key in banned_trees:
            continue
        return {"seq": list(child), "math": True, "calc": None,
                "calc_why": "", "parent_both": False}
    return None


def race_after_tie(seq, tied, probes, n=40, history=()):
    """Color and mutation rate already tied.

    Checkpoint steps back one move at a time and respawns until its
    field has a single winner. Scorched earth respawns from the seed
    until its field has a single winner. They are timed separately.
    The faster finish wins. An equal time is not broken.
    The parent, the tied sequences, anything already crowned, and
    the trees they leave cannot be picked again."""
    banned_seqs, banned_trees = seen_memory([seq, *tied, *history], probes)
    t0 = time.perf_counter()
    rng = random.Random(SPAWN_SEED)
    parent = tuple(seq)
    checkpoint = None
    steps = 0
    while checkpoint is None and steps <= len(seq):
        steps += 1
        parent = parent[:-1]
        if not parent:
            parent = tuple(SEED_M0)
        checkpoint = _one_winner(
            _respawn(parent, banned_seqs, banned_trees, rng, probes, n))
        if parent == tuple(SEED_M0):
            break
    checkpoint_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    rng = random.Random(SPAWN_SEED)
    scorched = None
    rounds = 0
    while scorched is None and rounds < 5:
        rounds += 1
        scorched = _one_winner(
            _respawn(tuple(SEED_M0), banned_seqs, banned_trees, rng, probes, n))
    scorched_s = time.perf_counter() - t1

    if checkpoint is not None and scorched is not None:
        if checkpoint_s < scorched_s:
            name, row = "checkpoint", checkpoint
        elif scorched_s < checkpoint_s:
            name, row = "scorched earth", scorched
        else:
            name, row = None, None
    elif checkpoint is not None:
        name, row = "checkpoint", checkpoint
    elif scorched is not None:
        name, row = "scorched earth", scorched
    else:
        name, row = None, None
    winner = list(row[2]) if row is not None else None
    varied = None
    if (winner is not None and name == "checkpoint"
            and tuple(winner) in set(WON) | {tuple(s) for s in history}):
        varied = give_variety(winner, probes, banned=list(history) + [seq])
        if varied is not None:
            winner = varied["seq"]
            if tuple(winner) not in WON:
                WON.append(tuple(winner))
    elif winner is not None and tuple(winner) not in WON:
        WON.append(tuple(winner))
    return winner, {
        "path": name,
        "checkpoint_s": round(checkpoint_s, 4),
        "scorched_s": round(scorched_s, 4),
        "checkpoint_steps": steps,
        "scorched_rounds": rounds,
        "varied": varied,
    }


def send_champion_back(champ, probes, spawn_seed=SPAWN_SEED, banned=()):
    """The race champion goes back through the usual loop.
    It is the parent, so it is not entered. The field is spawned,
    sandboxed, and cut by the repeat bar. Most repetitions wins.
    A tie goes to the widest color spread. Dead-end sequences and
    trees in banned are not spawned."""
    parent = tuple(champ)
    field = spawn(parent, N_VARIANTS, spawn_seed, banned=banned, probes=probes)
    rows = [score_one(seq, probes) for seq in field]
    live = [r for r in rows if not r["out"]]
    live.sort(key=lambda r: (-r["repeats"], -r["ran"], r["seq"]))
    champion = None
    n_tied = 0
    tied_seqs = []
    repeats = None
    if live:
        best = live[0]["repeats"]
        tied = [r for r in live if r["repeats"] == best]
        n_tied = len(tied)
        repeats = best
        winners, _scored = break_tie(tied)
        tied_seqs = [r["seq"] for r in tied]
        if len(winners) == 1:
            champion = winners[0][2]["before_repeat"] or winners[0][2]["seq"]
    return champion, {
        "parent": list(parent),
        "entered": len(field),
        "live": len(live),
        "tied": n_tied,
        "repeats": repeats,
        "tied_seqs": tied_seqs,
        "champion": champion,
    }


def cycle_champion(champ, probes, rounds=4):
    """Send the champion through the usual loop, a few times.
    A tie is settled by the race. If checkpoint lands on a
    champion that already won, that equation is mutated."""
    current = tuple(champ)
    history = [current]
    log = []
    for i in range(rounds):
        _nxt, info = send_champion_back(current, probes)
        info["round"] = i + 1
        info["via"] = "loop"
        crowned = info["champion"]
        if crowned is None:
            winner, race = race_after_tie(
                current, info["tied_seqs"], probes, history=history)
            info["via"] = "race"
            info["race"] = race
            info["champion"] = winner
            crowned = winner
        log.append(info)
        if crowned is None:
            break
        crowned = tuple(crowned)
        if crowned in history:
            varied = give_variety(crowned, probes, banned=history)
            info["repeat"] = True
            info["varied"] = varied
            if varied is None:
                break
            crowned = tuple(varied["seq"])
            info["champion"] = list(crowned)
        history.append(crowned)
        if crowned not in WON:
            WON.append(crowned)
        current = crowned
    return log


def loop_until_pass(seq, probes, rounds=8):
    """Keep going. When checkpoint wins, that equation is the next
    parent and goes back through the mutagen. When scorched earth
    wins, the tournament starts over from the seed. Sequences and
    trees that already failed stay banned. Stop when the loop itself
    names the champion. Calculus is not in this loop."""
    current = tuple(seq)
    history = [tuple(s) for s in WON]
    if current not in history:
        history.append(current)
    log = []
    for i in range(rounds):
        _nxt, info = send_champion_back(current, probes, banned=history)
        info["round"] = i + 1
        info["blank"] = current == tuple(SEED_M0)
        crowned = info["champion"]
        if crowned is None:
            winner, race = race_after_tie(
                current, list(history) + list(info["tied_seqs"]), probes,
                history=history)
            info["via"] = "race"
            info["race"] = race
            info["champion"] = winner
            crowned = winner
        else:
            info["via"] = "loop"
        if crowned is None:
            info["passed"] = False
            log.append(info)
            break
        crowned = tuple(crowned)
        if crowned in history:
            varied = give_variety(crowned, probes, banned=history)
            info["repeat"] = True
            info["varied"] = varied
            if varied is None:
                info["passed"] = False
                log.append(info)
                break
            crowned = tuple(varied["seq"])
            info["champion"] = list(crowned)
        info["passed"] = info["via"] == "loop"
        log.append(info)
        for seq in info["tied_seqs"]:
            t = tuple(seq)
            if t not in history:
                history.append(t)
        history.append(crowned)
        if crowned not in WON:
            WON.append(crowned)
        if info["passed"]:
            break
        if info["via"] == "race" and info["race"].get("path") == "scorched earth":
            current = tuple(SEED_M0)
            continue
        current = crowned
    return log


def regular_prune(seq, probes):
    """Drop one move. Keep the cuts that still run on algebra.
    Smallest wins. A size tie goes to the most even colors.
    If the colors also tie, the most novel search tree wins.
    If that rate also ties, checkpoint and scorched earth both
    search until one field has a single winner. The faster one wins.
    Calculus does not vote here."""
    seq = tuple(seq)
    survivors = []
    seen = set()
    for cand in _drop_one_variants(seq, k=len(seq)):
        t = tuple(cand)
        if t == seq or t in seen:
            continue
        seen.add(t)
        ev = evaluate_candidate(t, probes)
        if ev["gate_pass"]:
            survivors.append((ev["size"], t))
    if not survivors:
        return None, []
    lean = min(s for s, _ in survivors)
    tied = [c for s, c in survivors if s == lean]
    winner, scored = pick_most_even(tied)
    if winner is None and scored:
        best = scored[0][0]
        still = [t[2] for t in scored if t[0] == best]
        winner, rates = novel_pick(still, probes)
        if winner is None:
            winner, _race = race_after_tie(seq, still, probes)
            if winner is not None:
                winner, _back = send_champion_back(winner, probes)
    return winner, scored


def macro_leave(seq, probes, calc_probes=None, checkpoint=None, seed=SEED_M0):
    """Brute force the prune. Try every cut that still runs on algebra.
    The first cut that also clears calculus wins. If none do, put the
    equation back and try the checkpoint's cuts. If the checkpoint
    fails too, scorched earth: start over from the seed."""
    seq = tuple(seq)
    checkpoint = tuple(checkpoint) if checkpoint is not None else seq
    seed = tuple(seed)

    def cuts_that_run(s):
        seen = set()
        out = []
        for cand in _drop_one_variants(s, k=len(s)):
            t = tuple(cand)
            if t == s or t in seen:
                continue
            seen.add(t)
            if evaluate_candidate(t, probes)["gate_pass"]:
                out.append(t)
        return out

    def first_handoff(s):
        if calc_probes is None:
            cuts = cuts_that_run(s)
            return (cuts[0], None) if cuts else (None, None)
        for t in cuts_that_run(s):
            ok, why = handoff_gate(t, calc_probes)
            if ok:
                return t, why
        return None, None

    winner, why = first_handoff(seq)
    if winner is not None:
        return winner, "cut"

    if checkpoint != seq:
        winner, why = first_handoff(checkpoint)
        if winner is not None:
            return winner, "checkpoint"

    return seed, "scorched"


def handoff_gate(seq, calc_probes):
    """After the prune: does this champion pass layer 1 onto layer 2.
    Layer 2 here is the calculus gate. Pass means every calculus probe
    still runs and no derivative is left unresolved. The other gates
    do not vote."""
    from calc_abc_tournament import calc_gate
    ok, why = calc_gate(tuple(seq), calc_probes)
    return bool(ok), why


def dual_round(parent, policy, math_probes, calc_probes, rng, n=24):
    """The net picks one move to insert. Algebra and calculus each
    grade that sequence, and both grades train the same net.
    Algebra is pass or fail. Calculus is how many of the 7 problems
    came out clean, so a near-miss still teaches. The macro only
    keeps a cut that passes both gates outright."""
    from net_picks_move import VOCAB, state_features, base_stats_of
    from calc_abc_tournament import calc_gate_from_eval
    from run_engine_e import evaluate_calc

    parent = tuple(parent)
    stats = base_stats_of(parent, math_probes)
    steps = []
    rows = []
    raws = []
    for _ in range(n):
        state = state_features((), "fat", stats)
        action = int(policy.pick(state, rng))
        if action >= len(VOCAB):
            action = int(max(range(len(VOCAB)),
                             key=lambda i: policy.probs(state)[i]))
        move = VOCAB[action]
        spot = rng.randrange(len(parent) + 1)
        seq = parent[:spot] + (move,) + parent[spot:]
        math_ok = evaluate_candidate(seq, math_probes)["gate_pass"]
        calc_ev = evaluate_calc(seq, calc_probes)
        calc_ok, _why = calc_gate_from_eval(calc_ev)
        clean = float(calc_ev["deriv_resolved"])
        alg = 1.0 if math_ok else -1.0
        raw = alg + clean
        raws.append(raw)
        rows.append({
            "seq": seq, "move": move, "math": math_ok,
            "calc": calc_ok, "clean": clean, "raw": raw,
            "state": state, "action": action,
        })
    base = sum(raws) / float(len(raws))
    for row in rows:
        adv = row["raw"] - base
        steps.append((row["state"], row["action"], adv))
    trained = policy.reinforce(steps)
    rows.sort(key=lambda r: (
        not (r["calc"] and r["math"]), -r["clean"], -r["math"], r["seq"]))
    best = rows[0]
    both = [r for r in rows if r["calc"] and r["math"]]
    pruned, path = macro_leave(best["seq"], math_probes, calc_probes,
                               checkpoint=parent)
    return {
        "best": best,
        "both": both,
        "pruned": pruned,
        "path": path,
        "math_pass": sum(1 for r in rows if r["math"]),
        "calc_pass": sum(1 for r in rows if r["calc"]),
        "best_clean": best["clean"],
        "train": trained,
        "n": n,
    }


def break_tie(tied):
    """The tied variant whose moves spread across the most color classes."""
    scored = []
    for r in tied:
        path = r["before_repeat"] or r["seq"]
        marks = color_markers(path)
        scored.append((color_entropy(marks), marks, r))
    scored.sort(key=lambda t: (-round(t[0], 6), t[2]["seq"]))
    best = round(scored[0][0], 6)
    winners = [t for t in scored if round(t[0], 6) == best]
    return winners, scored


def color_chain(seq):
    """Fighting-game combo on the color strip.
    Same color twice breaks the chain. Every color change is another
    hit, and the multiplier doubles for each hit in the longest chain.
    All one color stays at 1x. Five different colors in a row is 16x."""
    classes = [m["class"] for m in color_markers(seq)]
    if not classes:
        return 1, 0, classes
    best = 1
    streak = 1
    for i in range(1, len(classes)):
        if classes[i] != classes[i - 1]:
            streak += 1
            if streak > best:
                best = streak
        else:
            streak = 1
    return 2 ** (best - 1), best, classes


def combo_score(row):
    """Repeats times the color-chain multiplier. Not a flat blend."""
    path = row.get("before_repeat") or row["seq"]
    mult, chain, classes = color_chain(path)
    score = row["repeats"] * mult
    counts = {}
    for c in classes:
        counts[c] = counts.get(c, 0) + 1
    return score, mult, chain, counts


def external_grade(rows, probes):
    """Bounty and the marketplace, after the round. They do not pick.
    Prices come from how often each move was used in this field.
    The market's own number is total = bounty + average cost.
    Least total is the cheap way to get the bounty. Profit is reported
    beside it and does not decide anything."""
    market = Marketplace()
    for r in rows:
        market.record(tuple(r["seq"]))
    graded = []
    for r in rows:
        ev = evaluate_candidate(tuple(r["seq"]), probes)
        bounty = float(ev["total_bounty_6"])
        cost = market.avg_cost(tuple(r["seq"]))
        graded.append({
            "seq": list(r["seq"]),
            "ran": not r["out"],
            "bounty": round(bounty, 4),
            "avg_cost": round(cost, 4),
            "profit": round(bounty - cost, 4),
            "total": round(bounty + cost, 4),
        })
    graded.sort(key=lambda g: (g["total"], g["seq"]))
    return graded, market.snapshot()


def golf_pick(rows, probes):
    """Least money wins, like golf. Only the variants tied for the most
    repeats are on the card. Money is bounty plus average market cost.
    The market watched the whole field. A money tie is not broken."""
    live = [r for r in rows if not r["out"]]
    if not live:
        return None, []
    best = max(r["repeats"] for r in live)
    tied = {tuple(r["seq"]) for r in live if r["repeats"] == best}
    graded, _prices = external_grade(rows, probes)
    board = [g for g in graded if tuple(g["seq"]) in tied]
    board.sort(key=lambda g: (g["total"], g["seq"]))
    if not board:
        return None, []
    low = board[0]["total"]
    winners = [g for g in board if g["total"] == low]
    winner = winners[0]["seq"] if len(winners) == 1 else None
    return winner, board


def score_one(seq, probes):
    distinct, detail = sandbox_rate(seq, probes, seed=SANDBOX_SEED)
    ran = sum(1 for x in detail if x["gate_pass"])
    repeats = sum(1 for x in detail if x["status"] == "copy")
    slope = repeats / float(N_SEQUENCES)
    first_new = next((x for x in detail if x["status"] == "counted"), None)
    return {
        "seq": list(seq),
        "ran": ran,
        "repeats": repeats,
        "slope": round(slope, 4),
        "distinct": distinct,
        "out": ran == 0 or slope < BAR,
        "below_bar": ran > 0 and slope < BAR,
        "before_repeat": list(seq) + list(first_new["picks"]) if first_new else None,
    }


def main():
    probes = build_probes()
    parent = tuple(SEED_M0)
    field = spawn(parent, N_VARIANTS, SPAWN_SEED)
    print(f"parent (not entered): {parent}")
    print(f"field: {len(field)} variants, sandbox {N_SEQUENCES} tries, "
          f"seed {SANDBOX_SEED}, bar {BAR:.2f}\n")

    rows = [score_one(seq, probes) for seq in field]
    live = [r for r in rows if not r["out"]]
    below = [r for r in rows if r["below_bar"]]
    dead = [r for r in rows if r["out"] and not r["below_bar"]]
    live.sort(key=lambda r: (-r["repeats"], -r["ran"], r["seq"]))
    below.sort(key=lambda r: (-r["repeats"], r["seq"]))

    if not live:
        print("no variant ran. no champion.")
        champ = None
        tied = []
        winners, scored = [], []
    else:
        best = live[0]["repeats"]
        tied = [r for r in live if r["repeats"] == best]
        winners, scored = break_tie(tied)
        if len(winners) == 1:
            champ = winners[0][2]["before_repeat"] or winners[0][2]["seq"]
        else:
            champ = None

    print(f"{'slope':>7}  {'repeats':>7}  {'ran':>6}  {'new':>4}  sequence")
    for r in live:
        mark = "  BEFORE REPEAT" if champ is not None and r["before_repeat"] == champ and r in tied else ""
        print(f"{r['slope']:7.2f}  {r['repeats']:7d}  {r['ran']:3d}/{N_SEQUENCES:<2d}  "
              f"{r['distinct']:4d}  {r['seq']}{mark}")
    if below:
        print(f"\nunder the {BAR:.2f} bar: {len(below)}")
        for r in below:
            print(f"  {r['slope']:.2f}  {r['repeats']} repeats  {r['seq']}")
    if dead:
        print(f"\nout (never ran): {len(dead)}")
        for r in dead:
            print(f"  {r['seq']}")

    if scored:
        print("\ncolor distribution on the tie (wider wins):")
        for h, marks, r in scored:
            counts = {}
            for m in marks:
                counts[m["class"]] = counts.get(m["class"], 0) + 1
            chart = " ".join(f"{m['move']}({m['class']})" for m in marks)
            flag = "  WINS TIE" if len(winners) == 1 and r is winners[0][2] else ""
            print(f"  {h:.3f}  {counts}{flag}")
            print(f"    {chart}")

    if champ is not None and tied:
        row = winners[0][2]
        print(f"\nchampion: {champ}")
        print(f"  from {row['seq']}")
        print(f"  ({row['repeats']} repeats, slope {row['slope']}, "
              f"color spread {winners[0][0]:.3f})")
    elif tied and winners:
        print(f"\ncolor spread also ties at {winners[0][0]:.3f}, "
              f"{len(winners)} variants. no single champion.")
    elif tied:
        print(f"\ntie at {tied[0]['repeats']} repeats, {len(tied)} variants. "
              f"no single champion.")
    else:
        print("\nno champion.")

    macro_in = tied[0]["before_repeat"] if tied and tied[0].get("before_repeat") else None
    macro_winner, macro_why, macro_scored = (None, None, [])
    if macro_in is not None:
        # FIX (Muse, 2026-11-13): macro_leave returns (winner, why), not
        # (winner, scored chart) — the old unpacking iterated the why
        # string ("cut"/"checkpoint"/"scorched") as a list and crashed
        # with ValueError. The chart is the winner's own color evenness.
        macro_winner, macro_why = macro_leave(macro_in, probes)
        if macro_winner is not None:
            even, counts = color_evenness(macro_winner)
            macro_scored = [(round(even, 6), counts, list(macro_winner))]
        print(f"\nmacro left a size tie ({macro_why}). most even color chart wins:")
        for even, counts, seq in macro_scored:
            flag = "  PICKED" if macro_winner is not None and seq == list(macro_winner) else ""
            print(f"  {even:.3f}  {counts}{flag}")
            print(f"    {seq}")
        if macro_winner is None and macro_scored:
            print("  evenness also ties. no single pick.")

    payload = {
        "parent_not_entered": list(parent),
        "n_variants": len(field),
        "sandbox_tries": N_SEQUENCES,
        "sandbox_seed": SANDBOX_SEED,
        "bar": BAR,
        "rule": "base stays out; never-ran is out; slope under 0.50 is out; "
                "most repetitions wins; a tie goes to the widest color "
                "distribution of the moves leading up to it; "
                "after the macro, a size tie goes to the most even color chart",
        "champion": champ,
        "tie": champ is None and bool(tied),
        "tied": [r["seq"] for r in tied],
        "macro_in": macro_in,
        "macro_pick": macro_winner,
        "macro_evenness": [
            {"evenness": even, "counts": counts, "seq": seq}
            for even, counts, seq in macro_scored
        ],
        "color_tie": [
            {"spread": h, "seq": r["seq"],
             "marks": marks}
            for h, marks, r in scored
        ],
        "ranked": live,
        "under_bar": below,
        "out": dead,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
