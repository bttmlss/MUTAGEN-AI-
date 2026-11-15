#!/usr/bin/env python3
"""Net arena: layer 1 and layer 2, with neural nets as the objects.

New file. Does not modify the shipped loops or the earlier arena.

One mutagen model, the selector, is in charge of mutating weights.
It produces a population. The population sits a fixed crossexam.
The best score wins.

Layer 1 (micro): the selector mutates the current base into a
population, the parent included. They sit the exam. Best score is
the micro champion.

Layer 2 (macro): the selector mutates the micro champion into a new
population, the micro champion included. They sit the same exam.
Best score is the generation champion, and that champion is the
base of the next generation.

The floor is chance on the exam. A net lifts off the floor only
when its score is strictly above chance. Only then are its weights
copied into the selector. Below the floor the selector is left
alone, even if that net won the generation.
"""
import os

import numpy as np
import random

N_FEATURES = 4
N_CANDIDATES = 3
CHANCE = 1.0 / N_CANDIDATES

# Where the live net's weights persist between runs. Resolved against
# this file so it works no matter the working directory.
LIVE_NET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "live_net.npz")


class Net:
    """A linear scorer. score(x) = w · x. Ties are left as ties."""

    def __init__(self, w):
        self.w = np.asarray(w, dtype=float).copy()

    def score(self, x):
        return float(self.w @ np.asarray(x, dtype=float))

    def copy(self):
        return Net(self.w)


def build_exam(n=48, seed=0):
    """Fixed crossexam. Each item is 3 candidates and the measured
    best. Feature 0 is the signal; the rest are noise. Chance is
    1/3. A net that weights feature 0 up scores above chance."""
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n):
        cands = []
        for _c in range(N_CANDIDATES):
            x = rng.normal(size=N_FEATURES)
            cands.append(x)
        best = int(np.argmax([c[0] for c in cands]))
        items.append({"cands": cands, "best": best})
    return items


def crossexam(net, exam):
    """Accuracy on the exam. A tie credits 1/|tie|, so the order of
    the candidates cannot decide the score."""
    credit = 0.0
    for item in exam:
        scores = [net.score(c) for c in item["cands"]]
        top = max(scores)
        tied = [i for i, s in enumerate(scores) if s == top]
        if item["best"] in tied:
            credit += 1.0 / len(tied)
    return credit / len(exam)


def lifts_off(score, floor=CHANCE):
    """Strictly above chance. Exact chance is the floor, and the
    float noise on a perfect tie is not a lift."""
    return score > floor + 1e-9


def mutate(parent, selector, rng, scale=0.15):
    """The selector chooses the direction. Its own weights, mixed
    with fresh noise, are the delta. A zero selector mutates with
    pure noise."""
    direction = np.asarray(selector.w, dtype=float)
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction = direction / norm
    noise = rng.normal(size=parent.w.shape)
    noise = noise / (np.linalg.norm(noise) + 1e-8)
    step = scale * (0.5 * direction + 0.5 * noise)
    return Net(parent.w + step)


def population(parent, selector, rng, n, scale=0.15):
    """Parent first, then n-1 mutations the selector chose."""
    out = [parent.copy()]
    for _ in range(n - 1):
        out.append(mutate(parent, selector, rng, scale=scale))
    return out


def compete(nets, exam):
    """Return (winner_index, scores). Ties keep the earliest net,
    which is the parent when the parent was placed first."""
    scores = [crossexam(net, exam) for net in nets]
    winner = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return winner, scores


def run_generation(base, selector, exam, rng, pop=6, scale=0.15):
    """One generation: layer 1, then layer 2.

    Returns the generation record and the next base. The selector
    is mutated in place only when the champion lifts off the floor.
    """
    micro = population(base, selector, rng, pop, scale=scale)
    micro_i, micro_scores = compete(micro, exam)
    micro_champ = micro[micro_i]

    macro = population(micro_champ, selector, rng, pop, scale=scale)
    macro_i, macro_scores = compete(macro, exam)
    champ = macro[macro_i]
    champ_score = macro_scores[macro_i]

    committed = False
    if lifts_off(champ_score):
        selector.w = champ.w.copy()
        committed = True

    rec = {
        "micro_scores": [round(s, 4) for s in micro_scores],
        "micro_winner": micro_i,
        "micro_score": round(micro_scores[micro_i], 4),
        "macro_scores": [round(s, 4) for s in macro_scores],
        "macro_winner": macro_i,
        "champ_score": round(champ_score, 4),
        "floor": CHANCE,
        "lifted": committed,
        "committed": committed,
    }
    return rec, champ


def run_arena(gens=5, pop=6, seed=11, exam=None, scale=0.15):
    """Run the arena. Starts from a zero net, which scores at
    chance, so the selector begins with nothing committed."""
    rng = np.random.default_rng(seed)
    exam = exam if exam is not None else build_exam(seed=seed)
    base = Net(np.zeros(N_FEATURES))
    selector = Net(np.zeros(N_FEATURES))
    history = []
    for g in range(1, gens + 1):
        rec, base = run_generation(base, selector, exam, rng,
                                   pop=pop, scale=scale)
        rec["gen"] = g
        rec["selector"] = [round(float(x), 4) for x in selector.w]
        history.append(rec)
    return {"floor": CHANCE, "gens": gens, "pop": pop, "seed": seed,
            "history": history,
            "final_selector": [round(float(x), 4) for x in selector.w],
            "final_base_score": round(crossexam(base, exam), 4)}


def _key(net):
    return tuple(round(float(x), 4) for x in net.w)


def _unique(scores):
    """Highest score, only if one net holds it. A tie is not a champion."""
    best = max(scores)
    winners = [i for i, s in enumerate(scores) if abs(s - best) <= 1e-9]
    if len(winners) != 1:
        return None, best
    return winners[0], best


def run_continuous(rounds=12, pop=8, seed=11, exam=None, scale=0.15):
    """The same loop, for a net.

    Spawn variants of the current net. The parent is not entered.
    One net uniquely above the floor is the champion and replaces
    the old one, and its weights commit to the selector. A tie or a
    miss goes to checkpoint (mutate from the previous net) against
    scorched earth (start from a blank net). The faster field that
    names one champion wins. A net that already failed stays banned.
    """
    import time
    rng = np.random.default_rng(seed)
    exam = exam if exam is not None else build_exam(seed=seed)
    parent = Net(np.zeros(N_FEATURES))
    selector = Net(np.zeros(N_FEATURES))
    previous = parent.copy()
    banned = {_key(parent)}
    log = []

    def field(root, n):
        out = []
        tries = 0
        while len(out) < n and tries < n * 20:
            tries += 1
            child = mutate(root, selector, rng, scale=scale)
            if _key(child) in banned:
                continue
            out.append(child)
        return out

    def one_winner(nets):
        if not nets:
            return None, []
        scores = [crossexam(n, exam) for n in nets]
        idx, best = _unique(scores)
        if idx is None or not lifts_off(best):
            return None, scores
        return nets[idx], scores

    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        ck_nets = field(previous, pop)
        ck, ck_scores = one_winner(ck_nets)
        ck_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        sc_nets = field(Net(np.zeros(N_FEATURES)), pop)
        sc, sc_scores = one_winner(sc_nets)
        sc_s = time.perf_counter() - t1

        # The ordinary field of the current parent, parent not entered.
        t2 = time.perf_counter()
        live = field(parent, pop)
        champ, scores = one_winner(live)
        live_s = time.perf_counter() - t2

        path = "loop"
        if champ is None:
            if ck is not None and sc is not None:
                if ck_s < sc_s:
                    path, champ = "checkpoint", ck
                elif sc_s < ck_s:
                    path, champ = "scorched earth", sc
                else:
                    path, champ = "time tie", None
            elif ck is not None:
                path, champ = "checkpoint", ck
            elif sc is not None:
                path, champ = "scorched earth", sc
            else:
                path = "none"

        committed = False
        if champ is not None and lifts_off(crossexam(champ, exam)):
            previous = parent
            parent = champ
            selector.w = champ.w.copy()
            committed = True
            banned.add(_key(champ))
        elif path == "scorched earth":
            previous = parent
            parent = Net(np.zeros(N_FEATURES))

        log.append({
            "round": r,
            "path": path,
            "passed": committed,
            "score": round(crossexam(parent, exam), 4),
            "live_s": round(live_s, 4),
            "checkpoint_s": round(ck_s, 4),
            "scorched_s": round(sc_s, 4),
            "selector": [round(float(x), 4) for x in selector.w],
        })
        if committed and path == "loop":
            # A pass still continues: the champion is the next parent.
            continue
    return {"floor": CHANCE, "rounds": rounds, "log": log,
            "final_score": round(crossexam(parent, exam), 4)}


def two_floors(parent=None, pop=3, seed=11):
    """Two floors for a net that picks mutations.

    Floor 1: the sequence the net builds repeats more than a random
    pick on the same base. Floor 2: it repeats more than the base
    mutation equation itself. Clearing floor 1 is lift-off. Clearing
    both is the only result that may rewrite the selector.
    """
    from inception_rate import YARDSTICK, sandbox_rate
    from net_picks_move import (MovePickerPolicy, UniformMovePolicy,
                                base_stats_of, build_sequence)
    from mutation import SEED_M0
    from run_design_b import build_probes

    probes = build_probes()
    parent = tuple(parent) if parent is not None else tuple(SEED_M0)
    base_repeats, _ = sandbox_rate(parent, probes)
    stats = base_stats_of(parent, probes)
    rng = random.Random(seed)
    random_seq, _ = build_sequence(
        UniformMovePolicy(), stats, YARDSTICK, rng=rng)
    random_repeats, _ = sandbox_rate(random_seq, probes)
    rows = []
    for i in range(pop):
        net = MovePickerPolicy(seed=seed + 1 + i)
        seq, _steps = build_sequence(net, stats, YARDSTICK, rng=rng)
        repeats, _ = sandbox_rate(seq, probes)
        floor1 = repeats > random_repeats
        floor2 = repeats > base_repeats
        rows.append({
            "net": i,
            "seq": list(seq),
            "repeats": repeats,
            "floor1_random": floor1,
            "floor2_base": floor2,
            "commit": floor1 and floor2,
        })
    return {
        "base": list(parent),
        "base_repeats": base_repeats,
        "random_seq": list(random_seq),
        "random_repeats": random_repeats,
        "nets": rows,
    }


def live_commit(seed=11):
    """The live model is one net plus the math engine.

    It runs until the loop names a champion equation. That equation
    mutates three variants of the same model. Each variant runs its
    own tournament. The one winner is written back into the live
    program. A tie races checkpoint and scorched earth together.
    The faster one that names a single winner is written back.
    """
    from inception_rate import sandbox_rate
    from layer1_repeat_round import loop_until_pass
    from mutation import SEED_M0, point_edit
    from net_picks_move import MovePickerPolicy
    from run_design_b import build_probes

    probes = build_probes()
    live_net = MovePickerPolicy(seed=seed)
    log = loop_until_pass(tuple(SEED_M0), probes, rounds=1)
    info = log[0]
    champ = info.get("champion")
    if not champ:
        return {"champion": None, "written": None, "via": info.get("via")}
    rng = random.Random(seed)
    variants = []
    seen = {tuple(champ)}
    while len(variants) < 3:
        child = tuple(point_edit(list(champ), rng))
        if child in seen:
            continue
        seen.add(child)
        net = MovePickerPolicy(seed=seed)
        net.params = {k: v.copy() for k, v in live_net.params.items()}
        rs = np.random.RandomState(seed + len(variants) + 1)
        for k, v in net.params.items():
            step = rs.normal(size=v.shape)
            step = step / (np.linalg.norm(step) + 1e-8)
            net.params[k] = v + 0.05 * len(tuple(champ)) * step
        repeats, _detail = sandbox_rate(child, probes)
        variants.append({"eq": list(child), "repeats": repeats})
    best = max(v["repeats"] for v in variants)
    winners = [v for v in variants if v["repeats"] == best]
    race = None
    if len(winners) == 1:
        written = winners[0]["eq"]
    else:
        from layer1_repeat_round import race_after_tie
        tied = [tuple(v["eq"]) for v in winners]
        written, race = race_after_tie(tuple(champ), tied, probes)
    return {
        "via": info.get("via"),
        "champion": list(champ),
        "variants": variants,
        "race": race,
        "written": written,
    }


def _copy_net(net, seed):
    from net_picks_move import MovePickerPolicy
    out = MovePickerPolicy(seed=seed)
    out.params = {k: v.copy() for k, v in net.params.items()}
    return out


def save_live_net(net, path=LIVE_NET_PATH):
    """Persist a net's weights so the next run starts from them."""
    np.savez(path, **{k: np.asarray(v) for k, v in net.params.items()})
    return path


def load_live_net(path=LIVE_NET_PATH, seed=11):
    """Load a saved live net, or None when no save exists yet."""
    if not os.path.exists(path):
        return None
    from net_picks_move import MovePickerPolicy
    net = MovePickerPolicy(seed=seed)
    d = np.load(path)
    net.params = {k: np.array(d[k]) for k in d.files}
    net._m = {k: np.zeros_like(v) for k, v in net.params.items()}
    net._v = {k: np.zeros_like(v) for k, v in net.params.items()}
    net._t = 0
    return net


def _mutate_net(net, equation, salt, scale=0.05):
    """The champion equation is the mutator. salt picks which
    application of that same equation this variant is."""
    out = _copy_net(net, salt)
    rs = np.random.RandomState(salt + sum(len(m) for m in equation))
    for k, v in out.params.items():
        step = rs.normal(size=v.shape)
        step = step / (np.linalg.norm(step) + 1e-8)
        out.params[k] = v + scale * len(tuple(equation)) * step
    delta = sum(float(np.linalg.norm(out.params[k] - net.params[k]))
                for k in net.params)
    return out, round(delta, 4)


def _algebra_only(policy):
    return policy if isinstance(policy, _AlgebraOnly) else _AlgebraOnly(policy)


def _score_picker(policy, parent, probes, rng):
    from inception_rate import YARDSTICK, sandbox_rate, N_SEQUENCES
    from net_picks_move import base_stats_of, build_sequence
    stats = base_stats_of(parent, probes)
    seq, _steps = build_sequence(
        _algebra_only(policy), stats, YARDSTICK, rng=rng, greedy=True)
    # FIX (Muse, 2026-11-13, Adrian's call): score by REPETITIONS, like
    # stage one. sandbox_rate's first return is the DISTINCT count, not
    # repeats -- the old code returned distinct mislabeled as repeats.
    # Same computation as score_one in layer1_repeat_round.py.
    _distinct, detail = sandbox_rate(seq, probes)
    repeats = sum(1 for x in detail if x["status"] == "copy")
    # ENFORCE THE HALFWAY BAR (Muse, 2026-11-13, Adrian's call): same rule
    # as score_one in layer1_repeat_round.py -- out if the pick never ran
    # or its repeat slope is under BAR (0.50). A below-bar pick scores 0
    # and cannot win, no matter how it ranks against the live net.
    BAR = 0.50  # keep in sync with layer1_repeat_round.py:35
    ran = sum(1 for x in detail if x["gate_pass"])
    slope = repeats / float(N_SEQUENCES)
    if ran == 0 or slope < BAR:
        return 0, list(seq)
    return repeats, list(seq)


class _AlgebraOnly:
    """The arena picks algebra moves only. Calculus and coding
    moves stay in the codebase for their own engines."""

    def __init__(self, policy):
        from moves import DRAW_BANK
        from net_picks_move import N_ACTIONS, STOP_IDX, VOCAB_INDEX
        self.policy = policy
        self.keep = {VOCAB_INDEX[m] for m in DRAW_BANK}
        self.keep.add(STOP_IDX)
        self.n = N_ACTIONS

    def probs(self, state):
        import numpy as np
        p = np.asarray(self.policy.probs(state), dtype=float).copy()
        mask = np.zeros(self.n)
        for i in self.keep:
            mask[i] = 1.0
        p = p * mask
        if p.sum() <= 0:
            p = mask
        return p / p.sum()

    def pick(self, state, rng, greedy=False):
        import numpy as np
        p = self.probs(state)
        if greedy:
            return int(np.argmax(p))
        r = rng.random()
        c = 0.0
        for i, x in enumerate(p):
            c += float(x)
            if r < c:
                return i
        return len(p) - 1


def net_change(equation, seed=11):
    """The arena's product is a change to the net.

    The champion equation mutates three copies of the live net.
    Floor is a random picker's score. Last iteration is the live
    net's score. A change is written back only when it is the unique
    winner and it is above both.
    """
    from mutation import SEED_M0
    from net_picks_move import MovePickerPolicy, UniformMovePolicy
    from run_design_b import build_probes

    probes = build_probes()
    parent = tuple(SEED_M0)
    equation = tuple(equation)
    live = MovePickerPolicy(seed=seed)
    rng = random.Random(seed)
    last, _live_seq = _score_picker(live, parent, probes, rng)
    floor, _rand_seq = _score_picker(UniformMovePolicy(), parent, probes, rng)
    rows = []
    for i in range(3):
        variant, delta = _mutate_net(live, equation, seed + i + 1)
        repeats, seq = _score_picker(variant, parent, probes, random.Random(seed + i))
        rows.append({
            "variant": i + 1,
            "delta": delta,
            "repeats": repeats,
            "above_floor": repeats > floor,
            "above_last": repeats > last,
            "seq": seq,
        })
    best = max(r["repeats"] for r in rows)
    winners = [r for r in rows
               if r["repeats"] == best and r["above_floor"] and r["above_last"]]
    written = winners[0]["variant"] if len(winners) == 1 else None
    return {"floor": floor, "last": last, "variants": rows, "written": written}


def _nudge(net, salt, scale=0.27):
    """A slight change to the live net. Same mind, small step.

    The step is RELATIVE to each tensor's own size (Muse, 2026-11-13,
    Adrian's call): each tensor moves by scale * its own norm, so the
    step is a genuine slight change instead of an absolute one that
    swamps the small tensors. At scale 1.0 the old absolute step moved
    the weights by ~4.0 total norm (~27% of the ~15 total) and replaced
    the biases (norm 1.0 each) with noise. The max(..., 1.0) floor
    keeps zero-initialized biases moving: a fresh net's b1/b2 are 0,
    and without the floor a relative step would be 0 and the biases
    would freeze at 0. At scale 0.05 the total delta is ~0.75, about
    5% of the weight norm, and each bias moves by ~0.05, not 1.0.
    Default scale raised 0.05 -> 0.27 (2026-11-13, Adrian's call):
    0.05 was too small -- variants were near-clones whose picks never
    changed length, so the arena went silent; 0.27 is the measured
    threshold where variants start finding winners.
    """
    out = _copy_net(net, salt)
    rs = np.random.RandomState(salt)
    for k, v in out.params.items():
        step = rs.normal(size=v.shape)
        step = step / (np.linalg.norm(step) + 1e-8)
        out.params[k] = v + scale * max(float(np.linalg.norm(v)), 1.0) * step
    delta = sum(float(np.linalg.norm(out.params[k] - net.params[k]))
                for k in net.params)
    return out, round(delta, 4)


def _stage_ones(policy, parent, probes, trials, seed):
    """One net runs several stage-one tournaments. Each tournament
    is the net picking a mutation and that mutation being scored.
    The net's score is its best mutation.
    NOTE (2026-11-14): the trials are byte-identical -- the pick is
    greedy (RNG never affects it) and sandbox_rate re-seeds to 7 --
    so trials=1 gives the same result as trials=3. The default is 1;
    the trials param is kept so scripted tests can still pass any
    count. Reporting lists ("trials") are 1-element now."""
    best = -1
    best_seq = None
    scores = []
    for t in range(trials):
        repeats, seq = _score_picker(
            policy, parent, probes, random.Random(seed + t))
        scores.append(repeats)
        if repeats > best:
            best, best_seq = repeats, seq
    return best, scores, best_seq


def _fitback_check(seq, probes):
    """Fourth write-back condition: the winner's pick must fit back
    into the layer-1 flow (fitback_pick.py), not just repeat. A check
    that itself errors is a FAIL, never a crash: the live net stays
    unchanged and the error shows in the result as CHECK_ERROR."""
    try:
        from fitback_pick import fitback_pick
        return fitback_pick(seq, probes)
    except Exception as e:  # noqa: BLE001 - the filter must not crash the arena
        return ("FAIL", f"CHECK_ERROR: {e}",
                {"seq": list(seq), "checks": []})


def _macro_prune(seq, probes):
    """Prune the winner's pick by one move (macro_leave), at write-back
    time only. A cut is accepted only when macro_leave says "cut": on
    failure it returns (seed, "scorched"), which is NOT a prune --
    recording the seed as the pick would be wrong. A prune that itself
    errors is treated as no prune, never a crash: the write-back still
    happens with the unpruned pick."""
    try:
        from layer1_repeat_round import macro_leave
        pruned, why = macro_leave(tuple(seq), probes)
    except Exception:  # noqa: BLE001 - the prune must not crash the arena
        return list(seq), None
    if why != "cut":
        return list(seq), None
    return list(pruned), {"from": list(seq), "to": list(pruned),
                         "path": why}


def _score_seq(seq, probes):
    """Repeat count of a given pick. Same bar as _score_picker:
    0 when the pick never runs or its slope is under 0.50."""
    from inception_rate import sandbox_rate, N_SEQUENCES
    _distinct, detail = sandbox_rate(tuple(seq), probes)
    repeats = sum(1 for x in detail if x["status"] == "copy")
    ran = sum(1 for x in detail if x["gate_pass"])
    slope = repeats / float(N_SEQUENCES)
    if ran == 0 or slope < 0.50:
        return 0, list(seq)
    return repeats, list(seq)


def _fractal_race(tied, probes, rounds=10, k=4, seed=11,
                  max_parents=32, max_scored=400):
    """Best-fractal-wins tiebreaker (Adrian, 2026-11-14): when two or
    more sequences tie on the quality key, sandbox each and see
    which fits back; among the ones that do, the one that spawns
    the most diverse versions of itself wins. A race of attrition,
    not a repeat count and not speed: each tied sequence starts as
    the sole parent, and every round each parent spawns K
    point-edited offspring. An offspring COUNTS when it passes
    fit-back (_fitback_check: value preserved, forward+alive, no
    dead moves, mini-run) -- the tied contender whose offspring
    pass fit-back / would write back the most, wins (Adrian,
    2026-11-15). The gate (_score_seq repeats > 0, i.e. it ran and
    its repeat slope cleared the 0.50 bar) is a cheap pre-filter
    before the expensive fit-back call. Fit-back-passing offspring,
    deduplicated by sequence tuple, become the next round's parents.
    The fractal count is the total distinct fit-back-passing
    offspring across all rounds -- the size of the branching tree.
    A tied sequence that fails fit-back is out (fractal 0).
    GLOBAL ATTRITION STOP (Adrian, 2026-11-15): the race is between
    TWO -- a leading pair. The tied sequences advance in lockstep,
    round by round. After each round, identify the leading pair
    (the top two tied sequences by current fractal count). THE
    rival is the second-place sequence in that pair. When THE rival
    stalls (a round with zero new distinct fit-back-passing
    offspring for that sequence), run exactly ONE more level (one
    more round) for all sequences, then END the entire fractal
    race -- every sequence stops, even ones that were still growing.
    A sequence that is NOT in the leading pair stalling does NOT
    trigger the stop. If exactly two sequences are racing, the pair
    is those two (each is the other's rival -- when either stalls,
    that is THE rival stalling). The stop is dynamic, never a
    hardcoded layer: the stopping layer is determined each race by
    when the first stall happens. Rationale (Adrian): or else a
    super potent mutation would just repeat endlessly. The race is
    deterministic: each tied sequence gets its own rng
    (seed + index), and sandbox_rate re-seeds to 7. It is bounded:
    at most max_parents parents per round and at most max_scored
    scored offspring per tied sequence, plus the attrition stop, so
    a runaway branching tree cannot stall the arena. Returns a dict
    keyed by tied sequence tuple: {"fitback": verdict, "reason":
    str, "fractal": int, "rounds": int, "scored": int,
    "fitback_checked": int, "attrition_stop_round": int or None,
    "first_stall_seq": str or None, "stall_round": int or None}.
    "attrition_stop_round" is the 1-based layer of the final round
    run (one level after the rival stalled); "first_stall_seq" is
    the rival that stalled first (space-joined); "stall_round" is
    the 1-based layer in which it stalled. All three are None when
    the race ended by the round/scoring caps or by every sequence
    stalling, without the attrition stop firing."""
    from mutation import point_edit
    out = {}
    states = {}
    tied_index = {}
    for i, seq in enumerate(tied):
        seq = tuple(seq)
        tied_index[seq] = i
        verdict, reason, _rep = _fitback_check(list(seq), probes)
        if verdict != "PASS":
            out[seq] = {"fitback": verdict, "reason": reason,
                        "fractal": 0, "rounds": 0, "scored": 0,
                        "fitback_checked": 0,
                        "attrition_stop_round": None,
                        "first_stall_seq": None,
                        "stall_round": None}
            continue
        states[seq] = {
            "reason": reason,
            "rng": random.Random(seed + i),
            "seen": set(),
            "working": set(),
            "parents": [seq],
            "scored": 0,
            "fitback_checked": 0,
            "rounds_run": 0,
            "done": False,
        }
    racing = list(states.keys())
    attrition_stop_round = None
    first_stall_seq = None
    stall_round = None
    stop_after_next = False
    for r in range(rounds):
        # Run one round for each racing sequence that is not done.
        new_this_round = {}
        for seq in racing:
            st = states[seq]
            if st["done"] or st["scored"] >= max_scored:
                if st["scored"] >= max_scored:
                    st["done"] = True
                new_this_round[seq] = 0
                continue
            new_parents = []
            for parent in st["parents"]:
                if st["scored"] >= max_scored:
                    break
                for _ in range(k):
                    if st["scored"] >= max_scored:
                        break
                    child = point_edit(parent, st["rng"])
                    if child in st["seen"] or child == seq:
                        continue
                    st["seen"].add(child)
                    repeats, _ = _score_seq(child, probes)
                    st["scored"] += 1
                    if repeats <= 0:
                        continue
                    # Fit-back is the counting criterion (Adrian,
                    # 2026-11-15): an offspring counts only if it
                    # fits back / would write back. The gate above
                    # is a cheap pre-filter -- fit-back is far more
                    # expensive (~3.5s for a PASS, mostly the
                    # mini-run), so it runs only on gate-passers.
                    fb_verdict, _, _ = _fitback_check(list(child), probes)
                    st["fitback_checked"] += 1
                    if fb_verdict == "PASS":
                        st["working"].add(child)
                        new_parents.append(child)
            st["rounds_run"] += 1
            new_this_round[seq] = len(new_parents)
            if not new_parents:
                st["done"] = True
            else:
                # Deterministic cap on the next round's parents: keep
                # the first max_parents in generation order.
                st["parents"] = new_parents[:max_parents]
        # After the round: if this WAS the extra round, stop everything.
        if stop_after_next:
            attrition_stop_round = r + 1
            break
        # Identify the leading pair (top two by current fractal
        # count). Deterministic order: highest count first, ties by
        # tied order. A "fresh stall" means the sequence ran this
        # round (rounds_run == r + 1) and produced zero new
        # fit-back-passing offspring; a sequence already done before
        # this round is not a fresh stall.
        ranked = sorted(racing,
                        key=lambda s: (-len(states[s]["working"]),
                                       tied_index[s]))
        if len(ranked) >= 2:
            if len(racing) == 2:
                # Exactly two racing: each is the other's rival --
                # when either stalls, that is THE rival stalling.
                stalled = [s for s in ranked
                           if new_this_round.get(s, 0) == 0
                           and states[s]["rounds_run"] == r + 1]
                if stalled:
                    first = sorted(stalled, key=lambda s: tied_index[s])[0]
                    first_stall_seq = " ".join(first)
                    stall_round = r + 1
                    stop_after_next = True
            else:
                rival = ranked[1]
                if (new_this_round.get(rival, 0) == 0
                        and states[rival]["rounds_run"] == r + 1):
                    first_stall_seq = " ".join(rival)
                    stall_round = r + 1
                    stop_after_next = True
        # If no racing sequence can grow further and no extra round
        # is scheduled, stop (nothing more can change).
        if not stop_after_next and all(states[s]["done"] for s in racing):
            break
    for seq, st in states.items():
        out[seq] = {"fitback": "PASS", "reason": st["reason"],
                    "fractal": len(st["working"]), "rounds": st["rounds_run"],
                    "scored": st["scored"],
                    "fitback_checked": st["fitback_checked"],
                    "attrition_stop_round": attrition_stop_round,
                    "first_stall_seq": first_stall_seq,
                    "stall_round": stall_round}
    return out


def _quality_key(efficiency, total, even, n_noop):
    """(efficiency, -total, even, -n_noop). Efficiency = repeats per
    move (float); total = bounty + avg_cost, least wins so negated;
    even = color evenness; n_noop = distinct no-op count. Efficiency
    and total are rounded to 6 decimals, as evenness is, so float
    noise creates no false winners. No length term: there is no
    length cap and no shortness bonus (Adrian, 2026-11-14, plus the
    Marketplace rig-up)."""
    return (round(float(efficiency), 6), -round(float(total), 6), even, -n_noop)


def _efficiency(repeats, seq):
    """Repeats per move (float). An empty pick scores 0.0."""
    return (float(repeats) / len(seq)) if seq else 0.0


def _rollout_margins(policy, stats):
    """Greedy algebra rollout plus STOP gaps at every step.

    gaps[t] is (best non-STOP logit - STOP logit). Positive means a
    move leads STOP; negative means STOP is already winning. The old
    win-minus-STOP margin is 0 whenever STOP is the argmax, which
    hides how far ahead it is. Returns (sequence, gaps).
    """
    from net_picks_move import MAX_LEN, STOP_IDX, VOCAB, state_features
    from inception_rate import YARDSTICK
    wrapped = _algebra_only(policy)
    partial = []
    gaps = {}
    for t in range(MAX_LEN):
        state = state_features(partial, YARDSTICK, stats, MAX_LEN)
        _, logits = policy._forward(np.asarray(state, dtype=float))
        logits = np.asarray(logits, dtype=float)
        nonstop = logits.copy()
        nonstop[STOP_IDX] = -np.inf
        gaps[t] = float(np.max(nonstop) - logits[STOP_IDX])
        action = int(wrapped.pick(state, None, greedy=True))
        if t == 0 and action == STOP_IDX:
            masked = logits.copy()
            masked[STOP_IDX] = -np.inf
            action = int(np.argmax(masked))
        if action == STOP_IDX:
            break
        partial.append(VOCAB[action])
    return tuple(partial), gaps


def _prefix_windows(gaps):
    """Finite and unbounded stop-windows along one rollout.

    gaps[t] is how far the best move leads STOP. The net emits length
    L iff a STOP bias lands in (gap_L, min(gap_1 .. gap_{L-1})],
    because that is the shift that makes STOP win at L and not
    earlier. Length 1 has no earlier gap, so its window is
    (gap_1, +inf) and has no midpoint.
    """
    from net_picks_move import MAX_LEN
    found = []
    for length in range(1, MAX_LEN):
        if length not in gaps:
            continue
        earlier = [gaps[t] for t in range(1, length)]
        lo = gaps[length]
        hi = min(earlier) if earlier else float("inf")
        # STOP wins at L only when the shift exceeds gap_L. A
        # negative gap means STOP already wins there with no shift.
        if not (lo < hi):
            continue
        found.append((length, lo, hi))
    return found


def _forced_prefix(policy, stats, n=3):
    """First n greedy moves with STOP masked. Used to read the
    move the net would take past an early stop."""
    from net_picks_move import MAX_LEN, STOP_IDX, VOCAB, state_features
    from inception_rate import YARDSTICK
    partial = []
    for _t in range(n):
        state = state_features(partial, YARDSTICK, stats, MAX_LEN)
        _, logits = policy._forward(np.asarray(state, dtype=float))
        logits = np.asarray(logits, dtype=float).copy()
        logits[STOP_IDX] = -np.inf
        partial.append(VOCAB[int(np.argmax(logits))])
    return tuple(partial)


def _legal_names(trees):
    """Move names that can start on at least one probe tree."""
    from net_picks_move import VOCAB
    from fastmoves import _actions_tuple, MOVE_REQ_MASK
    from moves import expand_sequence
    ok = set()
    for name in VOCAB:
        first = expand_sequence([name])[0]
        for tree in trees.values():
            req = MOVE_REQ_MASK.get(first, 0)
            if req and not (tree._mask & req):
                continue
            if _actions_tuple(tree, first):
                ok.add(name)
                break
    return ok


def _probe_trees(partial, probes):
    import random
    from fastmoves import apply_sequence_fast
    from run_design_b import PROBE_TEST_SEEDS
    from abc_tournament import GATE_PROBES
    out = {}
    for pname in GATE_PROBES:
        tr = apply_sequence_fast(
            probes[pname].equation, list(partial),
            random.Random(PROBE_TEST_SEEDS[pname]))
        out[pname] = tr["states"][-1]
    return out


def _masked_rollout(policy, stats, probes):
    """Greedy rollout with dead moves masked. STOP stays masked at
    step 0. Returns the move list the masked decoder emits."""
    from net_picks_move import MAX_LEN, STOP_IDX, VOCAB, state_features
    from inception_rate import YARDSTICK
    partial = []
    for t in range(MAX_LEN):
        state = np.asarray(
            state_features(partial, YARDSTICK, stats, MAX_LEN), dtype=float)
        _, logits = policy._forward(state)
        logits = np.asarray(logits, dtype=float).copy()
        ok = _legal_names(_probe_trees(partial, probes))
        for i, name in enumerate(VOCAB):
            if name not in ok:
                logits[i] = -1e9
        if t == 0:
            logits[STOP_IDX] = -1e9
        action = int(np.argmax(logits))
        if action == STOP_IDX:
            break
        partial.append(VOCAB[action])
    return partial


def _measure_prefix(policy, prefix, stats, probes):
    """Hidden state and legal gap after each move of a forced prefix.

    gap = best legal non-STOP logit minus the STOP logit, under the
    same mask the decoder uses. Returns (hs, gaps) for steps 1..L.
    """
    from net_picks_move import MAX_LEN, STOP_IDX, VOCAB, state_features
    from inception_rate import YARDSTICK
    hs, gaps = [], []
    for k in range(1, len(prefix) + 1):
        partial = list(prefix[:k])
        state = np.asarray(
            state_features(partial, YARDSTICK, stats, MAX_LEN), dtype=float)
        h, logits = policy._forward(state)
        logits = np.asarray(logits, dtype=float)
        ok = _legal_names(_probe_trees(partial, probes))
        masked = logits.copy()
        for i, name in enumerate(VOCAB):
            if name not in ok:
                masked[i] = -1e9
        masked[STOP_IDX] = -1e9
        best = int(np.argmax(masked))
        hs.append(np.asarray(h, dtype=float))
        gaps.append(float(logits[best] - logits[STOP_IDX]))
    return hs, gaps


def _measure_prefix_raw(policy, prefix, stats):
    """Hidden state and RAW gap after each move of a forced prefix.

    Change A (2026-11-14, Claude's diagnosis, verified): the gaps are
    against the best RAW non-STOP logit -- no legality mask. The old
    _measure_prefix measured gaps under the legality mask (best LEGAL
    move), but the guard requires the RAW algebra-only rollout to
    emit the prefix, and the raw rollout does not know about
    legality. So an illegal move could outscore STOP in the raw
    decode and the edit never verified (fresh net: raw == masked
    prefix only 14% of the time). The gap must be against the best
    raw non-STOP logit, which may be an illegal move. Returns
    (hs, gaps, bests) for steps 1..L, where bests[i] is the argmax
    non-STOP move name at the state after prefix[:i+1].
    """
    from net_picks_move import MAX_LEN, STOP_IDX, VOCAB, state_features
    from inception_rate import YARDSTICK
    hs, gaps, bests = [], [], []
    for k in range(1, len(prefix) + 1):
        partial = list(prefix[:k])
        state = np.asarray(
            state_features(partial, YARDSTICK, stats, MAX_LEN), dtype=float)
        h, logits = policy._forward(state)
        logits = np.asarray(logits, dtype=float)
        nonstop = logits.copy()
        nonstop[STOP_IDX] = -np.inf
        best = int(np.argmax(nonstop))
        hs.append(np.asarray(h, dtype=float))
        gaps.append(float(logits[best] - logits[STOP_IDX]))
        bests.append(VOCAB[best])
    return hs, gaps, bests


def _solve_stop_column(hs, gaps, eps):
    """Min-norm d on the STOP column, active-set version (Change B).

    Constrain ONLY the last step to be a win (d.h_L = gap_L + eps).
    The earlier steps are inequalities (d.h_k < gap_k, STOP stays
    below the best), not exact targets -- the old code forced STOP
    to sit exactly eps below the best at EVERY earlier step, which
    dragged STOP up at every step and inflated the norm (a norm-101
    case on the fresh net). After solving with only the last step
    constrained, check the earlier steps; if any is violated (STOP
    would win there and stop too early), add just that step as an
    equality (d.h_k = gap_k - eps) and re-solve. Repeat until all
    earlier steps satisfy the inequality or all steps are
    constrained. Closed form d = H^T (HH^T)^{-1} t on the
    constrained rows. Returns (d, target) or (None, None) if the
    Gram matrix is singular.
    """
    H = np.stack(hs)
    L = len(gaps)
    # Constrained rows as (row_index, target). Start with only the
    # last step (must win).
    constrained = [(L - 1, gaps[-1] + eps)]
    while True:
        idx = [i for i, _ in constrained]
        t = np.array([v for _, v in constrained], dtype=float)
        Hc = H[idx]
        G = Hc @ Hc.T
        try:
            d = Hc.T @ np.linalg.solve(G, t)
        except np.linalg.LinAlgError:
            return None, t
        # Check earlier steps as inequalities: need d.h_k < gaps[k]
        # (margin gaps[k] - d.h_k > 0, STOP below the best).
        violated = []
        for k in range(L - 1):
            if k in idx:
                continue
            if gaps[k] - float(H[k] @ d) <= 0:
                violated.append(k)
        if not violated:
            return d, t
        if len(constrained) >= L:
            return d, t
        # Add the most violated step (smallest margin) as an
        # equality and re-solve.
        worst = min(violated, key=lambda k: gaps[k] - float(H[k] @ d))
        constrained.append((worst, gaps[worst] - eps))
        constrained.sort()


def _column_copy(net, d):
    """Copy of net with W2[:, STOP] shifted by d."""
    from net_picks_move import STOP_IDX, MovePickerPolicy
    out = MovePickerPolicy(seed=0)
    out.params = {k: np.array(v, copy=True) for k, v in net.params.items()}
    out.params["W2"][:, STOP_IDX] = out.params["W2"][:, STOP_IDX] + d
    return out


def _shifted_copy(net, shift):
    """Copy of net with b2[STOP] raised by `shift` logits."""
    from net_picks_move import STOP_IDX, MovePickerPolicy
    out = MovePickerPolicy(seed=0)
    out.params = {k: np.array(v, copy=True) for k, v in net.params.items()}
    out.params["b2"][STOP_IDX] = out.params["b2"][STOP_IDX] + shift
    return out


def stage_arena(variants=16, trials=1, seed=11, scale=0.27,
                live_net=None, live_path=LIVE_NET_PATH,
                prefix_shift=False, min_len=1,
                stop_column=False, stop_eps=0.02, stop_cap_scale=1.0,
                salt_base=None):
    """Stage one is the live net. It spawns slightly changed copies
    of itself. Each copy runs several stage-one tournaments. The
    copy that produces the best mutation wins. It is written back
    only when it is the unique winner, passes the mutation-rate
    gate, beats the random floor on repeats, beats the live net on
    QUALITY, AND its pick passes the fit-back check (fourth
    condition). A race winner is held to the same fourth condition.

    MUTATION RATE AS A PASS (Adrian's call, 2026-11-13): repeats are
    a GATE, not the ranking. A variant is eligible only when ALL
    hold: (1) it passes the mutation-rate bar, repeat slope >= 0.50
    (repeats >= 50 at budget 100 -- _score_picker already zeroes
    below-bar picks; the explicit check makes the gate visible);
    (2) it beats the random floor on REPEATS (repeats > floor
    repeats -- better than random at reproducing); (3) it beats the
    live net on QUALITY (its quality key strictly greater than the
    live net's quality key -- this REPLACES the old repeat-based
    "above the live net", which was the ceiling trap: nothing can
    beat 99 repeats, but a compact pick CAN beat the bloated 99
    winner on quality); (4) it passes fit-back -- checked during
    the tournament, a PRE-champion filter (Adrian, 2026-11-15):
    a pick that fails fit-back can never be named champion, so
    the write-back is blocked before the champion is named; the
    fourth write-back condition below is a safety net. Ranking among
    eligible variants is by the QUALITY key (efficiency, -total,
    even, -n_noop), where efficiency is repeats per move, total is
    bounty + avg_cost from the arena's Marketplace (least total
    wins), even is the color evenness of the pick (1 = perfectly
    even mix, 0 = one color) and n_noop is the number of distinct
    no-op moves in the pick (a move that runs but never CHANGES the
    tree -- the Batch 5 no-op, Adrian's call 2026-11-13: the no-op
    moved from fit-back into the tournament). Most repeats per move
    first, then cheapest total, then most even color spread, then
    fewest no-ops. There is no length term: no length cap, no
    shortness bonus (Adrian, 2026-11-14). A pick with a no-op can
    still win outright if it is more efficient or cheaper -- the
    no-op is a ranking penalty, not a block. A tie on the full
    quality key (same efficiency AND same total AND same evenness
    AND same no-op count) goes to the race, as before.

    MARKETPLACE (Adrian, 2026-11-14): one fresh Marketplace per
    stage_arena call, so prices reset each run and there is no
    runaway inflation. Each pick's moves are recorded (usage up,
    price up 0.2/use from base 1.0) BEFORE its avg_cost is computed
    (the candidate's own usage counts, Engine A convention).
    Bounty is total_bounty_6 across the 8 gate probes. Total =
    bounty + avg_cost; profit = bounty - avg_cost. The market
    numbers are recorded on every variant row and on the live net
    and floor for reporting.

    After a winner passes fit-back, its pick is pruned by one move
    (macro_leave, Adrian's call 2026-11-13): the recorded pick
    becomes the pruned pick, recorded as "macro_prune". The weights
    written back are still the variant's weights -- the prune does
    NOT change the weights, so the live net's greedy pick (recomputed
    from its weights) may still be long. The pruned pick is NOT
    re-fit-backed.
    """
    from mutation import SEED_M0
    from inception_rate import N_SEQUENCES
    from net_picks_move import MovePickerPolicy, UniformMovePolicy
    from run_design_b import build_probes
    from layer1_repeat_round import color_evenness
    from fitback_pick import count_noops
    from abc_tournament import evaluate_candidate
    from marketplace import Marketplace

    # Mutation-rate bar (keep in sync with _score_picker and
    # layer1_repeat_round.py:35): slope >= 0.50, i.e. repeats >= 50
    # at budget 100.
    BAR = 0.50
    bar_min = BAR * N_SEQUENCES

    probes = build_probes()
    parent = tuple(SEED_M0)
    # One fresh Marketplace per arena call: prices reset each run,
    # so there is no runaway inflation (Adrian, 2026-11-14).
    market = Marketplace()

    def _market(seq, record=True):
        """Bounty / avg_cost / total / profit for a pick, via the
        arena's Marketplace. Records the pick's moves BEFORE pricing
        (the candidate's own usage counts, Engine A convention).
        Prefix/stop-column entries pass record=False: their moves
        were already recorded as part of the parent variant, and
        recording them again would double-count usage."""
        bounty = float(evaluate_candidate(seq, probes)["total_bounty_6"])
        if record:
            market.record(seq)
        avg_cost = market.avg_cost(seq)
        total = bounty + avg_cost
        return bounty, avg_cost, total, bounty - avg_cost

    live = live_net if live_net is not None else MovePickerPolicy(seed=seed)
    last, last_scores, last_seq = _stage_ones(live, parent, probes, trials, seed)
    floor, floor_scores, floor_seq = _stage_ones(
        UniformMovePolicy(), parent, probes, trials, seed + 100)
    # Color evenness of the floor / live picks (Adrian's call,
    # 2026-11-13): the third quality-key element. Rounded to 6
    # decimals, as pick_most_even does, so float noise creates no
    # false winners. The fourth quality-key element is -n_noop
    # (Adrian's call, 2026-11-13): the no-op count, via the shared
    # count_noops helper, so the arena and fit-back detect no-ops
    # the same way. Fewest no-ops wins an efficiency-total-evenness
    # tie. The first two elements are efficiency (repeats per move)
    # and -total (least total wins) from the Marketplace.
    floor_even = round(color_evenness(floor_seq)[0], 6)
    last_even = round(color_evenness(last_seq)[0], 6)
    last_noop = count_noops(last_seq, probes)
    # Market numbers for the live net and the floor, recorded in
    # that order so the comparison is consistent. The live net's
    # total feeds its quality key; the floor's is reporting only
    # (the floor is a repeats gate, not a ranking).
    last_bounty, last_avg_cost, last_total, last_profit = _market(last_seq)
    floor_bounty, floor_avg_cost, floor_total, floor_profit = _market(floor_seq)
    last_qkey = _quality_key(_efficiency(last, last_seq), last_total,
                             last_even, last_noop)
    rows = []
    variant_nets = {}
    # Fresh salts when the column edit is on: seed * 10000 + i, so
    # generations do not share directions. salt_base overrides.
    salt0 = (salt_base if salt_base is not None
             else (seed * 10000 if stop_column else seed + 1000))
    for i in range(variants):
        variant, delta = _nudge(live, salt0 + i, scale=scale)
        best, scores, seq = _stage_ones(
            variant, parent, probes, trials, seed + 200 + i * 10)
        variant_nets[i + 1] = variant
        # QUALITY key (Adrian's call, 2026-11-13, revised 2026-11-14
        # with the Marketplace rig-up): rank by efficiency (repeats
        # per move), then least total (bounty + avg_cost), then most
        # even color spread, then fewest no-ops. Repeats DO rank now,
        # but only per move -- a longer pick must earn its length. A
        # pick with a no-op can still win outright if it is more
        # efficient or cheaper.
        even = round(color_evenness(seq)[0], 6)
        n_noop = count_noops(seq, probes)
        bounty, avg_cost, total, profit = _market(seq)
        qkey = _quality_key(_efficiency(best, seq), total, even, n_noop)
        bar_pass = best >= bar_min
        above_floor = best > floor
        above_live = qkey > last_qkey
        # Pre-champion fit-back (Adrian, 2026-11-15): the
        # inception-sandbox variants are fit-backed during the
        # tournament, under the same condition as the prefix check
        # (bar + floor + live). A row that fails fit-back can never
        # be named champion -- the write-back is blocked before the
        # champion is named, not after. Rows that fail bar/floor/
        # live are never checked (already ineligible on those
        # grounds).
        fb = None
        if bar_pass and above_floor and above_live:
            verdict, reason, _rep = _fitback_check(list(seq), probes)
            fb = {"verdict": verdict, "reason": reason}
        rows.append({
            "variant": i + 1,
            "delta": delta,
            "best": best,
            "slope": round(best / float(N_SEQUENCES), 4),
            "bar_pass": bar_pass,
            "key": qkey,
            "qkey": qkey,
            "even": even,
            "n_noop": n_noop,
            "bounty": bounty,
            "avg_cost": round(avg_cost, 4),
            "total": round(total, 4),
            "profit": round(profit, 4),
            "fractal": None,
            "trials": scores,
            # Gate (1): pass the mutation-rate bar.
            # Gate (2): beat the random floor on REPEATS.
            # Gate (3): beat the live net on QUALITY (not repeats).
            "above_floor": above_floor,
            "above_live": above_live,
            "fitback": fb,
            "seq": seq,
        })
    # Prefix candidates (opt-in). For each variant, every length L
    # whose STOP window is non-empty is a candidate: the L-prefix of
    # that variant's greedy pick. A window is installable only when
    # it is finite, because the write-back is the midpoint of the
    # window — length 1 is (m_1, +inf) and has no midpoint, so it is
    # logged and cannot be written. Sandbox, fit-back, and the
    # quality key are the existing ones. min_len drops shorter
    # candidates before they can win (the length floor).
    prefix_log = []
    diag = []
    live_len3 = None
    if prefix_shift:
        from net_picks_move import base_stats_of
        from inception_rate import N_SEQUENCES as _N
        stats = base_stats_of(parent, probes)
        live_seq_now, live_gaps = _rollout_margins(live, stats)
        live_forced = list(_forced_prefix(live, stats, 3))
        live_fb = _fitback_check(live_forced, probes)
        live_len3 = {
            "seq": live_forced,
            "third": live_forced[2],
            "fitback": {"verdict": live_fb[0], "reason": live_fb[1]},
            "step1_gap": live_gaps.get(1),
            "greedy_len": len(live_seq_now),
        }
        for row in list(rows):
            policy = variant_nets[row["variant"]]
            full, gaps = _rollout_margins(policy, stats)
            forced = list(_forced_prefix(policy, stats, 3))
            fb3 = _fitback_check(forced, probes)
            diag.append({
                "variant": row["variant"],
                "step1_gap": gaps.get(1),
                "greedy_len": len(full),
                "greedy": list(full),
                "len3": forced,
                "third": forced[2],
                "len3_fitback": {"verdict": fb3[0], "reason": fb3[1]},
            })
            for length, lo, hi in _prefix_windows(gaps):
                finite = hi < float("inf")
                prefix = list(full[:length])
                even = round(color_evenness(prefix)[0], 6)
                shift = (0.5 * (lo + hi)) if finite else None
                entry = {
                    "variant": row["variant"],
                    "kind": "prefix",
                    "delta": row["delta"],
                    "seq": prefix,
                    "full_seq": list(full),
                    "window": [lo, None if not finite else hi],
                    "shift": None if shift is None else round(shift, 6),
                    "installable": finite,
                    "even": even,
                    "trials": None,
                }
                # Nothing shorter than the floor, and nothing that
                # cannot beat the live key even with zero no-ops,
                # is worth a sandbox. The optimistic bound uses the
                # best possible efficiency (all N_SEQUENCES repeats
                # over this length) and the cheapest possible total
                # (bounty >= 0, avg_cost >= base 1.0).
                optimistic = _quality_key(_N / float(length), 1.0, even, 0)
                if length < min_len or optimistic <= last_qkey:
                    entry.update(best=None, slope=None, bar_pass=False,
                                 n_noop=None, qkey=optimistic, key=optimistic,
                                 bounty=None, avg_cost=None, total=None,
                                 profit=None,
                                 above_floor=False, above_live=optimistic > last_qkey,
                                 fitback=None)
                    prefix_log.append(entry)
                    continue
                repeats, _ = _score_seq(prefix, probes)
                n_noop = count_noops(prefix, probes)
                # Prefix market numbers: bounty from a fresh evaluate,
                # avg_cost from current prices WITHOUT recording (the
                # parent variant's moves were already recorded).
                p_bounty, p_avg_cost, p_total, p_profit = _market(
                    prefix, record=False)
                qkey = _quality_key(_efficiency(repeats, prefix), p_total,
                                    even, n_noop)
                bar_pass = repeats >= bar_min
                above_floor = repeats > floor
                above_live = qkey > last_qkey
                fb = None
                if bar_pass and above_floor and above_live and finite:
                    verdict, reason, _rep = _fitback_check(prefix, probes)
                    fb = {"verdict": verdict, "reason": reason}
                entry.update(
                    best=repeats,
                    slope=round(repeats / float(_N), 4),
                    bar_pass=bar_pass,
                    n_noop=n_noop,
                    qkey=qkey,
                    key=qkey,
                    bounty=p_bounty,
                    avg_cost=round(p_avg_cost, 4),
                    total=round(p_total, 4),
                    profit=round(p_profit, 4),
                    above_floor=above_floor,
                    above_live=above_live,
                    fitback=fb,
                )
                # Uninstallable prefixes stay in the log only.
                if finite:
                    rows.append(entry)
                prefix_log.append(entry)
    # State-dependent STOP column (opt-in). For each variant, take
    # the masked rollout and try length 3 and 4 prefixes that clear
    # the gate, fit-back, and the clamped key. Instead of a flat
    # bias window, solve for the min-norm change d to W2[:, STOP]
    # that stops at exactly that length. Write back only when the
    # re-decode under the same mask emits exactly the prefix, and
    # only when |d| is within 0.27 of the column norm.
    stop_log = []
    column_nets = {}
    if stop_column:
        from net_picks_move import base_stats_of, STOP_IDX
        from inception_rate import N_SEQUENCES as _N
        stats = base_stats_of(parent, probes)
        for row in list(rows):
            policy = variant_nets[row["variant"]]
            # Change A: the prefix comes from the RAW algebra-only
            # greedy rollout, not the masked rollout. The solver and
            # the guard must compete against the same moves.
            full, _raw_gaps = _rollout_margins(policy, stats)
            full = list(full)
            for length in (3, 4):
                if len(full) < length:
                    continue
                prefix = list(full[:length])
                even = round(color_evenness(prefix)[0], 6)
                # Optimistic bound (as in the prefix path): best
                # possible efficiency and cheapest possible total.
                optimistic = _quality_key(_N / float(length), 1.0, even, 0)
                entry = {
                    "variant": row["variant"],
                    "kind": "stop_column",
                    "delta": row["delta"],
                    "seq": prefix,
                    "full_seq": list(full),
                    "even": even,
                    "installable": False,
                }
                if length < min_len or optimistic <= last_qkey:
                    entry.update(best=None, slope=None, bar_pass=False,
                                 n_noop=None, qkey=optimistic, key=optimistic,
                                 bounty=None, avg_cost=None, total=None,
                                 profit=None,
                                 above_floor=False, above_live=False,
                                 fitback=None, d_norm=None, capped=None)
                    stop_log.append(entry)
                    continue
                repeats, _ = _score_seq(prefix, probes)
                n_noop = count_noops(prefix, probes)
                # Market numbers without recording (parent variant's
                # moves were already recorded).
                p_bounty, p_avg_cost, p_total, p_profit = _market(
                    prefix, record=False)
                qkey = _quality_key(_efficiency(repeats, prefix), p_total,
                                    even, n_noop)
                bar_pass = repeats >= bar_min
                above_floor = repeats > floor
                above_live = qkey > last_qkey
                fb = None
                d_norm = None
                capped = None
                verified = False
                if bar_pass and above_floor and above_live:
                    verdict, reason, _rep = _fitback_check(prefix, probes)
                    fb = {"verdict": verdict, "reason": reason}
                    if verdict == "PASS":
                        # Change A: gaps against the best RAW non-STOP
                        # logit (no legality mask). Skip if the raw
                        # best at an earlier step is not the prefix
                        # move -- no STOP-column edit can fix that
                        # (the raw decode would emit a different move
                        # regardless of STOP).
                        hs, gaps, bests = _measure_prefix_raw(
                            policy, prefix, stats)
                        raw_ok = all(
                            bests[i] == prefix[i + 1]
                            for i in range(len(prefix) - 1))
                        if not raw_ok:
                            d = None
                        else:
                            d, _t = _solve_stop_column(hs, gaps, stop_eps)
                        if d is not None:
                            col = policy.params["W2"][:, STOP_IDX]
                            # CAP (2026-11-14, decoupled from the nudge
                            # scale): the edit re-aims the STOP column,
                            # so it is bounded by that column's own norm
                            # (stop_cap_scale, default 1.0). The old
                            # 0.27 factor was borrowed from the nudge
                            # scale, which perturbs the WHOLE net (all
                            # tensors), not one column — it rejected
                            # essentially every candidate (typical d
                            # norm 0.55-0.98 vs cap ~0.28). The real
                            # guard against a bad edit is the re-decode
                            # check below (masked AND raw must both emit
                            # exactly the prefix), not the cap.
                            cap = stop_cap_scale * float(np.linalg.norm(col))
                            d_norm = float(np.linalg.norm(d))
                            capped = d_norm <= cap
                            if capped:
                                edited = _column_copy(policy, d)
                                got = _masked_rollout(edited, stats, probes)
                                got_raw, _ = _rollout_margins(edited, stats)
                                verified = (list(got) == prefix
                                            and list(got_raw) == prefix)
                                if verified:
                                    # Keyed by (variant, seq), not
                                    # variant alone: one variant can
                                    # verify at both length 3 and 4,
                                    # and keying by variant alone let
                                    # the length-4 edit overwrite the
                                    # length-3 edit, so the winner got
                                    # the wrong net and emitted len 4.
                                    column_nets[(row["variant"],
                                                 tuple(prefix))] = edited
                                    entry["shift"] = d_norm
                entry.update(
                    best=repeats,
                    slope=round(repeats / float(_N), 4),
                    bar_pass=bar_pass,
                    n_noop=n_noop,
                    qkey=qkey,
                    key=qkey,
                    bounty=p_bounty,
                    avg_cost=round(p_avg_cost, 4),
                    total=round(p_total, 4),
                    profit=round(p_profit, 4),
                    above_floor=above_floor,
                    above_live=above_live,
                    fitback=fb,
                    d_norm=None if d_norm is None else round(d_norm, 4),
                    capped=capped,
                    installable=verified,
                )
                if verified:
                    rows.append(entry)
                stop_log.append(entry)
    # Eligibility: ALL of the gate must hold. Fit-back is a
    # PRE-champion filter (Adrian, 2026-11-15): every row must
    # already carry a fit-back PASS to enter, not just prefix /
    # stop_column rows. A row that fails fit-back can never be
    # named champion -- the write-back is blocked before the
    # champion is named, not after. Rows that failed bar/floor/
    # live were never fit-backed (already ineligible on those
    # grounds), so requiring a recorded PASS here only affects
    # rows that passed bar/floor/live. The fourth write-back
    # condition below stays as a safety net.
    # min_len is the length floor: a shorter pick cannot win.
    def _already_fit(r):
        fb = r.get("fitback")
        return bool(fb) and fb.get("verdict") == "PASS"

    eligible = [r for r in rows
                if r["bar_pass"] and r["above_floor"] and r["above_live"]
                and len(r["seq"]) >= min_len
                and r.get("installable", True)
                and _already_fit(r)]
    best_qkey = max((r["qkey"] for r in eligible), default=None)
    winners = [r for r in eligible if r["qkey"] == best_qkey]
    race = None
    fractal = None
    live_updated = False
    fitback = None
    macro_prune = None
    written_seq = None
    winner_even = None
    winner_n_noop = None
    shift_verified = None
    shift_applied = None
    if len(winners) == 1:
        # FOURTH condition (Muse, 2026-11-13, Adrian's call): the
        # winner's pick must fit back into the layer-1 flow, not
        # just repeat. A pick that fails fit-back is not written
        # back; the live net stays unchanged.
        fb_verdict, fb_reason, _fb_report = _fitback_check(
            winners[0]["seq"], probes)
        fitback = {"verdict": fb_verdict, "reason": fb_reason,
                   "seq": winners[0]["seq"]}
        winner_even = winners[0]["even"]
        winner_n_noop = winners[0]["n_noop"]
        if fb_verdict != "PASS":
            written = None
        elif winners[0].get("kind") == "prefix":
            # The shift is the whole shortening. macro_leave must not
            # run: it would record a cut the weights do not emit.
            # Write back only when the shifted net's greedy pick is
            # exactly this prefix.
            written = winners[0]["variant"]
            shift = winners[0]["shift"]
            shift_applied = shift
            win_net = _shifted_copy(variant_nets[written], shift)
            from net_picks_move import base_stats_of
            got, _margins = _rollout_margins(
                win_net, base_stats_of(parent, probes))
            if list(got) != list(winners[0]["seq"]):
                written = None
                written_seq = list(got)
                shift_verified = False
            else:
                written_seq = list(got)
                shift_verified = True
                macro_prune = None
                live.params = {k: v.copy() for k, v in win_net.params.items()}
                live._m = {k: np.zeros_like(v) for k, v in live.params.items()}
                live._v = {k: np.zeros_like(v) for k, v in live.params.items()}
                live._t = 0
                save_live_net(live, live_path)
                live_updated = True
        elif winners[0].get("kind") == "stop_column":
            # Column edit already verified: the masked re-decode
            # emits this prefix. macro_leave must not run.
            # Look up by (variant, seq): the edit that produced
            # THIS prefix, not whatever length verified last.
            written = winners[0]["variant"]
            shift_applied = winners[0].get("d_norm")
            win_net = column_nets.get(
                (written, tuple(winners[0]["seq"])))
            if win_net is None:
                written = None
                shift_verified = False
            else:
                written_seq = list(winners[0]["seq"])
                shift_verified = True
                macro_prune = None
                live.params = {k: v.copy() for k, v in win_net.params.items()}
                live._m = {k: np.zeros_like(v) for k, v in live.params.items()}
                live._v = {k: np.zeros_like(v) for k, v in live.params.items()}
                live._t = 0
                save_live_net(live, live_path)
                live_updated = True
        else:
            # Macro prune (Adrian's call, 2026-11-13): the winner's
            # pick is pruned by one move at write-back. The weights
            # written back are still the variant's weights; the prune
            # only shrinks the RECORDED pick (written_seq). "written"
            # stays the variant number, as before. The pruned pick is
            # NOT re-fit-backed.
            written_seq, macro_prune = _macro_prune(
                winners[0]["seq"], probes)
            # Unique winner: its weights BECOME the live net, and are saved
            # so the next run starts from them. (Muse, 2026-11-13, Adrian's
            # call.) Adam moments are reset -- they belonged to the old weights.
            written = winners[0]["variant"]
            win_net = variant_nets[written]
            live.params = {k: v.copy() for k, v in win_net.params.items()}
            live._m = {k: np.zeros_like(v) for k, v in live.params.items()}
            live._v = {k: np.zeros_like(v) for k, v in live.params.items()}
            live._t = 0
            save_live_net(live, live_path)
            live_updated = True
    elif winners:
        # TIE on the full quality key. First the FRACTAL race
        # (Adrian, 2026-11-14): best fractal wins. Each tied sequence
        # must fit back; among the ones that do, the one whose
        # offspring tree is biggest wins -- a race of attrition, not
        # speed and not a repeat count. Still tied on fractal count
        # (or none fit back) -> fall back to the checkpoint /
        # scorched-earth race, as before.
        tied = [tuple(r["seq"]) for r in winners]
        fractal = _fractal_race(tied, probes, seed=seed)
        for r in winners:
            r["fractal"] = fractal[tuple(r["seq"])]["fractal"]
        fitback_passers = [s for s in tied
                           if fractal[s]["fitback"] == "PASS"]
        race_winner = None
        if fitback_passers:
            best_fractal = max(fractal[s]["fractal"]
                               for s in fitback_passers)
            fractal_winners = [s for s in fitback_passers
                               if fractal[s]["fractal"] == best_fractal]
            if len(fractal_winners) == 1:
                race_winner = list(fractal_winners[0])
                race = {"path": "fractal",
                        "fractal": {" ".join(s): fractal[s]["fractal"]
                                    for s in tied},
                        "fitback": {" ".join(s): fractal[s]["fitback"]
                                    for s in tied},
                        "attrition_stop_round":
                            fractal[tied[0]]["attrition_stop_round"],
                        "first_stall_seq":
                            fractal[tied[0]]["first_stall_seq"],
                        "stall_round":
                            fractal[tied[0]]["stall_round"]}
        if race_winner is None:
            # Fall back to the checkpoint/scorched-earth race
            # (Muse, 2026-11-13, Adrian's call.) Same pattern as
            # live_commit in this file: race the tied best
            # sequences, write back the winner.
            from layer1_repeat_round import race_after_tie
            race_winner, race = race_after_tie(parent, tied, probes)
            if race is not None:
                race = dict(race)
                race["fractal"] = {" ".join(s): fractal[s]["fractal"]
                                   for s in tied}
                race["attrition_stop_round"] = \
                    fractal[tied[0]]["attrition_stop_round"]
                race["first_stall_seq"] = \
                    fractal[tied[0]]["first_stall_seq"]
                race["stall_round"] = fractal[tied[0]]["stall_round"]
        written = list(race_winner) if race_winner is not None else None
        # The race winner is held to the same fourth condition: a
        # race winner whose pick fails fit-back is not written either.
        if written is not None:
            fb_verdict, fb_reason, _fb_report = _fitback_check(
                written, probes)
            fitback = {"verdict": fb_verdict, "reason": fb_reason,
                       "seq": written}
            if fb_verdict != "PASS":
                written = None
            else:
                # Macro prune (Adrian's call, 2026-11-13): same as the
                # unique path. Here "written" IS the pick, so it
                # becomes the pruned pick directly. No weights move.
                written, macro_prune = _macro_prune(written, probes)
                written_seq = written
                winner_even = round(color_evenness(written)[0], 6)
                winner_n_noop = count_noops(written, probes)
        # The race names a sequence, not a net, so no weights move.
    else:
        written = None
    return {
        "floor": floor,
        "floor_trials": floor_scores,
        "floor_seq": floor_seq,
        "floor_even": floor_even,
        "last": last,
        "last_trials": last_scores,
        "last_seq": last_seq,
        "last_even": last_even,
        "last_noop": last_noop,
        "last_qkey": last_qkey,
        "last_bounty": last_bounty,
        "last_avg_cost": round(last_avg_cost, 4),
        "last_total": round(last_total, 4),
        "last_profit": round(last_profit, 4),
        "floor_bounty": floor_bounty,
        "floor_avg_cost": round(floor_avg_cost, 4),
        "floor_total": round(floor_total, 4),
        "floor_profit": round(floor_profit, 4),
        "market_snapshot": market.snapshot(),
        "bar_min": bar_min,
        "variants": rows,
        "written": written,
        "written_seq": written_seq,
        "winner_even": winner_even,
        "winner_n_noop": winner_n_noop,
        "macro_prune": macro_prune,
        "race": race,
        "fractal_race": ({" ".join(s): v for s, v in fractal.items()}
                         if fractal is not None else None),
        "tied_variants": [r["variant"] for r in winners] if len(winners) > 1 else None,
        "live_updated": live_updated,
        "fitback": fitback,
        "live_net_path": live_path,
        "prefix_shift": prefix_shift,
        "min_len": min_len,
        "stop_column": stop_column,
        "prefix_log": prefix_log,
        "stop_log": stop_log,
        "diag": diag,
        "live_len3": live_len3,
        "shift_applied": shift_applied,
        "shift_verified": shift_verified,
    }
