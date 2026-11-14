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
    The net's score is its best mutation."""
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


def stage_arena(variants=16, trials=3, seed=11, scale=0.27,
                live_net=None, live_path=LIVE_NET_PATH):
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
    winner on quality); (4) it passes fit-back. Ranking among
    eligible variants is by the QUALITY key (-len(seq), even,
    -n_noop), where even is the color evenness of the pick (1 =
    perfectly even mix, 0 = one color) and n_noop is the number of
    distinct no-op moves in the pick (a move that runs but never
    CHANGES the tree -- the Batch 5 no-op, Adrian's call
    2026-11-13: the no-op moved from fit-back into the tournament).
    Shortest pick first, then most even color spread, then fewest
    no-ops. REPEATS DO NOT APPEAR IN THE RANKING KEY AT ALL -- a
    2-move 60-repeat pick beats a 5-move 99-repeat pick outright.
    A pick with a no-op can still win outright if it is shorter or
    more even -- the no-op is a ranking penalty, not a block. A tie
    on the full quality key (same length AND same evenness AND same
    no-op count) goes to the race, as before.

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

    # Mutation-rate bar (keep in sync with _score_picker and
    # layer1_repeat_round.py:35): slope >= 0.50, i.e. repeats >= 50
    # at budget 100.
    BAR = 0.50
    bar_min = BAR * N_SEQUENCES

    probes = build_probes()
    parent = tuple(SEED_M0)
    live = live_net if live_net is not None else MovePickerPolicy(seed=seed)
    last, last_scores, last_seq = _stage_ones(live, parent, probes, trials, seed)
    floor, floor_scores, floor_seq = _stage_ones(
        UniformMovePolicy(), parent, probes, trials, seed + 100)
    # Color evenness of the floor / live picks (Adrian's call,
    # 2026-11-13): the second quality-key element. Rounded to 6
    # decimals, as pick_most_even does, so float noise creates no
    # false winners. The third quality-key element is -n_noop
    # (Adrian's call, 2026-11-13): the no-op count, via the shared
    # count_noops helper, so the arena and fit-back detect no-ops
    # the same way. Fewest no-ops wins a length-and-evenness tie.
    floor_even = round(color_evenness(floor_seq)[0], 6)
    last_even = round(color_evenness(last_seq)[0], 6)
    last_noop = count_noops(last_seq, probes)
    last_qkey = (-len(last_seq), last_even, -last_noop)
    rows = []
    variant_nets = {}
    for i in range(variants):
        variant, delta = _nudge(live, seed + 1000 + i, scale=scale)
        best, scores, seq = _stage_ones(
            variant, parent, probes, trials, seed + 200 + i * 10)
        variant_nets[i + 1] = variant
        # QUALITY key (Adrian's call, 2026-11-13): rank by quality
        # only -- shortest pick first, then most even color spread,
        # then fewest no-ops. Repeats do NOT rank; they gate (bar +
        # floor, below). A pick with a no-op can still win outright
        # if it is shorter or more even.
        even = round(color_evenness(seq)[0], 6)
        n_noop = count_noops(seq, probes)
        qkey = (-len(seq), even, -n_noop)
        rows.append({
            "variant": i + 1,
            "delta": delta,
            "best": best,
            "slope": round(best / float(N_SEQUENCES), 4),
            "bar_pass": best >= bar_min,
            "key": qkey,
            "qkey": qkey,
            "even": even,
            "n_noop": n_noop,
            "trials": scores,
            # Gate (1): pass the mutation-rate bar.
            # Gate (2): beat the random floor on REPEATS.
            # Gate (3): beat the live net on QUALITY (not repeats).
            "above_floor": best > floor,
            "above_live": qkey > last_qkey,
            "seq": seq,
        })
    # Eligibility: ALL of the gate must hold (fit-back, the fourth
    # condition, is checked on the winner below, as before).
    eligible = [r for r in rows
                if r["bar_pass"] and r["above_floor"] and r["above_live"]]
    best_qkey = max((r["qkey"] for r in eligible), default=None)
    winners = [r for r in eligible if r["qkey"] == best_qkey]
    race = None
    live_updated = False
    fitback = None
    macro_prune = None
    written_seq = None
    winner_even = None
    winner_n_noop = None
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
        # TIE: race checkpoint vs scorched earth instead of giving up.
        # (Muse, 2026-11-13, Adrian's call.) Same pattern as live_commit
        # in this file: race the tied best sequences, write back the winner.
        from layer1_repeat_round import race_after_tie
        tied = [tuple(r["seq"]) for r in winners]
        race_winner, race = race_after_tie(parent, tied, probes)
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
        "bar_min": bar_min,
        "variants": rows,
        "written": written,
        "written_seq": written_seq,
        "winner_even": winner_even,
        "winner_n_noop": winner_n_noop,
        "macro_prune": macro_prune,
        "race": race,
        "tied_variants": [r["variant"] for r in winners] if len(winners) > 1 else None,
        "live_updated": live_updated,
        "fitback": fitback,
        "live_net_path": live_path,
    }
