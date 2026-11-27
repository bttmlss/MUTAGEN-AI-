#!/usr/bin/env python3
"""macro_bank: mint, verify and bank dense combo moves (macros).

DEFINITIONS (stated here for the user to judge; yardstick files untouched)

  macro          an item in moves.MACROS (a named tuple of singles).
  FIRES          a macro item fires on a probe when ALL of its singles
                 execute in that trace and each one changes the equation.
  DENSE combo    a candidate combo whose application on a probe executes
                 every single, each step changes the equation, and EVERY
                 step reaches a form not already visited in that trace
                 (no undo/cycle steps). Padding moves (ADD_CANCEL,
                 SPLIT_COEFF) may be at most 1 per 3 singles, and the combo
                 needs >= 2 distinct move types, so junk-padding cannot
                 pass for punch.
  PUNCH          len(combo) x fire_rate, where fire_rate = share of
                 (probe, seed) applications that are DENSE, pass the
                 forward+alive yardstick and never kill. Any kill -> 0.
  BANK           the best verified combos, installed into moves.MACROS
                 in place, so macro_insert, the fast path and
                 expand_sequence all see them; variants can then use a
                 banked combo as ONE item.
"""
import random
from detectors import assess_trace
from fastmoves import apply_sequence_fast
from moves import MACROS, NEW_MOVES, expand_sequence

PADDING = ("ADD_CANCEL", "SPLIT_COEFF")
MAX_COMBO = 14
MIN_COMBO = 3

# New-move fire-rate floor (2026-11-05 "reward valid sequences" fix).
# A combo containing a Batch 2/3 single only has a site on 1 of 7 gate
# probes (SYNTH4), so it can never reach BANK_MIN_FIRE (0.5). Such a
# combo only needs to fire densely on >=1 gate probe. DEFAULT_MIN_FIRE
# mirrors run_macro_bank.BANK_MIN_FIRE (the source of truth); it is
# duplicated here, not imported, to avoid a circular import
# (run_macro_bank imports macro_bank).
DEFAULT_MIN_FIRE = 0.5
NEW_MOVE_MIN_FIRE = 1 / 7


def has_new_move(combo):
    """True if the combo's EXPANDED singles contain a Batch 2/3 single.
    Macros are expanded, so a combo containing MACRO7 counts because
    its expansion contains POW_PRODUCT."""
    return any(m in NEW_MOVES for m in expand_sequence(list(combo)))


def min_fire_for(combo):
    """Applicable dense-fire threshold for this combo: 1/7 if it
    contains a new move, else BANK_MIN_FIRE (0.5)."""
    return NEW_MOVE_MIN_FIRE if has_new_move(combo) else DEFAULT_MIN_FIRE


def macro_fires(trace, seq):
    """Number of macro items of `seq` that fully fired in `trace`
    (needs a trace made with track_idx=True)."""
    n = 0
    for idx, item in enumerate(seq):
        if item in MACROS:
            st = [s for s in trace["steps"] if s.get("idx") == idx]
            if len(st) == len(MACROS[item]) and all(s["changed"] for s in st):
                n += 1
    return n


def fired_prefix(trace):
    """Leading run of executed steps that each changed the equation."""
    n = 0
    for s in trace["steps"]:
        if not s["changed"]:
            break
        n += 1
    return n


def combo_ok_shape(combo):
    if not (MIN_COMBO <= len(combo) <= MAX_COMBO):
        return False
    if len(set(combo)) < 2:
        return False
    return sum(1 for m in combo if m in PADDING) <= len(combo) // 3


_VERIFY_CACHE = {}
_NOCACHE = bool(__import__("os").environ.get("MUTAGEN_NOCACHE"))


def verify_combo(combo, probes, seeds=5, base_seed=880000):
    """Cached wrapper (2026-11-07 speed pass); pure in (combo, what each item
    expands to now, probe equations, seeds, base_seed). Returns a copy."""
    if _NOCACHE:
        return _verify_combo_uncached(combo, probes, seeds, base_seed)
    combo = tuple(combo)
    key = (combo, tuple(tuple(MACROS[i]) if i in MACROS else None for i in combo),
           tuple((n, c.equation) for n, c in sorted(probes.items())), seeds, base_seed)
    v = _VERIFY_CACHE.get(key)
    if v is None:
        if len(_VERIFY_CACHE) > 100000:
            _VERIFY_CACHE.clear()
        v = _VERIFY_CACHE[key] = _verify_combo_uncached(combo, probes, seeds, base_seed)
    return dict(v)


def _verify_combo_uncached(combo, probes, seeds=5, base_seed=880000):
    """probes: {label: Clone}. Returns dict(fire_rate, kills, punch,
    min_fire). min_fire is the applicable dense-fire threshold for
    this combo: 1/7 if it contains a Batch 2/3 single (new-move
    exception), else BANK_MIN_FIRE (0.5)."""
    combo = tuple(combo)
    total = fires = kills = 0
    for pi, (_, clone) in enumerate(sorted(probes.items())):
        for k in range(seeds):
            tr = apply_sequence_fast(clone.equation, list(combo),
                                     random.Random(base_seed + 1000 * pi + k),
                                     hard_stop=True, render_states=False)
            a = assess_trace(tr, list(combo))
            total += 1
            if a["kill"]:
                kills += 1
                continue
            dense = (not tr["stopped"] and len(tr["steps"]) == len(combo)
                     and all(s["changed"] for s in tr["steps"])
                     and len(set(tr["states"])) == len(combo) + 1)
            if dense and a["pass"]:
                fires += 1
    fr = fires / max(1, total)
    return {"fire_rate": fr, "kills": kills,
            "punch": 0.0 if kills else len(combo) * fr,
            "min_fire": min_fire_for(combo)}


class MacroBank:
    def __init__(self, cap=8, prefix="BANK"):
        self.cap, self.prefix = cap, prefix
        self.entries = {}      # name -> dict(combo, punch, fire_rate, born)
        self._n = 0
        self._all = set()      # every name this bank ever put into MACROS

    def combos(self):
        return {e["combo"] for e in self.entries.values()}

    def known(self, combo):
        return tuple(combo) in self.combos() or tuple(combo) in {tuple(v) for v in MACROS.values()}

    def add(self, combo, punch, fire_rate, born):
        combo = tuple(combo)
        if self.known(combo):
            return None
        if len(self.entries) >= self.cap:
            worst = min(self.entries, key=lambda n: self.entries[n]["punch"])
            if self.entries[worst]["punch"] >= punch:
                return None
            self._remove(worst)
        self._n += 1
        name = f"{self.prefix}{self._n}"
        self.entries[name] = {"combo": combo, "punch": punch, "fire_rate": fire_rate, "born": born}
        MACROS[name] = combo
        self._all.add(name)
        return name

    def _remove(self, name):
        # Eviction only: drop from the live bank (so propose() stops
        # offering it), but KEEP the definition in MACROS — existing
        # sequences (e.g. the champion/base) may still reference it,
        # and expand_sequence needs it to evaluate them. uninstall()
        # does the MACROS cleanup at the end of the run.
        self.entries.pop(name, None)

    def uninstall(self):
        for n in list(self._all):
            MACROS.pop(n, None)
        self.entries.clear()
        self._all.clear()

    def snapshot(self):
        return {n: {"combo": list(e["combo"]), "punch": round(e["punch"], 2),
                    "fire_rate": round(e["fire_rate"], 2), "born": e["born"]}
                for n, e in self.entries.items()}


def mint(candidates, probes, bank, born, take=2, shortlist=6, min_fire=0.8):
    """candidates: iterable of combo tuples (already firing everywhere in
    their parent trace). Verify the longest shortlist, bank the best
    `take` that are dense, reliable (fire_rate >= min_fire) and kill-free."""
    seen, pool = set(), []
    for c in candidates:
        c = tuple(c)
        if c in seen or bank.known(c) or not combo_ok_shape(c):
            continue
        seen.add(c)
        pool.append(c)
    pool.sort(key=lambda c: (-len(c), c))
    scored = []
    for c in pool[:shortlist]:
        v = verify_combo(c, probes)
        if v["kills"] == 0 and v["fire_rate"] >= v["min_fire"]:
            scored.append((v["punch"], c, v))
    scored.sort(key=lambda t: (-t[0], t[1]))
    added = []
    for punch, c, v in scored[:take]:
        name = bank.add(c, punch, v["fire_rate"], born)
        if name:
            added.append(name)
    return added
