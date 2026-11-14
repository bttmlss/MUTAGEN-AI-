#!/usr/bin/env python3
"""Place chart: which moves did the work, and where.

A stamp counts only when both are true: that move changed the
equation, and the sequence it was in came back out of the machine.
A move that rode along, and a move that worked inside a sequence
that failed, get no mark.

The chart is per place. A move that did the work on one engine is
not a reason to use it on another. A place where nothing has done
the work yet has no recommendation. A tie is a tie, not a winner
picked by name.
"""


class PlaceChart:
    def __init__(self):
        self._n = 0
        self.stamps = {}
        self._through = {}   # (engine, layer) -> {move: count}
        self._seen = {}      # (engine, layer) -> {move: count} tried

    def stamp(self, move, engine, layer, round_no=0):
        """Mark a change at the moment it is made, before the machine."""
        self._n += 1
        eid = f"{engine}:{layer}:r{round_no}:e{self._n}"
        rec = {
            "id": eid,
            "move": move,
            "engine": engine,
            "layer": layer,
            "came_through": None,
            "did_work": None,
        }
        self.stamps[eid] = rec
        key = (engine, layer)
        tried = self._seen.setdefault(key, {})
        tried[move] = tried.get(move, 0) + 1
        return rec

    def through(self, eid, came_through, did_work):
        """Record both facts. The move counts only if it changed the
        equation and the sequence came back out."""
        rec = self.stamps[eid]
        if rec["came_through"] is not None:
            raise ValueError(f"already marked: {eid}")
        rec["came_through"] = bool(came_through)
        rec["did_work"] = bool(did_work)
        if not (came_through and did_work):
            return rec
        key = (rec["engine"], rec["layer"])
        bag = self._through.setdefault(key, {})
        bag[rec["move"]] = bag.get(rec["move"], 0) + 1
        return rec

    def distribution(self, engine, layer):
        """Shares of the moves that did the work at this place.
        Empty if none did. Shares sum to 1."""
        bag = self._through.get((engine, layer), {})
        total = sum(bag.values())
        if total == 0:
            return {}
        return {move: count / total for move, count in bag.items()}

    def chart(self, engine, layer):
        """The distribution the net is handed: move and share,
        highest share first. Only this place."""
        dist = self.distribution(engine, layer)
        rows = [{"move": move, "share": share} for move, share in dist.items()]
        rows.sort(key=lambda r: (-r["share"], r["move"]))
        return rows

    def leaders(self, engine, layer):
        """Every move tied for the top share at this place."""
        rows = self.chart(engine, layer)
        if not rows:
            return []
        top = rows[0]["share"]
        return [r["move"] for r in rows if r["share"] == top]

    def recommend(self, engine, layer):
        """The move that works here, or None. None when nothing has
        done the work, and None on a tie. Never a move that only
        worked somewhere else."""
        leaders = self.leaders(engine, layer)
        if len(leaders) == 1:
            return leaders[0]
        return None

    def global_winner(self):
        """The move that did the work most often, ignoring place.
        This is the tally the chart is not allowed to use. None on a tie."""
        totals = {}
        for bag in self._through.values():
            for move, count in bag.items():
                totals[move] = totals.get(move, 0) + count
        if not totals:
            return None
        best = max(totals.values())
        names = [m for m, n in totals.items() if n == best]
        if len(names) != 1:
            return None
        return names[0]
