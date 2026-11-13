#!/usr/bin/env python3
"""Restart progress record: bounty as a COUNT ONLY, and the ledger
as a progress record (counts over cycles / trajectory), NOT a
verdict.

SCOPE CHANGE (authorized 2026-11-03, Adrian tapped "Simplify it"):
the separate rivalry system was DROPPED entirely -- no twin
lineages, no rivalry ledger verdict, no got-beat burns, no fines
ladder, no interest. Competition lives where the sketch puts it:
B-Doctor survival selection + macro champion re-competition
("which one wins again"). This file therefore contains NO money,
NO fines, NO got-beat, and NO verdict logic. Anything that looked
like rivalry machinery was removed, not kept "just in case".

BOUNTY (simplified): bounty = the COUNT of complex transformations
(of the mutation function) that move forward and don't kill the
model. See detectors.py for "complex" (changing steps >= 3,
distinct types >= 2, final != initial) and for forward/alive.
A transformation either counts (1) or it doesn't (0); there is no
dollar amount, no fine, and no balance to win on.

The ProgressRecord only accumulates counts and entries so the
trajectory can be read back: how many qualifying transformations
each stage produced, which variants earned them, and how the counts
evolve across cycles. Duplicate protection is kept as record
integrity (a resumed run can never double-count the same variant
in the same stage), not as a verdict mechanism.
"""


class ProgressRecord:
    """Counts over cycles. count() refuses a duplicate (stage, kind,
    key) so a resumed run can never double-count."""

    def __init__(self):
        self.counts = {}
        self.entries = []
        self._keys = set()

    def count(self, stage, kind, detail="", key=None):
        entry_key = (stage, kind, key)
        if entry_key in self._keys:
            raise ValueError(f"duplicate progress entry {entry_key!r}")
        self._keys.add(entry_key)
        self.entries.append({"stage": stage, "kind": kind, "key": key,
                             "detail": detail})
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return self.counts[kind]

    def total_bounty(self):
        """Total count of qualifying (complex + forward + alive)
        transformations recorded."""
        return self.counts.get("bounty", 0)

    def to_json(self):
        return {"counts": dict(self.counts), "entries": self.entries,
                "keys": [list(k) for k in self._keys]}

    @classmethod
    def from_json(cls, doc):
        rec = cls()
        rec.counts = dict(doc["counts"])
        rec.entries = list(doc["entries"])
        rec._keys = set(tuple(k) for k in doc.get("keys", []))
        return rec
