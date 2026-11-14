#!/usr/bin/env python3
"""pf_lab: shared helpers for the 2026-11-10 Mutagen main-issues work.
NEW FILE. Imports the existing price-features cycle unchanged; adds
(a) a many-seed collector of math/code tournaments with full candidate
detail, (b) small oracle-rule utilities used by the diagnosis scripts.
"""
import sys, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np
from cross_domain_pricefeat import (PriceFeatCrossDomainPolicy,
                                    run_cross_domain_pricefeat_cycle,
                                    extended_features)
from run_design_b import build_probes

_PROBES = None
def probes():
    global _PROBES
    if _PROBES is None:
        _PROBES = build_probes()
    return _PROBES

def run_pooled(data_seeds, rounds=4, pol_seeds=(11, 22), policy_cls=PriceFeatCrossDomainPolicy,
               cycle=run_cross_domain_pricefeat_cycle, train=True, train_domains=None,
               policies=None, **cyc_kw):
    """Pooled protocol of run_cross_domain_pricefeat._run_pooled with
    selectable policy-init seeds. Policies persist across data seeds
    (same as the shipped runner). Returns (records, (pm, pM))."""
    if policies is None:
        pm = policy_cls(seed=pol_seeds[0]); pM = policy_cls(seed=pol_seeds[1])
    else:
        pm, pM = policies
    recs = []
    for s in data_seeds:
        recs += cycle(pm, pM, probes(), random.Random(s), random.Random(s),
                      rounds=rounds, label="lab", clean="C1", family="mixed",
                      seed=s, train=train, train_domains=train_domains, **cyc_kw)
    return recs, (pm, pM)

def acc(recs, domain, which):
    """which: 'micro','macro' -> combined accuracy over tournaments with an eligible winner."""
    xs = [r[which]['accuracy'] for r in recs if r['domain'] == domain and r.get(which)
          and r[which]['accuracy'] is not None]
    return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)
