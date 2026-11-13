#!/usr/bin/env python3
"""pf_protocol: the shipped cross-domain protocol (pooled / math-only ->
code zero-shot / code-only -> math zero-shot), parameterised so the
policy-init seeds, data seeds, policy class and cycle function can be
swapped. NEW FILE. With policy init seeds (11, 22), data seeds (11, 22),
4 rounds, PriceFeatCrossDomainPolicy and the shipped cycle, it
reproduces run_cross_domain_pricefeat.py exactly (checked in the test).
"""
import sys, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from run_cross_domain_net import _serialize_record, _summarize
from run_design_b import build_probes

_PROBES = None
def _probes():
    global _PROBES
    if _PROBES is None:
        _PROBES = build_probes()
    return _PROBES


def _ser(recs, ser=_serialize_record):
    return [ser(r) for r in recs]


def run_protocol(policy_factory, cycle_fn, pol_seeds=(11, 22), data_seeds=(11, 22),
                 rounds=4, ser=_serialize_record, **cyc_kw):
    """policy_factory(seed) -> policy. cycle_fn has the signature of
    run_cross_domain_pricefeat_cycle. Returns dict with 'pooled',
    'math_only' {trained, zero_shot}, 'code_only' {trained, zero_shot}
    summaries (same _summarize shape as the shipped runner) plus raw
    record lists under 'records'."""
    probes = _probes()

    def cyc(pm, pM, s, train, train_domains=None):
        return cycle_fn(pm, pM, probes, random.Random(s), random.Random(s),
                        rounds=rounds, label="proto", clean="C1", family="mixed",
                        seed=s, train=train, train_domains=train_domains, **cyc_kw)

    # pooled
    pm, pM = policy_factory(pol_seeds[0]), policy_factory(pol_seeds[1])
    pooled = []
    for s in data_seeds:
        pooled += cyc(pm, pM, s, True)
    out = {"pooled": _summarize(_ser(pooled, ser)), "records": {"pooled": pooled}}

    def transfer(train_domains):
        pm, pM = policy_factory(pol_seeds[0]), policy_factory(pol_seeds[1])
        tr, zs = [], []
        for s in data_seeds:
            recs = cyc(pm, pM, s, True, train_domains)
            tr += [r for r in recs if r["domain"] in train_domains]
            recz = cyc(pm, pM, s, False)
            zs += [r for r in recz if r["domain"] not in train_domains]
        return {"trained": _summarize(_ser(tr, ser)), "zero_shot": _summarize(_ser(zs, ser)),
                "records": {"trained": tr, "zero_shot": zs}}

    mo = transfer({"math"}); co = transfer({"code"})
    out["math_only"] = {"trained": mo["trained"], "zero_shot": mo["zero_shot"]}
    out["code_only"] = {"trained": co["trained"], "zero_shot": co["zero_shot"]}
    out["records"]["math_only"] = mo["records"]; out["records"]["code_only"] = co["records"]
    return out


def headline(res):
    """The numbers the prompt tracks, in one flat dict."""
    p = res["pooled"]; mo = res["math_only"]["zero_shot"]; co = res["code_only"]["zero_shot"]
    g = lambda d, *k: _get(d, *k)
    return {
        "pooled_overall": p["pooled"]["accuracy"],
        "pooled_math": p["math"]["accuracy"], "pooled_code": p["code"]["accuracy"],
        "pooled_math_micro": p["math"]["micro_accuracy"], "pooled_math_macro": p["math"]["macro_accuracy"],
        "pooled_code_micro": p["code"]["micro_accuracy"], "pooled_code_macro": p["code"]["macro_accuracy"],
        "zs_math": co["math"]["accuracy"], "zs_code": mo["code"]["accuracy"],
        "zs_math_micro": co["math"]["micro_accuracy"], "zs_math_macro": co["math"]["macro_accuracy"],
        "zs_code_micro": mo["code"]["micro_accuracy"], "zs_code_macro": mo["code"]["macro_accuracy"],
        "n_pooled": p["pooled"]["n"],
    }

def _get(d, *k):
    for x in k:
        d = d[x]
    return d
