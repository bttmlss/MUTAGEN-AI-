#!/usr/bin/env python3
"""test_attention: unit tests for the market-attention router
(attention_router.py) — attention as sparring, paying attention to
the market (Adrian's call, 2026-11-05).

Firing facts used here (verified by enumeration on the gate probes):
- MACRO2, MACRO3, MACRO5 fire on SYNTH, SYNTH2, SYNTH3, SYNTH4, E0, E1;
  MACRO2 and MACRO3 also fire on E2 (MACRO5 does not).
- MACRO7 and MACRO8 fire ONLY on SYNTH4.
- MACRO10 and MACRO11 fire on NO gate probe.
- MACRO12 fires on E0; MACRO4 fires on E0, E1, E2; MACRO6 on E0, E2;
  MACRO9 on E0, E2.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from attention_router import attention_scores, pick_winner
from macro_bank import MacroBank
from run_crunch import STOCK_MACROS
from run_macro_bank import build_probes, PROBE_ORDER

res = []
def check(n, ok, d=""):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + n + (": " + d if d else ""), flush=True)

probes = build_probes()

# 1. Router attends to the CHEAPEST firing macro on a probe.
# MACRO2, MACRO3, MACRO5 all fire on SYNTH/SYNTH2/SYNTH3/SYNTH4/E0/E1;
# MACRO2 and MACRO3 also on E2. Make MACRO3 cheapest -> it takes all 7.
scores, attended = attention_scores(
    ["MACRO2", "MACRO3", "MACRO5"],
    {"MACRO2": 5.0, "MACRO3": 1.0, "MACRO5": 3.0}, probes)
check("cheapest_firing_macro_gets_attention",
      scores == {"MACRO2": 0, "MACRO3": 7, "MACRO5": 0},
      f"scores={scores}")
check("cheapest_firing_macro_attends_every_probe",
      all(attended[p] == "MACRO3" for p in PROBE_ORDER),
      f"attended={attended}")

# 2. A macro that fires on a probe NO other candidate fires on gets
# attention even if it is expensive (coverage is valuable).
# MACRO7 fires on SYNTH4; MACRO10 fires nowhere. Price MACRO7 at 99.
scores2, attended2 = attention_scores(
    ["MACRO7", "MACRO10"], {"MACRO7": 99.0, "MACRO10": 1.0}, probes)
check("sole_firing_macro_gets_attention_even_if_expensive",
      scores2 == {"MACRO7": 1, "MACRO10": 0} and attended2["SYNTH4"] == "MACRO7",
      f"scores={scores2} attended[SYNTH4]={attended2['SYNTH4']}")

# 3. A macro that never fires cheapest on any probe gets score 0.
check("never_cheapest_fires_gets_zero",
      scores["MACRO2"] == 0 and scores["MACRO5"] == 0 and scores2["MACRO10"] == 0,
      f"MACRO2={scores['MACRO2']} MACRO5={scores['MACRO5']} MACRO10={scores2['MACRO10']}")

# 4. pick_winner: highest attention; ties by lowest total; all-zero
# falls back to lowest total.
check("pick_winner_highest_attention",
      pick_winner({"A": 3, "B": 5, "C": 5}, {"A": 10.0, "B": 8.0, "C": 4.0}) == "C",
      "tie at 5 broken by lowest total -> C (4.0)")
check("pick_winner_all_zero_falls_back_to_lowest_total",
      pick_winner({"A": 0, "B": 0, "C": 0}, {"A": 10.0, "B": 8.0, "C": 4.0}) == "C",
      "all-zero -> lowest total -> C (4.0)")
check("pick_winner_empty_returns_none", pick_winner({}, {}) is None)
check("pick_winner_single_candidate",
      pick_winner({"A": 2}, {"A": 9.0}) == "A")

# 5. A probe where no candidate fires allocates no attention (no crash).
scores5, attended5 = attention_scores(
    ["MACRO10", "MACRO11"], {"MACRO10": 1.0, "MACRO11": 1.0}, probes)
check("no_firing_candidate_allocates_no_attention",
      scores5 == {"MACRO10": 0, "MACRO11": 0}
      and all(attended5[p] is None for p in PROBE_ORDER),
      f"scores={scores5} attended={attended5}")

# 6. Deterministic: same inputs -> same outputs.
prices6 = {n: 1.0 for n in STOCK_MACROS}
s6a, a6a = attention_scores(list(STOCK_MACROS), prices6, probes)
s6b, a6b = attention_scores(list(STOCK_MACROS), prices6, probes)
check("attention_scores_deterministic", s6a == s6b and a6a == a6b,
      f"scores={s6a}")

# 7. End-to-end on the real gate probes: stock macros + a banked macro.
bank = MacroBank(cap=8, prefix="CRUNCH")
try:
    banked = bank.add(("EXPAND_POW", "DISTRIBUTE", "COLLECT"), 3.0, 1.0, 1)
    assert banked is not None, "bank.add failed"
    cands7 = list(STOCK_MACROS) + [banked]
    prices7 = {n: 1.0 for n in cands7}
    scores7, attended7 = attention_scores(cands7, prices7, probes)
    totals7 = {n: 3.5 + prices7[n] for n in cands7}
    winner7 = pick_winner(scores7, totals7)
    check("end_to_end_stock_plus_banked_returns_scores_and_winner",
          set(scores7) == set(cands7) and set(attended7) == set(PROBE_ORDER)
          and winner7 in cands7 and sum(scores7.values()) == 7,
          f"winner={winner7} sum(scores)={sum(scores7.values())} "
          f"attended={attended7}")
finally:
    bank.uninstall()

# 8. Worked example (realistic price spread): the workhorse MACRO2 is
# expensive from heavy use, rarely-used macros are cheap. Expected:
# SYNTH/SYNTH2/SYNTH3 -> MACRO5 (3.0, cheapest of MACRO2/3/5);
# SYNTH4 -> MACRO7 (1.0, cheapest of MACRO2/3/5/7/8);
# E0 -> MACRO12 (1.0, tie with MACRO6/MACRO9, lowest name);
# E1 -> MACRO4 (2.0); E2 -> MACRO6 (1.0, tie with MACRO9, lowest name).
# Winner MACRO5 (score 3).
prices8 = {"MACRO2": 5.0, "MACRO3": 4.0, "MACRO4": 2.0, "MACRO5": 3.0,
           "MACRO6": 1.0, "MACRO7": 1.0, "MACRO8": 1.0, "MACRO9": 1.0,
           "MACRO10": 1.0, "MACRO11": 1.0, "MACRO12": 1.0}
scores8, attended8 = attention_scores(list(STOCK_MACROS), prices8, probes)
totals8 = {n: 3.5 + prices8[n] for n in STOCK_MACROS}
winner8 = pick_winner(scores8, totals8)
check("worked_example_expensive_workhorse_gets_no_attention",
      scores8 == {"MACRO2": 0, "MACRO3": 0, "MACRO4": 1, "MACRO5": 3,
                  "MACRO6": 1, "MACRO7": 1, "MACRO8": 0, "MACRO9": 0,
                  "MACRO10": 0, "MACRO11": 0, "MACRO12": 1}
      and attended8 == {"SYNTH": "MACRO5", "SYNTH2": "MACRO5",
                        "SYNTH3": "MACRO5", "SYNTH4": "MACRO7",
                        "E0": "MACRO12", "E1": "MACRO4", "E2": "MACRO6"}
      and winner8 == "MACRO5",
      f"scores={scores8} attended={attended8} winner={winner8}")

fails = res.count(False); print(f"TEST_ATTENTION {len(res)-fails}/{len(res)} passed"); sys.exit(1 if fails else 0)
