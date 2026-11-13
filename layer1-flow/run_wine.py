#!/usr/bin/env python3
"""Wine run: the shipped marketplace-crunch loop (micro -> crunch ->
macro, least-total ranking, marketplace pricing with inflation) PLUS
age-based pricing: a banked macro's price rises with its age (rounds
since banked), like wine. The price IS the quality signal: it tells
you how aged the macro is. New macros are cheap and fresh; old
macros are expensive and aged. The model ranks by least total, so it
prefers the new (a new-wine taste tester), not the old (a traditional
connoisseur).

Adrian's direction (2026-11-06): keep the current marketplace with
inflation, add price with age as quality. Wine: the longer it sits,
the more expensive it becomes. The model should be a new wine taste
tester, not a traditional connoisseur.

Mechanics:
- WineMarketplace(Marketplace): price(item) = base + uses*PRICE_STEP
  + age*AGE_STEP, where age = current_round - born_round, for banked
  macros only (CRUNCH<n>). Stock macros and singles: no age (they
  have no birth round; they are the permanent stock).
- AGE_STEP = 0.2 (same as PRICE_STEP). A macro banked 5 rounds ago
  costs +1.0 extra; banked 10 rounds ago, +2.0.
- Ranking stays least-total (bounty + avg_cost). The model picks the
  cheapest, which means the newest. That is the taste tester.
- Birth rounds come from the bank (bank.add records born=rno).
  set_round(rno, bank) is called at the start of each round; it
  updates the birth table (update, not rebuild, so an evicted macro
  keeps its birth round if it is ever used again).
- No existing machinery file is modified. This runner imports the
  machinery and applies the wine pricing in its own market class.

Usage: WINE_ROUNDS=6 WINE_SEEDS=11,22,33,44,55 python3 run_wine.py
Defaults: seeds 11,22,33,44,55; 6 rounds; lines m0 and l0.
Writes wine_results.json.
"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from marketplace import BASE_PRICE, PRICE_STEP, Marketplace
from run_crunch import crunch_micro_champ, STOCK_MACROS, BASES
from run_macro_bank import (evaluate, batch, build_probes, held_out_probes,
                            PROBE_ORDER, MACRO_MIN_PROBES, MacroBank,
                            held_out)

AGE_STEP = 0.2
N_ROUNDS = int(os.environ.get("WINE_ROUNDS", 6))
SEEDS = [int(x) for x in os.environ.get("WINE_SEEDS", "11,22,33,44,55").split(",")]
RESULTS = os.path.join(HERE, "wine_results.json")


class WineMarketplace(Marketplace):
    """Marketplace + age. A banked macro's price rises with its age
    (rounds since banked), like wine. The price IS the quality
    signal: it tells you how aged the macro is."""

    def __init__(self, base=BASE_PRICE, step=PRICE_STEP, age_step=AGE_STEP):
        super().__init__(base=base, step=step)
        self.age_step = age_step
        self.current_round = 1
        self.birth = {}  # banked macro name -> born round

    def set_round(self, rno, bank):
        self.current_round = rno
        # update, not rebuild: an evicted macro keeps its birth round
        self.birth.update({n: e["born"] for n, e in bank.entries.items()})

    def age(self, item):
        if item in self.birth:
            return self.current_round - self.birth[item]
        return None

    def age_price(self, item):
        a = self.age(item)
        return a * self.age_step if a is not None else 0.0

    def price(self, item):
        return super().price(item) + self.age_price(item)

    def snapshot(self):
        """Price table, most expensive first, with the age breakdown."""
        out = {}
        for item in sorted(self.usage, key=lambda i: -self.price(i)):
            use_p = super().price(item)
            age_p = self.age_price(item)
            a = self.age(item)
            out[item] = {"price": round(use_p + age_p, 2),
                         "use_price": round(use_p, 2),
                         "age_price": round(age_p, 2),
                         "age": a,
                         "born": self.birth.get(item)}
        return out


def evaluate_mp(seq, probes, market):
    """evaluate() + marketplace recording, avg_cost, profit, total."""
    v = evaluate(seq, probes)
    market.record(seq)
    v["avg_cost"] = market.avg_cost(seq)
    v["profit"] = market.profit(v["bounty"], seq)
    v["total"] = market.total(v["bounty"], seq)
    return v


def rank_total(v):
    # Least total first; ties -> more punch, then fewer items.
    return (v["total"], -v["punch"], len(v["seq"]))


def micro_phase(base, probes, rng, rno, bank, market):
    k = 16 if rno == 1 else 12
    variants = [evaluate_mp(s, probes, market) for s in batch(base, rng, k, bank, "bank")]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_total)
    champ = cands[0] if cands else None
    return variants, champ


def macro_phase(probes, bank, market):
    """Single-macro variants only: one macro item each, stock + banked."""
    names = list(STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_mp((name,), probes, market) for name in names]
    elig = [v for v in variants if v["gate"] and v["macro_gate"]]
    cands = sorted(elig, key=rank_total)
    champ = cands[0] if cands else None
    return variants, champ


def run_line(line, seed, probes, held):
    market = WineMarketplace()
    bank = MacroBank(cap=8, prefix="CRUNCH")
    rng = random.Random(seed)
    base = BASES[line]
    rounds = []
    try:
        for rno in range(1, N_ROUNDS + 1):
            market.set_round(rno, bank)
            # 1. micro (free, rank by least total)
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno, bank, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_total": None,
                             "champ_punch": None, "champ_items": None,
                             "variants": len(micro_vars), "eligible": 0}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None, "punch": None}
            else:
                mseq = tuple(micro_champ["seq"])
                micro_rec = {"champ": list(mseq),
                             "champ_bounty": micro_champ["bounty"],
                             "champ_avg_cost": round(micro_champ["avg_cost"], 2),
                             "champ_total": round(micro_champ["total"], 2),
                             "champ_punch": micro_champ["punch"],
                             "champ_items": len(mseq),
                             "variants": len(micro_vars),
                             "eligible": sum(1 for v in micro_vars
                                             if v["gate"] and v["macro_gate"])}
                # 2. crunch the micro champion's dense prefix
                crunch_rec = crunch_micro_champ(micro_champ, probes, bank, rno)
            # Refresh the birth table so a macro banked this round
            # reports its age (0) instead of None in the macro phase.
            market.set_round(rno, bank)
            # 3. macro (single macros only, rank by least total)
            macro_vars, macro_champ = macro_phase(probes, bank, market)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_expansion": None,
                             "champ_expanded_len": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_total": None,
                             "champ_punch": None, "champ_fires_probes": None,
                             "variants": len(macro_vars), "eligible": 0}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {"champ": mname,
                             "champ_age": market.age(mname),
                             "champ_bounty": macro_champ["bounty"],
                             "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                             "champ_total": round(macro_champ["total"], 2),
                             "champ_punch": macro_champ["punch"],
                             "champ_fires_probes": sum(
                                 1 for p in PROBE_ORDER
                                 if macro_champ["per"][p]["macro"] >= 1),
                             "variants": len(macro_vars),
                             "eligible": sum(1 for v in macro_vars
                                             if v["gate"] and v["macro_gate"])}
            # 4. advance
            if macro_champ is not None:
                base = (macro_champ["seq"][0],)
                via = "macro"
            elif micro_champ is not None:
                base = tuple(micro_champ["seq"])
                via = "micro-fallback"
            else:
                via = "none"
            rounds.append({"round": rno, "micro": micro_rec, "crunch": crunch_rec,
                           "macro": macro_rec, "base_next": list(base),
                           "advanced_via": via})
        # Refresh the birth table so the final snapshot includes macros
        # banked in the last round (their age is 0, price unaffected).
        market.set_round(N_ROUNDS, bank)
        final = held_out(base, bank, held)
        # Wine summary: every banked macro's age and price breakdown
        # at the end of the run (age = final round - born).
        wine_bank = {}
        for n, e in bank.snapshot().items():
            born = e["born"]
            age = N_ROUNDS - born
            use_p = BASE_PRICE + market.usage.get(n, 0) * PRICE_STEP
            age_p = age * AGE_STEP
            wine_bank[n] = {"combo": e["combo"], "born": born, "age": age,
                            "uses": market.usage.get(n, 0),
                            "use_price": round(use_p, 2),
                            "age_price": round(age_p, 2),
                            "price": round(use_p + age_p, 2),
                            "punch": e["punch"], "fire_rate": e["fire_rate"]}
        return {"line": line, "seed": seed, "rounds": rounds,
                "final_macro_champ": list(base), "bank": bank.snapshot(),
                "wine_bank": wine_bank,
                "held_out": final, "final_prices": market.snapshot()}
    finally:
        bank.uninstall()


def main():
    t0 = time.time()
    probes = build_probes()
    held = held_out_probes()
    out = [run_line(line, s, probes, held) for s in SEEDS for line in ("m0", "l0")]
    json.dump({"method": {
        "rule": "least TOTAL (bounty + avg_cost) among gate-passers; champion must carry >=1 macro firing on >=3 of 7 gate probes; ties punch DESC, then fewer items",
        "wine": "price(item) = base + uses*PRICE_STEP + age*AGE_STEP for banked macros (age = current_round - born_round; AGE_STEP 0.2, same as PRICE_STEP). Stock macros and singles: no age. The price IS the quality signal: it tells you how aged the macro is. Ranking stays least-total, so the model prefers the new (taste tester), not the old (connoisseur).",
        "inflation": "PRICE_STEP 0.2; base 1.0; price = base + uses*step + age*AGE_STEP (banked only)",
        "gate_probes": list(PROBE_ORDER),
        "wall_readout": "C6b",
        "held_out_probes": 8,
        "rounds": N_ROUNDS, "seeds": SEEDS,
        "bases": {k: list(v) for k, v in BASES.items()},
        "crunch": "micro champion dense prefix, verified fire_rate>=0.5, >=2 types, padding<=len//3, no kills; banked as CRUNCH<n>, empty start, cap 8",
        "macro_phase": "single-macro variants only (stock + banked/crunched), ranked by least total",
        "note": "no existing machinery file modified; wine pricing lives in this runner's WineMarketplace only.",
    }, "runs": out}, open(RESULTS, "w"), indent=1)
    print(f"wrote {RESULTS} in {time.time() - t0:.1f}s")
    for r in out:
        h = r["held_out"]
        last = r["rounds"][-1]["macro"]
        wb = r["wine_bank"]
        ages = [e["age"] for e in wb.values()]
        print(f"{r['line']:3s} s={r['seed']} final_macro_champ={r['final_macro_champ']} "
              f"bank={sorted(r['bank'])} banked_ages={sorted(ages)} "
              f"held pass={h['champ_pass']:.2f} "
              f"macro_fires={h['champ_macro_fires']:.2f} "
              f"last_macro_total={last['champ_total']} last_macro_age={last.get('champ_age')}")


if __name__ == "__main__":
    main()
