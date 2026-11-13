#!/usr/bin/env python3
"""cross_domain_4d_loop_v2: the FOUR-DOMAIN cross-domain net with
every engine running its OWN SHIPPED LOOP, v2 (Adrian's go,
2026-11-11, part 4 of the v2 fix build: "tell your agents to go
for it, tell them, if they see a way. make it happen").

A copy of cross_domain_4d_loop.py (v1 loop run) with the three
v2 loops substituted — code_loop_v2, calc_loop_v2, phys_loop_v2 —
imported, not re-implemented. Math keeps its v1 shipped loop
(run_marketplace / run_crunch), exactly as in the v1 4D loop run.
cross_domain_4d_loop.py is NOT modified.

WHAT CHANGES vs the v1 loop run (cross_domain_4d_loop.py):
exactly the three engine internals:

  math:     UNCHANGED (v1 shipped loop).
  code:     code_loop_v2 micro -> crunch_v2 -> macro (record only
            winners; crunch scans the whole micro batch, then an
            exhaustive chain search; banks real multi-move combos).
  calculus: calc_loop_v2 micro -> crunch_calc_champ_v2 -> macro
            (short prefixes + sliding windows; evaluation never
            records; bounty rescaled BOUNTY_SCALE=7.0, one unit
            per CALC probe; gate unchanged).
  physics:  phys_loop_v2 micro -> crunch_v2 -> macro (crunch
            searches short combos across ALL micro variants;
            records only adopted champions; bounty rescaled to
            per-probe scale, max 4.0; macro phase evaluates the
            ABC lean candidates — drop-one variants + one banked
            single — alongside the v1 single-macro set, FIX 4;
            gate unchanged).

WHAT IS IDENTICAL to the v1 loop run: the 16-dim feature vector
(10 base + 6 price/usage, features 10-15 read live from each
domain's OWN market); the two shared nets (PriceFeat policy,
binary REINFORCE, 17-dim input); the candidate gates; the
measured-best rules (math fat biggest size / lean highest profit;
code fat biggest size / lean Pareto-then-lowest-N; calculus fat
biggest size / lean Pareto-then-lowest-N; physics fat biggest
size / lean Pareto-then-lowest-(N,L,D)); the training calls (each
net trains on its own tournament type's records only, pooled
across train_domains); the record shape (per-round, per-domain,
micro/macro/fat_champ/lean_champ/fat_eval/lean_eval/lean_profit/
fat+lean price features / market snapshot); the verdict bar (pooled
overall beats corrected chance by >0.15 AND pooled skill > 0);
the three design decisions (shortlist, loop advances the base,
net predicts post-evaluation); the MACROS shield
(_own_macros_only) around each micro phase.

THE THREE DESIGN DECISIONS THAT MAKE A LOOP FIT A 3-CANDIDATE
TOURNAMENT (stated plainly — these are the only places the loop
run differs from the market run in shape, not just in content):

  1. SHORTLIST, NOT THE WHOLE BATCH. The ABC tournament asserts
     exactly 3 candidates. A loop phase evaluates up to 12-16 micro
     variants (calculus/physics/macro: 13-21 single macros), so the
     tournament runs on UP TO THE TOP 3 BY THE LOOP'S OWN PROFIT
     RANKING (eligible first, then ineligible fillers). The shortlist
     can be shorter than 3 — the code loop's batches shrink as the
     base leans out (seed 22 round 4 has 0 micro variants; seed 11
     round 4 has 1) — and NO candidate is fabricated to reach 3:
     the tournament here is CrossDomainTournament.run verbatim
     minus the k==3 assert, so a phase runs a k=0..2 tournament
     instead. The loop does the generating, pricing and ranking;
     the net only predicts among the loop's shortlist. Eligibility
     therefore varies (k = 0..3) instead of the market run's ABC k,
     and the corrected chance is computed over the shortlist
     tournaments actually run (k=1 counts as auto-correct 1.0, k=0
     as no tournament).
  2. THE LOOP ADVANCES THE BASE, NOT THE NET. In the market run
     the net's tournament winner became the next base. Here the
     shipped loop's profit champion advances the base (macro champ,
     else micro champ, else base stays) — that IS the shipped loop,
     and a net winner advancing it would make it an ABC tournament
     with loop-generated candidates instead. The net is a predictor
     overlay on the loop trajectory: it predicts, trains, and is
     scored, but it does not steer the engine. fat_champ /
     lean_champ in the records are therefore the LOOP's champions,
     and the tournament winner lives inside the micro/macro dicts.
  3. THE NET PREDICTS POST-EVALUATION. In the market run the nets
     predicted BEFORE any candidate was evaluated (prices
     pre-evaluation). Here the loop must evaluate its whole batch
     to rank it, so by the time the net sees the shortlist the
     batch's usage is already in the market and the price features
     are post-batch prices. Prediction is still a pure read
     (record=False); only the loop's own evaluation records.

WHAT MOVES EACH MARKET (and what does not) — the record rule,
per loop module, unchanged:
  - MOVES IT: loop candidate evaluation. Every micro and macro
    variant is recorded once, in order, before its avg_cost/profit
    are read (record-then-price, the math pattern). For math the
    single loop Marketplace is shared by micro and macro (the
    market run had two scorer markets — one per phase); for
    code/calculus/physics the loop's own marketplace is the market.
  - DOES NOT MOVE IT: the tournament itself (its evaluate_fn is a
    LOOKUP into the loop's already-computed evals — re-evaluating
    would record every shortlist candidate a second time and
    inflate prices); champion re-evaluations (read-only evaluators
    only, used solely for the no-champion fallback); price/usage
    feature reads (market_price_features / the predictor's predict
    — pure reads, proved by the test suite); crunch verification
    and bank recording.
  One live market + one live bank per domain per cycle call (per
  seed), fresh each call, never persisted across runs. The banks
  are the loops' own banks and CAN fill here (cap 8 each) — unlike
  the market run, where code/calculus/physics did no banking at
  all (n_banked 0.0 by construction) and only math's MacroBank was
  live. n_banked in the price features is therefore live for
  math/calculus/physics (bank.entries) and stays 0 for code (the
  loop's SimplifyBank has no .entries table; the CodeLoopBank
  holds combos, not single moves — see the bank section below).

BANK STATUS (known before the run, from the standalone v2 loop
runs — the v1 zeros are the thing being fixed):
  math:     MacroBank, minting proven (v1 4d run: 1/8 on seed 22).
  code:     CodeLoopBank 1/8 both seeds (was 0/8) — the bank stops
            at 1/8 because the base is fully lean after round 1;
            only one mintable combo exists per seed on C1/mixed.
            CodeLoopBank never installs into the global MACROS
            table (combos apply by expansion at use time), so its
            CRUNCH<n> names cannot collide with math's.
  calculus: DiverseCalcBank 8/8 both seeds (was 0/8) — the
            sliding-window tier is what banks; short prefixes
            alone fire 0/76. Macro gate STILL 0/12 (structural —
            no single macro passes the strict gate), so the macro
            champion stays None and advance is micro-fallback all
            rounds.
  physics:  DiversePhysBank 4/8 (seed 11) and 3/8 (seed 22) (was
            0/8); lean gate 12/12 (was 0/12) via FIX 4 (ABC lean
            candidates in the macro phase). Profits erode across
            rounds as prices climb; later rounds rediscover the
            same few combos, so the bank stalls below 8.
  The 4d loop run confirms or contradicts each of these in the
  cross-domain setting; a bank that stays below 8 is reported
  with its loop-run reason, not hidden.

TWO DEVIATIONS, HANDLED HERE (not re-implemented — the v2 loops
carry their own fixes; this module only wires them so they hold
across domains):
  (a) BANKED-NAME LEAKAGE. Physics v2 FIX 1b registers each newly
      banked PHYS name into mutation.VOCAB at runtime (restored
      in the cycle's finally via phys_loop_v2.restore_vocab),
      because mutation.generate_batch builds MutationFunctions
      that validate against VOCAB frozen at import. Math's CRUNCH
      names are NOT in VOCAB, so the _own_macros_only shield
      around each micro phase is still load-bearing: it hides
      every other domain's banked names from the global MACROS
      table while a phase generates candidates (math's CRUNCH1
      leaking into a physics batch was the v1 crash). In v2 the
      shield is EXTENDED beyond v1: it also scopes mutation.VOCAB
      to stock entries + the phase's own banked names for the
      duration of the phase. Without that, the FIX 1b registration
      (which lives for the whole cycle) lets a later round's math
      or calculus point_edit draw a foreign PHYS name into a plain
      tuple — and with the name hidden from MACROS, evaluation
      cannot expand it (KeyError 'PHYS1' in fastmoves._sites;
      found by the v2 run itself in the pooled seed-11 cycle).
      The shield is kept around the math, calculus and physics
      micro phases; code needs none (its proposers never touch
      the global MACROS table or mutation.VOCAB, and its bank
      never installs into it).
  (b) PHYSICS MACRO PHASE (FIX 4). phys_loop_v2.macro_phase_v2
      evaluates the ABC lean candidates (drop-one variants of
      the fat champion + one banked single) alongside the v1
      single-macro set — without it the lean gate stays 0/12.
      The v2 macro phase is called as-is; its 4th return value
      (the per-candidate kind map) is used only for the loop
      record's macro_champ_kind diagnostic.
  (c) LEAN-CHAMP TRUNCATION REMOVED (v2-integration fix, found by
      the v2 run itself). The v1 cycle set each domain's lean
      champion to `(macro_champ["seq"][0],)` — the FIRST item of
      the macro champion's sequence. That was harmless in v1:
      math/calculus macro champions are single-item sequences
      anyway, and physics macro champions never existed (lean
      gate 0/12), so the base always advanced on a micro-fallback
      full sequence. In v2, physics FIX 4 macro champions are
      multi-item ABC lean candidates (a drop-one variant of the
      fat champion), so the truncation collapsed the physics base
      to a single move after round 1 — and no micro variant of a
      single-move base passes the physics gate, so physics
      contributed zero tournaments in rounds 2–4 (micro_acc None,
      via 'none'). The v2 cycle therefore keeps the FULL macro
      champion sequence as the lean champion
      (`tuple(macro_champ["seq"])`) for all three sequence
      domains — behavior-identical for math/calculus (their macro
      champions are single-item), and for physics it matches both
      the market run (which advances on the full tournament
      winner) and the standalone phys v2 loop (which advances on
      `tuple(macro_champ["seq"])`). No gate changed; no v2 loop
      file touched. The lean_eval already described the full
      champion sequence, so this also makes lean_champ and
      lean_eval consistent.

CONSEQUENCE FOR THE TOURNAMENT COUNTS (pre-registered, not a
surprise): the calculus MACRO phases have NO eligible candidate
(no single macro passes their strict gate), so their macro
tournaments have eligible=[] and accuracy None — the net gets no
macro signal from calculus. Physics macro tournaments now EXIST
(FIX 4: lean gate 12/12 standalone), so physics contributes
micro+macro. Pooled n is AT MOST 56, not 64 (math 16 + code 16 +
calculus 8 micro-only + physics 16), and lower still if a code
phase produces no eligible candidate (a fully-leaned base
contributes nothing that round — code's standalone lean gate is
5/12, so code macro tournaments are the thin end).

REUSE: everything is imported, not duplicated — the shared
features, policy, measured-best rules and domain codes from
cross_domain_4d.py; the market predictor and price-feature
functions from cross_domain_4d_market.py; the tournament from
cross_domain_net.py; the shipped loops (run_marketplace for math,
code_loop_v2, calc_loop_v2, phys_loop_v2) and their marketplaces.
The cycle is a copy of run_cross_domain_4d_loop_cycle with the
code/calculus/physics phases substituted for their v2 versions.
cross_domain_4d_loop.py, cross_domain_4d_market.py and all v1/v2
loop files are NOT modified.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cross_domain_4d import (DOMAINS_4D, DOMAIN_CODE, FourDomainPolicy,
                             calc_measured_best, phys_measured_best,
                             shared_features_4d)
from cross_domain_4d_market import (MarketFourDomainPolicy,
                                    MarketFourDomainPredictor,
                                    extended_features_4d_market,
                                    market_price_features)
from cross_domain_net import (code_measured_best, math_measured_best)
from cross_domain_pricefeat import (N_FEATURES, N_PRICE_FEATURES,
                                    PRICEFEAT_POLICY_INPUT_DIM,
                                    PriceFeatCrossDomainPolicy,
                                    price_usage_features)
from expr import render

# The policy is the pricefeat policy unchanged (17-dim input: 16
# features + yardstick bit). Aliased so the runner reads in
# four-domain-loop terms.
LoopFourDomainPolicy = PriceFeatCrossDomainPolicy
LOOP_POLICY_INPUT_DIM = PRICEFEAT_POLICY_INPUT_DIM


# ---------------------------------------------------------------- shortlist


def top3_shortlist(variants, rank_key, cand_key):
    """The tournament shortlist: UP TO 3 variants by the LOOP's own
    profit ranking — eligible first (gate-passers, best first),
    then ineligible fillers (best first). The shortlist can be
    shorter than 3, and even empty: the code loop's batches shrink
    as the base leans out (seed 22 round 4 has 0 micro variants),
    and no candidate is fabricated to reach 3 — the tournament
    below accepts any k, and the corrected-chance math scores k=1
    as auto-correct (1.0) and k=0 as no tournament at all."""
    elig = [v for v in variants if v.get("gate_pass")]
    inelig = [v for v in variants if not v.get("gate_pass")]
    ordered = sorted(elig, key=rank_key) + sorted(inelig, key=rank_key)
    return [(cand_key(v), v) for v in ordered[:3]]


def _run_tournament(pred_micro, pred_macro, evaluate_fn, measured_best_fn,
                    domain, base, candidates, yardstick, label=""):
    """CrossDomainTournament.run VERBATIM except for one line: the
    `assert len(candidates) == 3` is dropped, so a loop phase that
    genuinely produced 0-2 candidates runs a k=0..2 tournament
    instead of a fabricated 3-candidate one. Every other step —
    both nets predict, evaluate (here a lookup, see _lookup_eval),
    gate-only eligibility, combined average, +0.10 synergy bonus
    on agreement, winner among eligible, measured-best accuracies,
    and the train record carrying BOTH the fat and lean
    measured-bests — is copied line for line. With 0 candidates
    the result is the empty tournament (accuracy None, eligible
    [], no train record), which the summarizer already treats as
    'no tournament'. With k=1 the winner is the only eligible
    candidate, so accuracy is 1.0 and the corrected chance counts
    it as 1.0 — the same auto-correct rule the market run used."""
    from cross_domain_net import SYNERGY_BONUS
    assert yardstick in ("fat", "lean")
    key = "pred_fat" if yardstick == "fat" else "pred_lean"
    yb = 0 if yardstick == "fat" else 1
    for pred in (pred_micro, pred_macro):
        reset = getattr(pred, "reset", None)
        if callable(reset):
            reset()
    base_context = None
    if hasattr(pred_micro, "base_context"):
        base_context = pred_micro.base_context(base)
    preds_micro = [pred_micro.predict(c, base, base_context)
                   for c in candidates]
    preds_macro = [pred_macro.predict(c, base, base_context)
                   for c in candidates]
    evals = [evaluate_fn(c, base, yardstick, label=f"{label}-{i}")
             for i, c in enumerate(candidates)]
    eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
    combined = [(preds_micro[i][key] + preds_macro[i][key]) / 2.0
                for i in range(len(candidates))]
    top_micro = None
    top_macro = None
    agreement = False
    synergy_bonus_applied = False
    combined_scored = list(combined)
    if eligible:
        top_micro = max(eligible, key=lambda i: (preds_micro[i][key], -i))
        top_macro = max(eligible, key=lambda i: (preds_macro[i][key], -i))
        agreement = (top_micro == top_macro)
        if agreement:
            combined_scored[top_micro] = combined[top_micro] + SYNERGY_BONUS
            synergy_bonus_applied = True
    winner_idx = None
    if eligible:
        winner_idx = max(eligible, key=lambda i: (combined_scored[i], -i))
    measured_best_idx = None
    accuracy = None
    accuracy_micro = None
    accuracy_macro = None
    if eligible:
        measured_best_idx = measured_best_fn(evals, eligible, yardstick)
        accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
        accuracy_micro = 1.0 if top_micro == measured_best_idx else 0.0
        accuracy_macro = 1.0 if top_macro == measured_best_idx else 0.0
    train_record = None
    if eligible and measured_best_idx is not None:
        mb_fat = measured_best_fn(evals, eligible, "fat")
        mb_lean = measured_best_fn(evals, eligible, "lean")
        train_record = {
            "features": [p["pstate"]["features"] for p in preds_micro],
            "measured_best": measured_best_idx,
            "measured_best_fat": mb_fat,
            "measured_best_lean": mb_lean,
            "yardstick": yb,
            "domain": domain,
        }
    return {
        "label": label,
        "domain": domain,
        "yardstick": yardstick,
        "base": base,
        "candidates": list(candidates),
        "pred_fat_micro": [p["pred_fat"] for p in preds_micro],
        "pred_lean_micro": [p["pred_lean"] for p in preds_micro],
        "pred_fat_macro": [p["pred_fat"] for p in preds_macro],
        "pred_lean_macro": [p["pred_lean"] for p in preds_macro],
        "combined": combined,
        "combined_scored": combined_scored,
        "agreement": agreement,
        "synergy_bonus_applied": synergy_bonus_applied,
        "top_micro": top_micro,
        "top_macro": top_macro,
        "evals": evals,
        "eligible": eligible,
        "winner_idx": winner_idx,
        "winner": candidates[winner_idx] if winner_idx is not None else None,
        "measured_best_idx": measured_best_idx,
        "accuracy": accuracy,
        "accuracy_micro": accuracy_micro,
        "accuracy_macro": accuracy_macro,
        "train_record": train_record,
    }


def _lookup_eval(shortlist):
    """A tournament evaluate_fn that LOOKS UP the loop's
    already-computed evals instead of re-evaluating: re-evaluating
    would record every shortlist candidate a second time into the
    loop's market. `shortlist` maps candidate key -> adapted eval
    dict (a shallow copy per call, so the tournament's caller-side
    mutation cannot corrupt the loop record)."""
    table = dict(shortlist)

    def evaluate_fn(cand, base, yardstick, label=""):
        return dict(table[_key_of(cand)])
    return evaluate_fn


def _key_of(cand):
    """Candidate key: sequence tuples key by themselves; code
    programs (ASTs) key by their render (identical renders are
    the same program for every purpose here)."""
    if isinstance(cand, tuple) and cand and isinstance(cand[0], str):
        return tuple(cand)
    try:
        return render(cand)
    except Exception:
        return cand


from contextlib import contextmanager


@contextmanager
def _own_macros_only(own_names):
    """Hide every OTHER domain's banked names from the global
    MACROS table while a phase generates candidates. The batch
    proposers (mutation.macro_insert, used by math's and physics'
    batches, and run_macro_bank.propose, used by calculus') sample
    `tuple(MACROS.keys())` — the GLOBAL table — so once the math
    bank mints CRUNCH1, a physics batch can insert it into a
    candidate and MutationFunction then rejects the unknown move
    (CRUNCH names are in MACROS but not in VOCAB), and a calculus
    batch could silently carry a math macro. Each domain's phase
    therefore runs with only its OWN banked names visible (plus
    the stock MACRO2..14, which are never hidden); the hidden
    names are restored on exit. This mutates no shared module —
    it only scopes the global table for the duration of one phase.
    (The standalone loop runs never hit this: only one bank was
    ever installed in a process at a time.)

    The shield ALSO scopes mutation.VOCAB the same way — the v2
    cross-effect (found by the v2 run itself, KeyError 'PHYS1'
    in a math batch): phys_loop_v2 FIX 1b registers each newly
    banked PHYS name into mutation.VOCAB, and the registration
    lives for the WHOLE cycle (phys restores it only in the
    cycle finally). But math's and calculus' point_edit draws
    from that same mutation.VOCAB, so a later round's math batch
    could draw a foreign PHYS name into a plain tuple — and with
    the name hidden from MACROS by the shield above, evaluation
    cannot expand it (fastmoves._sites KeyError). Scoping VOCAB
    to stock entries + this domain's own banked names restores
    the v1 invariant (in v1 mutation.VOCAB was never extended,
    so point_edit could only draw stock names); the phys phase
    keeps its own PHYS names in VOCAB, which its generate_batch
    needs for MutationFunction validation. The saved VOCAB is
    restored on exit, so the cycle-finally restore_vocab still
    sees exactly what phys registered."""
    from moves import MACROS as _GLOBAL_MACROS
    import mutation as _mutation
    own = set(own_names)
    removed = {}
    for name in list(_GLOBAL_MACROS):
        if name not in own and (name.startswith("CRUNCH")
                                or name.startswith("CALC")
                                or name.startswith("PHYS")):
            removed[name] = _GLOBAL_MACROS.pop(name)
    # Stock VOCAB entries never start with CRUNCH/CALC/PHYS
    # (singles + MACRO2..14); only banked names do.
    vocab_saved = _mutation.VOCAB
    _mutation.VOCAB = tuple(
        v for v in vocab_saved
        if v in own or not (v.startswith("CRUNCH")
                            or v.startswith("CALC")
                            or v.startswith("PHYS")))
    try:
        yield
    finally:
        _GLOBAL_MACROS.update(removed)
        _mutation.VOCAB = vocab_saved


# ---------------------------------------------------------------- cycle


def run_cross_domain_4d_loop_cycle(policy_micro, policy_macro,
                                   math_probes, calc_probes, phys_probes,
                                   phys_expected, rng_math, rng_code,
                                   rng_calc, rng_phys, rounds=4,
                                   label="cycle", clean="C1",
                                   family="mixed", seed=11, train=True,
                                   train_domains=None, code_bank=None):
    """Interleaved fat-then-lean cycle with the SAME two nets across
    FOUR domains, every domain running one round of its SHIPPED
    LOOP per 4d round (micro -> crunch -> macro, bank that fills),
    with the net predicting the loop's top-3 shortlist per phase.
    A copy of run_cross_domain_4d_loop_cycle with the code,
    calculus and physics phases substituted for their v2 versions
    (math keeps its v1 shipped loop); feature vector, gates,
    measured-best rules, training calls and record shape are
    identical in spirit, so the run is directly comparable to the
    v1 4D loop run and the 4-domain market run — with the three
    documented shape differences (shortlist, loop advances the
    base, net predicts post-evaluation).

    Loop state (one live market + one live bank per domain) is
    fresh per cycle call and persists across the call's rounds, so
    banks accumulate over the 4 rounds exactly as in the standalone
    v2 loop runs. Returns a list of per-round, per-domain records in
    the same shape as the v1 loop cycle's, plus a 'loop' block per
    record (variant/eligible counts, crunch record, advanced_via,
    loop bank size/snapshot) and a 'bank_snapshot' (the loop bank's
    live entries after the round). The v2 differences per domain:
    code records only phase winners and crunches the whole micro
    batch; calculus evaluates without recording and crunches short
    prefixes + sliding windows; physics records only adopted
    champions and its macro phase includes the ABC lean candidates.
    The physics bank's VOCAB registrations are undone in the
    finally block (phys_loop_v2.restore_vocab)."""
    from abc_tournament import STOCK_MACROS, size_of
    from calc_loop_v2 import (crunch_calc_champ_v2,
                              macro_phase_v2 as calc_macro,
                              micro_phase_v2 as calc_micro)
    from calc_marketplace import CalcMarketplace
    from code_bloat import generate_challenge
    from code_loop import (CodeLoopBank, record_bank_round)
    from code_loop_v2 import (crunch_v2 as code_crunch_v2,
                              macro_phase_v2 as code_macro,
                              micro_phase_v2 as code_micro,
                              rank_profit as code_rank_profit)
    from code_marketplace import CodeMarketplace
    from code_mutation import code_macro_variants  # noqa: F401 (re-exported use)
    from code_simplify_bank import SimplifyBank
    from macro_bank import MacroBank
    from marketplace import Marketplace
    from moves import expand_sequence
    from mutation import DONOR_D0, SEED_M0
    from phys_loop import rank_profit as phys_rank_profit
    from phys_loop_v2 import (crunch_v2 as phys_crunch_v2,
                              macro_phase_v2 as phys_macro,
                              micro_phase_v2 as phys_micro,
                              restore_vocab as phys_restore_vocab)
    from phys_marketplace import PhysMarketplace
    from run_crunch import crunch_micro_champ as math_crunch
    from run_engine_e import DiverseCalcBank
    from run_engine_p import DiversePhysBank
    from run_macro_bank import MacroBank as MathMacroBank
    from run_marketplace import (macro_phase as math_macro,
                                 micro_phase as math_micro,
                                 rank_profit as math_rank_profit)
    from calc_abc_tournament import (CHAMP22, evaluate_calc_candidate)
    from code_abc_tournament import evaluate_code_candidate
    from phys_abc_tournament import (evaluate_phys_candidate,
                                     phys_base_for_seed,
                                     phys_complexity_vector)

    if train_domains is None:
        train_domains = {"math", "code", "calculus", "physics"}

    # ---- math state: one loop Marketplace + MacroBank (cap 8) ----
    math_market = Marketplace()
    math_bank = MathMacroBank(cap=8, prefix="CRUNCH")
    math_pred_micro = MarketFourDomainPredictor(policy_micro, "math")
    math_pred_macro = MarketFourDomainPredictor(policy_macro, "math")
    math_tourney = None  # built per phase (lookup eval fn differs)

    def wire_math():
        for pred in (math_pred_micro, math_pred_macro):
            pred.market = math_market
            pred.bank = math_bank
            pred.stock_macros = STOCK_MACROS

    def math_adapt(ev):
        """Loop math eval -> tournament eval: gate_pass is gate AND
        macro_gate (the loop's eligibility); size is computed
        read-only via abc_tournament.size_of (no market record) —
        the loop eval carries no size, and the fat measured-best
        needs it. Profit/bounty/punch/seq are the loop's own.
        Banked names (CRUNCH<n>) are not in MutationFunction's
        vocabulary, so a sequence containing one is expanded
        first and the size is re-based to the original length
        (len(orig) + final nodes of the expanded application)."""
        out = dict(ev)
        out["gate_pass"] = bool(ev["gate"] and ev["macro_gate"])
        seq = tuple(ev["seq"])
        try:
            out["size"] = size_of(seq, math_probes)
        except ValueError:
            ex = tuple(expand_sequence(list(seq)))
            out["size"] = size_of(ex, math_probes) - len(ex) + len(seq)
        return out

    # ---- code state: one CodeMarketplace + CodeLoopBank + SimplifyBank ----
    code_market = CodeMarketplace()
    code_bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    code_simplify_bank = SimplifyBank()
    code_held_out, _ = generate_challenge("C1", "heldout_unused", 999)
    code_pred_micro = MarketFourDomainPredictor(policy_micro, "code")
    code_pred_macro = MarketFourDomainPredictor(policy_macro, "code")

    def wire_code():
        for pred in (code_pred_micro, code_pred_macro):
            pred.market = code_market
            pred.bank = None  # as in the market run (n_banked 0 for code)
            pred.stock_macros = None

    def code_adapt(ev):
        return dict(ev)  # loop eval already has gate_pass/size/vector

    # ---- calculus state: one CalcMarketplace + DiverseCalcBank ----
    calc_market = CalcMarketplace()
    calc_bank = DiverseCalcBank(cap=8, prefix="CALC")
    calc_bank.probes = calc_probes
    calc_pred_micro = MarketFourDomainPredictor(policy_micro, "calculus")
    calc_pred_macro = MarketFourDomainPredictor(policy_macro, "calculus")

    def wire_calc():
        for pred in (calc_pred_micro, calc_pred_macro):
            pred.market = calc_market
            pred.bank = calc_bank
            pred.stock_macros = None

    def calc_adapt(ev):
        return dict(ev)

    # ---- physics state: one PhysMarketplace + DiversePhysBank ----
    phys_market = PhysMarketplace()
    phys_bank = DiversePhysBank(cap=8, prefix="PHYS")
    phys_bank.probes = phys_probes
    phys_pred_micro = MarketFourDomainPredictor(policy_micro, "physics")
    phys_pred_macro = MarketFourDomainPredictor(policy_macro, "physics")

    def wire_phys():
        for pred in (phys_pred_micro, phys_pred_macro):
            pred.market = phys_market
            pred.bank = phys_bank
            pred.stock_macros = None

    def phys_adapt(ev):
        out = dict(ev)
        out["gate_pass"] = bool(ev["gate"])
        return out

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    calc_base = tuple(CHAMP22)
    phys_base = phys_base_for_seed(seed, phys_probes, phys_expected)

    records = []
    try:
        for rno in range(1, rounds + 1):
            # ================= MATH round (shipped loop) =================
            with _own_macros_only(math_bank.entries):
                m_vars, m_micro_champ = math_micro(math_base, math_probes,
                                                   rng_math, rno, math_bank,
                                                   math_market)
            m_micro_adapted = [math_adapt(v) for v in m_vars]
            if m_micro_champ is None:
                m_crunch = {"name": None, "reason": "no micro champion",
                            "candidate": None, "fire_rate": None,
                            "punch": None}
                m_fat_champ, m_fat_eval = math_base, None
            else:
                m_crunch = math_crunch(m_micro_champ, math_probes,
                                       math_bank, rno)
                m_fat_champ = tuple(m_micro_champ["seq"])
                m_fat_eval = math_adapt(m_micro_champ)
            m_macro_vars, m_macro_champ = math_macro(math_probes, math_bank,
                                                     math_market)
            m_macro_adapted = [math_adapt(v) for v in m_macro_vars]
            if m_macro_champ is None:
                m_lean_champ, m_lean_eval = m_fat_champ, m_fat_eval
                m_via = "micro-fallback" if m_micro_champ is not None else "none"
            else:
                m_lean_champ = tuple(m_macro_champ["seq"])
                m_lean_eval = math_adapt(m_macro_champ)
                m_via = "macro"
            # Tournaments on the loop's top-3 shortlists (lookup evals).
            wire_math()
            m_micro_short = top3_shortlist(
                m_micro_adapted, math_rank_profit,
                lambda v: tuple(v["seq"]))
            m_micro_t = _run_tournament(
                math_pred_micro, math_pred_macro,
                _lookup_eval({c: e for c, e in m_micro_short}),
                math_measured_best, "math",
                math_base, [c for c, _ in m_micro_short], "fat",
                label=f"{label}-s{seed}-r{rno}-math-micro")
            m_macro_short = top3_shortlist(
                m_macro_adapted, math_rank_profit,
                lambda v: tuple(v["seq"]))
            m_macro_t = _run_tournament(
                math_pred_micro, math_pred_macro,
                _lookup_eval({c: e for c, e in m_macro_short}),
                math_measured_best, "math",
                m_fat_champ, [c for c, _ in m_macro_short], "lean",
                label=f"{label}-s{seed}-r{rno}-math-macro")
            if m_fat_eval is None:  # no micro champion: read-only eval
                from abc_tournament_two_scorer import evaluate_candidate
                _ev = evaluate_candidate(math_base, math_probes)
                m_fat_eval = {"seq": math_base, "size": _ev["size"],
                              "gate_pass": _ev["gate_pass"],
                              "profit": None, "bounty": None}
                m_lean_eval = m_fat_eval
            m_lean_profit = (m_macro_champ["profit"]
                             if m_macro_champ is not None else None)
            m_lean_avg = (m_macro_champ["avg_cost"]
                          if m_macro_champ is not None else None)
            if train and "math" in train_domains:
                if m_micro_t["train_record"] is not None:
                    policy_micro.train([m_micro_t["train_record"]])
                if m_macro_t["train_record"] is not None:
                    policy_macro.train([m_macro_t["train_record"]])
            m_fat_pf = market_price_features(
                m_fat_champ, math_base, "math", market=math_market,
                bank=math_bank, stock_macros=STOCK_MACROS)
            m_lean_pf = market_price_features(
                m_lean_champ, m_fat_champ, "math", market=math_market,
                bank=math_bank, stock_macros=STOCK_MACROS)
            records.append({
                "round": rno, "domain": "math", "seed": seed,
                "base_in": math_base,
                "micro": m_micro_t, "fat_champ": m_fat_champ,
                "fat_eval": m_fat_eval,
                "macro": m_macro_t, "lean_champ": m_lean_champ,
                "lean_eval": m_lean_eval,
                "lean_profit": m_lean_profit,
                "lean_avg_cost": m_lean_avg,
                "fat_price_features": m_fat_pf,
                "lean_price_features": m_lean_pf,
                "market_snapshot": math_market.snapshot(),
                "bank_snapshot": math_bank.snapshot(),
                "loop": {
                    "micro_variants": len(m_vars),
                    "micro_eligible": sum(1 for v in m_micro_adapted
                                          if v["gate_pass"]),
                    "macro_variants": len(m_macro_vars),
                    "macro_eligible": sum(1 for v in m_macro_adapted
                                          if v["gate_pass"]),
                    "micro_champ_profit": (m_micro_champ["profit"]
                                           if m_micro_champ is not None
                                           else None),
                    "macro_champ_profit": m_lean_profit,
                    "crunch": m_crunch,
                    "advanced_via": m_via,
                    "loop_bank_size": len(math_bank.entries),
                    "loop_bank": math_bank.snapshot(),
                },
            })
            math_base = m_lean_champ

            # ================= CODE round (shipped loop, v2) =================
            # v2: micro/macro record only the phase winner
            # (evaluate_mp_v2 prices read-only); crunch_v2 scans the
            # WHOLE micro batch, then an exhaustive chain search
            # from the round base — it takes the eval list, not
            # just the champion.
            c_vars, c_micro_champ, _c_macc, _c_mrec = code_micro(
                code_base, rng_code, rno, code_bank, code_market)
            c_micro_adapted = [code_adapt(v) for v in c_vars]
            if c_micro_champ is None:
                c_crunch = {"name": None, "reason": "no micro champion",
                            "candidate": None, "fire_rate": None,
                            "punch": None, "source": None,
                            "candidates_considered": 0, "verified": 0}
                c_fat_champ, c_fat_eval = code_base, None
            else:
                c_crunch = code_crunch_v2(c_vars, code_base,
                                          code_held_out, code_bank, rno,
                                          rng_code)
                c_fat_champ = c_micro_champ["prog"]
                c_fat_eval = code_adapt(c_micro_champ)
            c_macro_vars, c_macro_champ, _c_acc, _c_mrec_macro = code_macro(
                code_base, code_bank, code_market)
            c_macro_adapted = [code_adapt(v) for v in c_macro_vars]
            record_bank_round(code_base, c_macro_vars, code_simplify_bank,
                              code_held_out, family,
                              f"{family}/{clean}/s{seed}", rno)
            if c_macro_champ is None:
                c_lean_champ, c_lean_eval = c_fat_champ, c_fat_eval
                c_via = ("micro-fallback"
                         if c_micro_champ is not None else "none")
            else:
                c_lean_champ = c_macro_champ["prog"]
                c_lean_eval = code_adapt(c_macro_champ)
                c_via = "macro"
            wire_code()
            c_micro_short = top3_shortlist(
                c_micro_adapted,
                lambda v: code_rank_profit(v),
                lambda v: v["prog"])
            c_micro_t = _run_tournament(
                code_pred_micro, code_pred_macro,
                _lookup_eval({_key_of(c): e for c, e in c_micro_short}),
                code_measured_best, "code",
                code_base, [c for c, _ in c_micro_short], "fat",
                label=f"{label}-s{seed}-r{rno}-code-micro")
            c_macro_short = top3_shortlist(
                c_macro_adapted,
                lambda v: code_rank_profit(v),
                lambda v: v["prog"])
            c_macro_t = _run_tournament(
                code_pred_micro, code_pred_macro,
                _lookup_eval({_key_of(c): e for c, e in c_macro_short}),
                code_measured_best, "code",
                code_base, [c for c, _ in c_macro_short], "lean",
                label=f"{label}-s{seed}-r{rno}-code-macro")
            if c_fat_eval is None:
                c_fat_eval = evaluate_code_candidate(
                    code_base, code_base,
                    label=f"{label}-s{seed}-r{rno}-code-fat")
                c_fat_eval["profit"] = None
                c_lean_eval = c_fat_eval
            c_lean_profit = (c_macro_champ["profit"]
                             if c_macro_champ is not None else None)
            c_lean_avg = (c_macro_champ["avg_cost"]
                          if c_macro_champ is not None else None)
            if train and "code" in train_domains:
                if c_micro_t["train_record"] is not None:
                    policy_micro.train([c_micro_t["train_record"]])
                if c_macro_t["train_record"] is not None:
                    policy_macro.train([c_macro_t["train_record"]])
            c_fat_pf = market_price_features(
                c_fat_champ, code_base, "code", market=code_market,
                bank=None)
            c_lean_pf = market_price_features(
                c_lean_champ, code_base, "code", market=code_market,
                bank=None)
            records.append({
                "round": rno, "domain": "code", "seed": seed,
                "base_in": code_base,
                "micro": c_micro_t, "fat_champ": c_fat_champ,
                "fat_eval": c_fat_eval,
                "macro": c_macro_t, "lean_champ": c_lean_champ,
                "lean_eval": c_lean_eval,
                "lean_profit": c_lean_profit,
                "lean_avg_cost": c_lean_avg,
                "fat_price_features": c_fat_pf,
                "lean_price_features": c_lean_pf,
                "market_snapshot": code_market.snapshot(),
                "bank_snapshot": code_bank.snapshot(),
                "loop": {
                    "micro_variants": len(c_vars),
                    "micro_eligible": sum(1 for v in c_micro_adapted
                                          if v["gate_pass"]),
                    "macro_variants": len(c_macro_vars),
                    "macro_eligible": sum(1 for v in c_macro_adapted
                                          if v["gate_pass"]),
                    "micro_champ_profit": (c_micro_champ["profit"]
                                           if c_micro_champ is not None
                                           else None),
                    "macro_champ_profit": c_lean_profit,
                    "crunch": c_crunch,
                    "advanced_via": c_via,
                    "recordings": _c_mrec + _c_mrec_macro,
                    "recordings_micro": _c_mrec,
                    "recordings_macro": _c_mrec_macro,
                    "loop_bank_size": len(code_bank),
                    "loop_bank": code_bank.snapshot(),
                    "simplify_banked": code_simplify_bank.banked_names(),
                },
            })
            code_base = c_lean_champ

            # ================= CALCULUS round (shipped loop, v2) =================
            # v2: micro/macro evaluate WITHOUT recording (prices are
            # pure reads; only the phase champion is recorded, once);
            # crunch tries short prefixes + sliding windows over the
            # whole micro batch (crunch_calc_champ_v2 takes the
            # micro variants, not just the champion) and banks up to
            # 2 per round; bounty rescaled x7 (one unit per CALC
            # probe), gate unchanged. Macro gate still 0/12
            # standalone, so the macro champion stays None.
            with _own_macros_only(calc_bank.entries):
                k_vars, k_micro_champ, _k_mrec = calc_micro(
                    calc_base, calc_probes, rng_calc, rno, calc_bank,
                    calc_market)
            k_micro_adapted = [calc_adapt(v) for v in k_vars]
            if k_micro_champ is None:
                k_crunch = {"name": None, "names": [],
                            "reason": "no micro champion",
                            "candidate": None, "fire_rate": None,
                            "punch": None, "tried": 0, "passed": 0}
                k_fat_champ, k_fat_eval = calc_base, None
            else:
                k_crunch = crunch_calc_champ_v2(k_micro_champ, k_vars,
                                                calc_probes, calc_bank, rno)
                k_fat_champ = tuple(k_micro_champ["seq"])
                k_fat_eval = calc_adapt(k_micro_champ)
            k_macro_base = (tuple(k_micro_champ["seq"])
                            if k_micro_champ is not None else calc_base)
            k_macro_vars, k_macro_champ, _k_best, _k_mrec_macro = calc_macro(
                calc_probes, calc_bank, calc_market, k_macro_base)
            k_macro_adapted = [calc_adapt(v) for v in k_macro_vars]
            if k_macro_champ is None:
                k_lean_champ, k_lean_eval = k_fat_champ, k_fat_eval
                k_via = ("micro-fallback"
                         if k_micro_champ is not None else "none")
            else:
                k_lean_champ = tuple(k_macro_champ["seq"])
                k_lean_eval = calc_adapt(k_macro_champ)
                k_via = "macro"
            wire_calc()
            k_micro_short = top3_shortlist(
                k_micro_adapted,
                lambda v: (-v["profit"], -v["calc_score"], len(v["seq"])),
                lambda v: tuple(v["seq"]))
            k_micro_t = _run_tournament(
                calc_pred_micro, calc_pred_macro,
                _lookup_eval({c: e for c, e in k_micro_short}),
                calc_measured_best, "calculus",
                calc_base, [c for c, _ in k_micro_short], "fat",
                label=f"{label}-s{seed}-r{rno}-calc-micro")
            k_macro_short = top3_shortlist(
                k_macro_adapted,
                lambda v: (-v["profit"], -v["calc_score"], len(v["seq"])),
                lambda v: tuple(v["seq"]))
            k_macro_t = _run_tournament(
                calc_pred_micro, calc_pred_macro,
                _lookup_eval({c: e for c, e in k_macro_short}),
                calc_measured_best, "calculus",
                k_fat_champ, [c for c, _ in k_macro_short], "lean",
                label=f"{label}-s{seed}-r{rno}-calc-macro")
            if k_fat_eval is None:
                k_fat_eval = evaluate_calc_candidate(
                    calc_base, calc_base, calc_probes,
                    label=f"{label}-s{seed}-r{rno}-calc-fat")
                k_fat_eval["profit"] = None
                k_lean_eval = k_fat_eval
            k_lean_profit = (k_macro_champ["profit"]
                             if k_macro_champ is not None else None)
            k_lean_avg = (k_macro_champ["avg_cost"]
                          if k_macro_champ is not None else None)
            if train and "calculus" in train_domains:
                if k_micro_t["train_record"] is not None:
                    policy_micro.train([k_micro_t["train_record"]])
                if k_macro_t["train_record"] is not None:
                    policy_macro.train([k_macro_t["train_record"]])
            k_fat_pf = market_price_features(
                k_fat_champ, calc_base, "calculus", market=calc_market,
                bank=calc_bank)
            k_lean_pf = market_price_features(
                k_lean_champ, k_fat_champ, "calculus", market=calc_market,
                bank=calc_bank)
            records.append({
                "round": rno, "domain": "calculus", "seed": seed,
                "base_in": calc_base,
                "micro": k_micro_t, "fat_champ": k_fat_champ,
                "fat_eval": k_fat_eval,
                "macro": k_macro_t, "lean_champ": k_lean_champ,
                "lean_eval": k_lean_eval,
                "lean_profit": k_lean_profit,
                "lean_avg_cost": k_lean_avg,
                "fat_price_features": k_fat_pf,
                "lean_price_features": k_lean_pf,
                "market_snapshot": calc_market.snapshot(),
                "bank_snapshot": calc_bank.snapshot(),
                "loop": {
                    "micro_variants": len(k_vars),
                    "micro_eligible": sum(1 for v in k_micro_adapted
                                          if v["gate_pass"]),
                    "macro_variants": len(k_macro_vars),
                    "macro_eligible": sum(1 for v in k_macro_adapted
                                          if v["gate_pass"]),
                    "micro_champ_profit": (k_micro_champ["profit"]
                                           if k_micro_champ is not None
                                           else None),
                    "macro_champ_profit": k_lean_profit,
                    "macro_profit_best": (_k_best["seq"][0]
                                          if _k_best is not None else None),
                    "macro_profit_best_profit": (_k_best["profit"]
                                                 if _k_best is not None
                                                 else None),
                    "crunch": k_crunch,
                    "advanced_via": k_via,
                    "recordings": _k_mrec + _k_mrec_macro,
                    "recordings_micro": _k_mrec,
                    "recordings_macro": _k_mrec_macro,
                    "loop_bank_size": len(calc_bank.entries),
                    "loop_bank": calc_bank.snapshot(),
                },
            })
            calc_base = k_lean_champ

            # ================= PHYSICS round (shipped loop, v2) =================
            # v2: micro/macro evaluate WITHOUT recording (prices are
            # pure reads); the caller records ONLY the adopted
            # champions (micro champ, then macro champ unless it is
            # the fat pad, already recorded as the micro champ).
            # crunch_v2 searches short combos across ALL micro
            # variants (not just the champion) and registers each
            # newly banked PHYS name into mutation.VOCAB (FIX 1b —
            # undone in the cycle finally via restore_vocab).
            # macro_phase_v2 evaluates the ABC lean candidates
            # (drop-one variants + one banked single) alongside
            # the v1 single-macro set (FIX 4 — without it the lean
            # gate stays 0/12); its 4th return is the per-candidate
            # kind map, kept only as the champ-kind diagnostic.
            with _own_macros_only(phys_bank.entries):
                p_vars, p_micro_champ = phys_micro(phys_base, phys_probes,
                                                   phys_expected, rng_phys,
                                                   rno, phys_market)
            p_micro_adapted = [phys_adapt(v) for v in p_vars]
            _p_rec = 0
            if p_micro_champ is None:
                p_crunch = {"name": None, "reason": "no micro champion",
                            "candidate": None, "fire_rate": None,
                            "punch": None, "evicted": [], "tried": 0,
                            "verifying": 0, "best_candidate": None,
                            "refused_before_success": [],
                            "champ_long_prefix": {"candidate": None,
                                                  "fire_rate": None,
                                                  "punch": None}}
                p_fat_champ, p_fat_eval, p_fat_vec = phys_base, None, None
            else:
                # FIX 2: record ONLY the adopted micro champion.
                phys_market.record(tuple(p_micro_champ["seq"]))
                _p_rec += 1
                p_crunch = phys_crunch_v2(p_vars, p_micro_champ,
                                          phys_probes, phys_bank, rno)
                p_fat_champ = tuple(p_micro_champ["seq"])
                p_fat_eval = phys_adapt(p_micro_champ)
                p_fat_vec = p_micro_champ["vector"]
            if p_fat_vec is None:
                p_fat_vec = phys_complexity_vector(phys_base, phys_probes,
                                                   phys_expected)
            p_macro_vars, p_macro_champ, _p_pareto, _p_kinds = phys_macro(
                phys_probes, phys_expected, phys_bank, phys_market,
                p_fat_champ, p_fat_vec)
            if p_macro_champ is not None:
                # FIX 2: record ONLY the adopted macro champion —
                # unless it is the fat pad, already recorded above
                # as this round's micro champ.
                if tuple(p_macro_champ["seq"]) != tuple(p_fat_champ):
                    phys_market.record(tuple(p_macro_champ["seq"]))
                    _p_rec += 1
            p_macro_adapted = [phys_adapt(v) for v in p_macro_vars]
            if p_macro_champ is None:
                p_lean_champ, p_lean_eval = p_fat_champ, p_fat_eval
                p_via = ("micro-fallback"
                         if p_micro_champ is not None else "none")
            else:
                p_lean_champ = tuple(p_macro_champ["seq"])
                p_lean_eval = phys_adapt(p_macro_champ)
                p_via = "macro"
            wire_phys()
            p_micro_short = top3_shortlist(
                p_micro_adapted, phys_rank_profit,
                lambda v: tuple(v["seq"]))
            p_micro_t = _run_tournament(
                phys_pred_micro, phys_pred_macro,
                _lookup_eval({c: e for c, e in p_micro_short}),
                phys_measured_best, "physics",
                phys_base, [c for c, _ in p_micro_short], "fat",
                label=f"{label}-s{seed}-r{rno}-phys-micro")
            p_macro_short = top3_shortlist(
                p_macro_adapted, phys_rank_profit,
                lambda v: tuple(v["seq"]))
            p_macro_t = _run_tournament(
                phys_pred_micro, phys_pred_macro,
                _lookup_eval({c: e for c, e in p_macro_short}),
                phys_measured_best, "physics",
                p_fat_champ, [c for c, _ in p_macro_short], "lean",
                label=f"{label}-s{seed}-r{rno}-phys-macro")
            if p_fat_eval is None:
                p_fat_eval = evaluate_phys_candidate(
                    phys_base, phys_probes, phys_expected,
                    label=f"{label}-s{seed}-r{rno}-phys-fat")
                p_fat_eval["profit"] = None
                p_lean_eval = p_fat_eval
            p_lean_profit = (p_macro_champ["profit"]
                             if p_macro_champ is not None else None)
            p_lean_avg = (p_macro_champ["avg_cost"]
                          if p_macro_champ is not None else None)
            if train and "physics" in train_domains:
                if p_micro_t["train_record"] is not None:
                    policy_micro.train([p_micro_t["train_record"]])
                if p_macro_t["train_record"] is not None:
                    policy_macro.train([p_macro_t["train_record"]])
            p_fat_pf = market_price_features(
                p_fat_champ, phys_base, "physics", market=phys_market,
                bank=phys_bank)
            p_lean_pf = market_price_features(
                p_lean_champ, p_fat_champ, "physics", market=phys_market,
                bank=phys_bank)
            records.append({
                "round": rno, "domain": "physics", "seed": seed,
                "base_in": phys_base,
                "micro": p_micro_t, "fat_champ": p_fat_champ,
                "fat_eval": p_fat_eval,
                "macro": p_macro_t, "lean_champ": p_lean_champ,
                "lean_eval": p_lean_eval,
                "lean_profit": p_lean_profit,
                "lean_avg_cost": p_lean_avg,
                "fat_price_features": p_fat_pf,
                "lean_price_features": p_lean_pf,
                "market_snapshot": phys_market.snapshot(),
                "bank_snapshot": phys_bank.snapshot(),
                "loop": {
                    "micro_variants": len(p_vars),
                    "micro_eligible": sum(1 for v in p_micro_adapted
                                          if v["gate_pass"]),
                    "macro_variants": len(p_macro_vars),
                    "macro_eligible": sum(1 for v in p_macro_adapted
                                          if v["gate_pass"]),
                    "micro_champ_profit": (p_micro_champ["profit"]
                                           if p_micro_champ is not None
                                           else None),
                    "macro_champ_profit": p_lean_profit,
                    "crunch": p_crunch,
                    "advanced_via": p_via,
                    "recordings": _p_rec,
                    "macro_champ_kind": (_p_kinds.get(
                        tuple(p_macro_champ["seq"]))
                        if p_macro_champ is not None else None),
                    "loop_bank_size": len(phys_bank.entries),
                    "loop_bank": phys_bank.snapshot(),
                },
            })
            phys_base = p_lean_champ
        return records
    finally:
        # The cycle owns the calc/phys/math banks for the run: their
        # entries live in the global MACROS and must not leak into
        # later runs (same lifecycle as the market cycle). The
        # physics bank's VOCAB registrations (FIX 1b) are undone
        # here too, so a later cycle's generate_batch cannot
        # validate a PHYS name whose MACROS definition is gone.
        calc_bank.uninstall()
        phys_bank.uninstall()
        math_bank.uninstall()
        phys_restore_vocab()
