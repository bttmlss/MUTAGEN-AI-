# Mutagen Protocol

Design protocol for the restart build. This states the settled design.
The implementation is being built in `~/workspace/anchorforge/restart/`;
its build record will be the Restart section of `ABC-PROTOCOL.md` and the
builder's report. Where this protocol and the implementation disagree,
the implementation's stated definitions are what was actually built, and
Adrian judges them.

## 1. What Mutagen is

Mutagen is a program that looks at its clone and transforms it. It is
the restart of the AnchorForge program: the same micro/macro trials and
a simplified bounty, the rivalry system dropped — but the object
changes. The model no longer transforms the task's algebra expression.
It transforms its own core function.

## 2. The object: the mutation function

- A mutation function is a first-class object in the program. It is
  algebra-heavy: it does real multi-step algebraic transformation work
  on a clone, not a one-parameter nudge.
- Two levels, kept distinct:
  - Level 1: a mutation function M transforms a clone C into C'.
  - Level 2: trials produce variants M1, M2, ... by applying PEMDAS
    mixes to M itself. The trials iterate ON the mutation function.
    The variants are the "parallel equations."
- The system previously had no mutation function as an object
  (mutations were implicit in recipe candidates and weight scalings).
  Mutagen adds it.

## 3. Operations: same PEMDAS, new object

- The operation set started as the same PEMDAS moves as before
  (the 7 single moves plus MACRO2 and MACRO3 as the mixing
  vocabulary). It has since been expanded — see "Lexicon first batch
  (2026-11-05)" below.
- What changes is the object they operate on: mixes of PEMDAS
  operations are applied to the mutation function to generate parallel
  variants.

## 4. MICRO (sandbox)

- A → B: the A-Doctor operates on MANY PARALLEL mutation functions
  (mix and match).
- B → C: the B-Doctor sees which in the pool survives, by testing if
  they MAKE BETTER DOCTORS.
- Once the B-Doctor has a successor (or many), each moves into the
  MACRO.
- Micro chain: a → b → c, with a failure loop from b back to a.

## 5. MACRO (real time)

- The champions of the micro are EACH MUTATED to see which one wins
  again.
- Then LOOP once you have 1 CHAMPION.
- Macro chain: A → B → C, with a failure loop from B back to A and a
  dashed success loop from C back to A.
- Key link: micro C drops into macro B — micro C basically IS macro
  B. The sandbox output joins the real-time chain at B, not at A, and
  not as a fresh macro chain.

## 6. Yardstick: forward + alive (no exams)

- There are no exams in Mutagen. What passes a model is "if it can
  move forward."
- Mutagen's models are TRANSFORMATION models. Pass = the model keeps
  transforming AND those transformations don't kill the model.
  Fail = it stops transforming, or its transformations kill it.
- "Makes better doctors" means: doctors built on a variant keep moving
  forward without dying. "Better" is forward-plus-alive, not a score.
- Forward and kill have operational definitions in the implementation
  (stated by the builder, judged by Adrian): forward = produces new
  distinct transformations over successive steps rather than stalling
  or repeating; kill = breaks the model — invalid output, collapse to
  no-op, inability to continue transforming. Negative controls prove
  both detectors: a deliberately stalled variant must fail forward; a
  deliberately breaking variant must fail kill.

## 7. Bounty: count only

- Bounty = a count of complex transformations (of the mutation
  function) that move forward and don't kill the model.
- The ledger is a PROGRESS RECORD (counts over cycles / trajectory),
  not a verdict.
- "Complex" is defined explicitly in the implementation.
- No fines, no got-beat burns, no interest — that machinery was tied
  to problems and stages and does not transfer.

## 8. Rivalry: dropped

- No separate rivalry system. No twin lineages, no rivalry ledger
  verdict.
- Competition lives where the sketch puts it: B-Doctor survival
  selection + macro champion re-competition ("which one wins again").
- A head-to-head between two different starting mutation functions is
  a specific experiment to run later, not a permanent system.

## 9. No training pool, no exam

- Mutagen does not depend on a training pool and has no exam. (The old
  4000-problem pool is exhausted and is not reused as a dependency.)
- If the implementation needs sample material to exercise
  transformations, it constructs a minimal disclosed synthetic set —
  never the old pool, never an exam.

## 10. Judgment: after a few cycles

- A model is judged after a few cycles, not off the rip: single-cycle
  results are too noisy, and doctoring skill needs another generation
  to show.
- Keep rerolling — new variations with fresh randomness, never
  replaying a dead end — until a JACKPOT (breakthrough improvement) or
  at least SNACK MONEY (modest real gains).
- A dead end is declared only when the doctor straight-up STOPS
  TRANSFORMING IN GENERAL across a few cycles. Dead ends are kept on
  record (failure map); the response is to branch and reroll, never to
  destructively roll back.
- The system never declares jackpot or snack money. That judgment is
  Adrian's.

## 11. Standing criteria

- With each cycle, the Doc must get BETTER AT BEING A DOCTOR —
  measured under this protocol as: doctors built on the winning
  variant keep moving forward without dying, generation after
  generation.
- The operation vocabulary was expanded 2026-11-05 (lexicon first
  batch — see below); further operations can be added later.

## 12. Status

- Build authorized 2026-11-03 ("can you build it?"). Builder working
  in `~/workspace/anchorforge/restart/`. Deliverable: operational
  definitions + smoke tests (including forward/kill negative controls)
  + ONE demo micro→macro pass ending in 1 champion with the loop-back
  demonstrated.

## Fast path adoption (2026-11-05)

Adopted from Claude's NX package (verified here first): fastmoves.py (bit-identical fast path for applying move sequences) and caching in expr.py (cached hashes + cached normalize/render/node_count/depth). Verified in place: 400 golden traces reproduce with 0 mismatches on both paths, 300 random sequences identical between fast and original, original smoke test 25/25. Speedup measured 6.5x on 200 random 12-move traces. Nothing else from NX adopted: no skip rule, no novelty selection, no QD elites. The yardstick and the loop are unchanged. Old expr.py kept at anchorforge/claude_nx/adopt/expr.py.before-fastpath; pure backup untouched.

## Lexicon first batch (2026-11-05)

Adrian's direction: more complex operations — a whole math lexicon, not
just macros of PEMDAS. First batch built and verified in
`~/workspace/anchorforge/restart/` (moves.py + fastmoves.py, with
snapshots moves.py.before-lexicon and fastmoves.py.before-lexicon;
pure backup untouched; Claude's NX package untouched):

- 4 new primitives, appended to MOVE_ORDER after ADD_CANCEL:
  DIFF_SQUARES (a² − b² → (a−b)(a+b)), SUM_CUBES
  (a³ + b³ → (a+b)(a² − ab + b²)), DIFF_CUBES
  (a³ − b³ → (a−b)(a² + ab + b²)), FACTOR_QUADRATIC
  (x² + bx + c → (x+r)(x+s), integer r, s). Integer coefficients only.
- 3 new macros from the winning sequences: MACRO4 = (EXPAND_POW,
  DISTRIBUTE, DISTRIBUTE), MACRO5 = (DISTRIBUTE, FACTOR),
  MACRO6 = (FACTOR, COLLECT).
- VOCAB is now 11 singles + 5 macros = 16. The fast path mirrors the
  four new apply branches, verified bit-identical (20 traces, fast ==
  slow, value preserved). New test file restart/test_lexicon.py, 10/10.
  Smoke 25/25 after updating its stale hardcoded 9-item vocabulary to
  use VOCAB. COMPLETE_SQUARE deferred to a later batch (even-
  coefficient restriction, fiddliest construction).
- Loop-dynamics finding: the new primitives are available but rarely
  exercised by the standard loop. M0-derived variants lead with
  EXPAND_POW, which dismantles the power patterns the new identities
  need before they are reached, and the new primitives are 4/16 of
  VOCAB with one edit per variant. A loop run only showed new
  primitives with a base variant leading with SUM_CUBES. This bears on
  whether the lexicon actually gets used — the open next question is
  whether to change how variants are generated so the new tools get
  picked up. Not yet decided or built. The yardstick and the loop are
  unchanged.
- Lexicon line (2026-11-05, 2 rounds/line, SYNTH probe admitting the
  new moves): lexicon line 39 vs M0 line 23 bounty; 119 vs 42 distinct
  forms; lexicon champion distinct 10 vs 7; factored quadratic in
  exactly 1 lexicon form, 0 M0. But the gain is mostly SUM_CUBES;
  FACTOR_QUADRATIC's product is a single instance; DIFF_SQUARES and
  DIFF_CUBES never fired. Neither champion crossed (both 0/5 on
  E0/E1/E2). Verdict: lexicon buys something at home, not generality —
  qualified win, not a null, not a breakthrough. Small run (2 rounds,
  one probe, one seed each).
- Hostile probe + design B (2026-11-05): no clean kill-based hostile
  probe exists (best M0 kill rate 3/10; M0 mostly stalls, not dies);
  C6b ((u²+5u+6)⁴ + filler, N=142) is a clean GATE wall (M0 0/10,
  FQ_first 10/10) but not a kill wall; kill limits unchanged (nodes
  200, depth 20). Design B (least bounty among gate-passers, 7 probes
  incl. C6b, 498 variants): gate-passers 21/498, all in one run M0-11;
  final champion (EXPAND_POW, SPLIT_COEFF), len 2, bounty 0, crossed
  all 7 probes 5/5, distinct exactly 3 on every probe (independently
  verified) — most compact champion in program history, but thinnest
  possible (complex False, bounty 0) and fragile (1/6 runs). The wall
  did NOT force new tools: champions use only old moves (survived by
  dropping DISTRIBUTE); the 2 gate-passers with new primitives have
  bounty 7 (max), so least-bounty passed them over — least bounty and
  new-tool use pull in opposite directions.
- Raised bar + many equations (2026-11-05): 21 probes, gate = complex
  on EVERY probe, no kill. Gate-passers 0/499; the bar blocked the
  simple champion as intended (complex 0, bounty 0) but blocked
  everything else too — no new champion; closest is (EXPAND_POW,
  SPLIT_COEFF, COLLECT), len 3, complex 20/21, blocked only by HELD8.
  The wall IS felt (150/499 killed, 30%, kill rate rises with length)
  but every kill is on C6b alone — the other 20 probes kill nobody;
  the gate is blocked by exactly two probes (C6b complex 8/499,
  HELD8 complex 9/499; no variant complex on both). The search never
  got wild (max len 10) because with no champion the bases stay short.
- Claude macro-bank + speed-up package (2026-11-05, verified): the
  package holds. Speed-up is real and behavior-preserving (4–10×;
  measured 9.4× on run_design_b, 6.8× on run_raised_bar; outputs
  byte-identical; test_opt.py 8/8). Real catch: the Nov 5 fast-path
  adoption never reached the loop — restart's MutationFunction.apply
  still calls the slow apply_sequence; Claude's one-line fix is the
  first thing that actually turns it on. Macro bank: bigger combos
  (bank ~8.6 singles vs stock max 3) but NO generalization gain
  (held pass bank 0.795 vs base 0.840, within noise for n=5);
  banked combos fire densely 44% held-out, 3% on C6b. Weaknesses:
  bank is borderline (38/40 at exactly the 0.5 verification floor);
  padding leak is 65% of banked combos, BANK1 itself contains
  ADD_CANCEL. Speed-up ADOPTED 2026-11-05 (Adrian's tap): expr.py,
  fastmoves.py, mutation.py copied from Claude's package into restart
  (snapshots .before-speedup saved); verified in place — smoke 25/25,
  lexicon 10/10, test_opt 8/8, design-B runner byte-identical. Macro
  bank ADOPTED 2026-11-05 (Adrian tapped 'Build it'): Claude's
  macro_bank.py, run_macro_bank.py, test_macro_bank.py,
  summarize_mb.py + results installed into restart; verified in
  place — test_macro_bank 16/16, full 5-seed run reproduces the
  package results byte-identically. No existing restart file modified.
- Crunch run (2026-11-05): micro free, macro = single crunched
  macro. Progression is real and saturates: in 8/10 runs crunched
  macros grow 4→5→6→7 then stop (fixed point — double the macro,
  add one EXPAND_POW; the dense prefix of doubled CRUNCH4 is CRUNCH4
  itself). Micros use a CRUNCH item in 41/59 rounds (69%): longer
  (9.6 vs 5.6 singles) and more punch (26.4 vs 19.7) but bounty 0.00
  (vs 1.94) because doublings use one op type and complex needs two
  — the least-bounty rule selects for exactly that. Longer macros
  transfer worse (held-fire 0.48→0.26→0.07→0.03 as length 4→7);
  final CRUNCH4 fires 5% held-out, 0% on C6b; held pass 0.775 (no
  gain). YARDSTICK (load-bearing): a single-macro sequence has
  exactly 1 op type in the ORIGINAL sequence (detectors.py
  types=set(seq)), and COMPLEX needs ≥2 types, so a single macro can
  NEVER be complex or earn bounty — the macro phase is ranked by
  punch, not bounty.
- Graded bounty (2026-11-05, Adrian's change): alive-but-simple now
  earns 0.5 (complex=1, simple-but-alive=0.5, dead/not-forward=0) —
  detectors.py BOUNTY_PER_SIMPLE=0.5. The design-B and raised-bar
  runners had an int() cast that truncated 0.5 to 0, so the cast was
  removed from the bounty field (they now use the float); the
  macro-bank and crunch runners already used the float. Tests updated
  to the new rule (smoke 2 assertions, golden_new.json regenerated —
  76 bounty values 0→0.5, golden_hashes_new.json re-baselined);
  all suites pass. Design-B champions unchanged; the (EXPAND_POW,
  SPLIT_COEFF) champion's total bounty is now 3.5 (was 0).
- Re-runs under the graded bounty (2026-11-05, his go): macro-bank
  bounty means rose (base 0.2→3.1, gate 3.0→4.5, bank 2.4→4.2) but
  final champions unchanged (0/5 seeds in every arm), held pass
  unchanged (0.840/0.775/0.795), held macro-fires unchanged, bank
  max len unchanged (8.6). Crunch: banks identical, final macro
  champions identical, held pass 0.775 all 10 runs, macro-fires
  identical; macro-phase champ bounty now 3.0 every round (was 0)
  but ranking still reduces to punch, so champions unchanged.
  Raised-bar: gate-passers still 0/499, max complex still 20, best
  variant still (EXPAND_POW, SPLIT_COEFF, COLLECT) len 3 complex
  20/21; small population shifts (kills 150→156, one variant
  seq_len 11-20). Net: the graded bounty changed the scores, not
  the selection or the generalization.
- Bank-eviction bug + fix (2026-11-05): the 10-round macro-bank run
  crashed with KeyError 'BANK1' — the bank cap is 8, and when full,
  adding a new macro evicted the worst one by popping it from the
  global MACROS dict, but the champion/base still referenced it.
  Fix in macro_bank.py: eviction (_remove) now drops only from the
  live bank entries and KEEPS the definition in MACROS so existing
  sequences still evaluate; uninstall() cleans up every name the
  bank ever added (tracked in _all). All suites pass after the fix.
- 10-round macro-bank run (2026-11-05, his go, 5 seeds x 3 arms):
  champions got much longer but bounty and held-out stayed flat —
  bank arm exp_len 13.4->25.6, gate 15.0->25.4, yet bounty flat
  (base 3.1, gate 4.5, bank 4.2 from round 3 onward) and held pass
  flat (0.840->0.860, 0.775->0.775, 0.795->0.815, within noise);
  held macro-fires unchanged; bank max len 8.6->9.0, entries still
  at the cap of 8 (full, evicting). Verdict: more rounds = longer,
  not more general — the bounty saturates while length keeps growing.
- Marketplace (2026-11-05, his go, his rule: prices move, spammed
  moves cost MORE — backwards from the first description): BUILT
  and run. marketplace.py (BASE 1.0, STEP 0.05/use; price = base +
  uses*step; variant cost = AVERAGE price of its original-sequence
  items; profit = bounty - avg_cost; ranking profit DESC, then
  punch DESC, then fewer items) + run_marketplace.py (bank-arm
  loop, 5 seeds x 6 rounds, same gate/banking as the macro-bank
  bank arm). Fix during build: my runner first used min_fire 0.8
  so nothing banked; corrected to 0.5 to match the macro-bank
  rule. RESULT vs macro-bank bank arm: bounty UP (5.7 vs 4.2 — 4/5
  champs at the max 6); held macro-fires UP (0.705 vs 0.495);
  champions slightly more diverse (5.8 vs 5.0 distinct items);
  bank max len 7.2 vs 8.6. BUT held pass UNCHANGED (0.775 vs
  0.795) and champions LONGER (exp_len 20.0 vs 13.4). Prices moved
  as designed (MACRO3/EXPAND_POW/DISTRIBUTE most expensive;
  FACTOR_QUADRATIC/DIFF_SQUARES/DIFF_CUBES cheapest). Verdict:
  partial win — bounty and macro transfer up, but no held-out
  generalization gain; the model still does not transform unseen
  shapes better, and it still gets longer.
- Correction (2026-11-05, his call — Muse owned the error): more
  bounty is NOT good. The program optimizes for LEAST bounty
  (design B); Muse wrongly framed the profit-run bounty rise
  (5.7 vs 4.2) as a win.
- Marketplace-crunch (2026-11-05, his two directions): (1)
  inflation up — PRICE_STEP 0.05->0.2, prices rise 4x faster;
  (2) ranking changed to LEAST TOTAL (bounty + avg_cost, ASC)
  with the crunch structure (micro free -> crunch -> single-macro
  phase only), so the champion is a single macro at the least
  total. RESULT vs original crunch (10 runs each): macro bounty
  at the floor in both (3.0); micro bounty converges to 3.0 by R3
  in both; held pass UNCHANGED (0.775 vs 0.775); held macro-fires
  slightly higher (0.255 vs 0.193, driven by more MACRO3 champs,
  3 vs 1 — MACRO3 fires 0.78 held-out, CRUNCH4 ~0.00-0.05); bank
  entries identical (3.4); final champs CRUNCH4 6/10 (vs 8/10),
  MACRO3 3/10 (vs 1/10). Macro total rises over rounds
  (4.36->5.40) because avg_cost rises with the faster inflation
  while bounty stays at the 3.0 floor; CRUNCH4 is cheapest (total
  4.2) vs MACRO3 (total 7.4). Verdict: the least-bounty goal is
  met (bounty at the 3.0 floor) and the inflation bites, but the
  champions and the held-out generalization are essentially the
  same as the crunch — the marketplace changed the ranking and the
  prices, not the outcome.
- 50-round marketplace-crunch (2026-11-05, his go: "run it for more
  cycles until something breaks"): 2 lines x 5 seeds x 50 rounds
  (500 rounds, 16.2s), NO CRASH. Held pass IMPROVED in 4/10 runs
  (0.78->0.88; mean 0.775->0.815) — the first time more rounds
  helped generalization, but not consistent (6/10 stayed 0.78).
  Macro bounty stayed at the floor 3.0 in all runs. Macro total
  rose (4.36->~6-12) because avg_cost rose with the faster
  inflation while bounty stayed at 3.0 — cost now dominates the
  ranking, effectively "cheapest macro wins." Prices got very high
  (CRUNCH3 22.6, MACRO3 20.8; cheapest DIFF_SQUARES 2.6). CRUNCH
  numbers kept growing to CRUNCH18; bank at cap 8 in all runs,
  churning — the model keeps banking NEW macros because the old
  ones price themselves out (forced novelty). But the newer macros
  transfer worse: CRUNCH15/CRUNCH18 macro_fires 0.00, vs CRUNCH9
  0.25-0.57 and MACRO3 0.78. Micro bounty did NOT stay at the
  floor — it fluctuated 3.0-4.65 in later rounds. One break: 1
  round in 500 had NO micro champion (a stall; macro phase never
  failed). Verdict: nothing crashed, but the cost has taken over
  the ranking, the bank churns on forced novelty, and the newest
  macros do not transfer; the held-pass gain in 4/10 runs is the
  one positive, and it is partial.
  CORRECTION (2026-11-06, checked straight from the results file, no
  new run — full write-up restart/marketplace_50round_followup.md):
  the gain is weaker than it looks — seed noise, not a trend. The
  "10 runs" are really 7 distinct runs (on seeds 22, 33, 55 the m0
  and l0 lines produce identical champions, banks, and held-out
  scores every round — advancement is always via the single-macro
  champion from the shared stock+bank pool, so once banks align the
  starting base is forgotten and the lines merge). So "4 of 10
  improved" is really 3 distinct improved runs out of 7 (seed 22
  once, l0/11, l0/44). The improvement is 4 traces out of 40
  (held-out 8 probes x 5 repeats; 0.775 = 31/40, 0.875 = 35/40). No
  scouter metric separates the improvers (four tested: efficiency,
  bank breadth, champ macro-fires, new-primitive use — all overlap
  or flat). Zero new-primitive use anywhere (no bank combo contains
  DIFF_SQUARES, DIFF_CUBES, SUM_CUBES or FACTOR_QUADRATIC); bank
  C6b wall fire 0.00 everywhere; every final champion born rounds
  40-48 and won immediately. One stall confirmed (exactly 1/500
  rounds, l0 seed 22 round 1, rescued by MACRO3). The duplication
  flaw affects every marketplace run on this design, including the
  gate-loosen ladder numbers. Open call (his decision, not
  launched): (1) re-test the gain on a fresh held-out set, or (2)
  fix the duplication first (separate banks/prices per line) so "2
  lines x 5 seeds" actually yields 10 independent runs.
- Batch 2 lexicon (2026-11-05, his call — "start over with more
  operations," the spicier fire): POW_PRODUCT ((ab)^n -> a^n·b^n)
  + POW_POW ((a^m)^n -> a^(m·n), capped at m·n <= MAX_EXP 4 so it
  never kills) + MACRO7 (POW_PRODUCT, DISTRIBUTE) + MACRO8
  (POW_POW, EXPAND_POW); VOCAB 16->20 (13 singles + 7 macros).
  Verified: test_lexicon2 7/7, smoke 25/25, lexicon 10/10,
  test_opt 8/8 (golden loops re-baselined for VOCAB 20; 600 traces
  0 mismatches). Fresh 6-round marketplace-crunch with VOCAB 20:
  held pass UNCHANGED (0.775 vs 0.775); macro bounty still at
  floor 3.0; macro-fires UP (0.497 vs 0.255) because champions
  shifted to stock macros (MACRO4 7/10, MACRO2 1/10) that transfer
  well, not because of the new moves. THE NEW MOVES WERE NEVER
  USED: 0/59 micro-champ rounds contain POW_PRODUCT/POW_POW/
  MACRO7/MACRO8, 0 final macro champs are MACRO7/8. DIAGNOSIS
  (verified): none of the 6 gate probes admit POW_PRODUCT or
  POW_POW, and neither base (M0/L0) applied to E0 admits them —
  the patterns (a power of a product, a nested power) never occur
  in the loop's equations, so the model can't use a tool it never
  encounters. Same loop-dynamics problem as Batch 1. Verdict: more
  operations alone did not make him better; the next lever is
  giving him equations that actually contain the patterns
  (probes/bases with powers of products or nested powers) or
  changing variant generation so those patterns arise — Adrian's
  call. BATCH 3 (2026-11-05, his redirect — "if they don't fit
  anywhere he's working, why force him, why not just add moves to
  the store that do fit" / "you cant force a builder to innovate
  with tools he cant use"): build moves that FIT the equations he's
  actually working on. His plan: build for what he's actually
  making as much as possible FIRST, then move on to exotic
  augmentations. Batch 3 = EXPAND_SQUARE ((a+b)^2 -> a^2+2ab+b^2,
  pattern Pow(Add,2) occurs in E0/E2) + FACTOR_SQUARE
  (a^2+2ab+b^2 -> (a+b)^2, pattern arises after expansion) +
  MACRO9/MACRO10; VOCAB 20->24. Verified: test_lexicon3 7/7,
  smoke 25/25, lexicon 10/10, lexicon2 7/7, test_opt 8/8 (golden
  loops re-baselined for VOCAB 24; 600 traces 0 mismatches). Fresh
  6-round marketplace-crunch with VOCAB 24: the new moves DID get
  used — 4/58 micro-champ rounds contain a Batch 3 move
  (FACTOR_SQUARE 2, MACRO9 1, MACRO10 1), vs 0/59 for Batch 2 —
  the "moves that fit" direction was right. BUT held pass UNCHANGED
  (0.775 vs 0.775), macro bounty still at floor 3.0, no MACRO9/
  MACRO10 won as final single-macro champion, and no banked CRUNCH
  expansion contains a Batch 3 move. Macro-fires UP (0.647 vs
  0.497) because champions are shorter/earlier CRUNCH macros and
  stock macros (MACRO4 5/10, MACRO3 3/10), not because of the Batch
  3 moves. Verdict: the moves fit and he uses them, but they don't
  make him better at unseen shapes — the yardstick is still the
  issue. SYNTH4 PROBE + 50-ROUND CYCLE (2026-11-05, his call — the
  model is a blind/cold algorithm, it only does exactly what it's
  specifically told, so the only way to get him to use a new move
  is to put the pattern in front of him in a probe; then cycle many
  times): built SYNTH4 = g*(6+5f+f^2) + (a*b)^2 + (c^2)^2 + d^3+e^3
  (21 nodes), added to the gate (now 7 probes; bounty floor 3.5,
  MACRO_MIN_PROBES stays 3). Verified POW_PRODUCT and POW_POW both
  legal on SYNTH4 and fire with value preserved. Tests all pass
  (smoke 25/25, lexicon 10/10, lexicon2 7/7, lexicon3 7/7,
  test_macro_bank 16/16, test_opt 8/8; golden_hashes re-baselined
  for moves/run_design_b/test_lexicon). 50-ROUND RUN (500 rounds,
  19.8s): THE PROBE WORKED — Batch 2 moves went from 0/59
  micro-champ rounds to 25/498 (POW_PRODUCT 14, POW_POW 4, MACRO8
  4, MACRO7 3); Batch 3 moves in 38/498. Held pass mean 0.847 (vs
  0.775 in 6-round runs), with one run at 1.00 (l0 s=11 — the first
  1.00 held pass in the program) and 5 runs at 0.88 — but the gate
  is now 7 probes and it's 50 rounds, so not a clean comparison.
  BUT Batch 2 moves did NOT become final champions (0 MACRO7/8)
  and did NOT get crunched into the bank (0/73 expansions); the
  macro phase still crowns long CRUNCH macros (CRUNCH12 4/10,
  CRUNCH9 2/10, CRUNCH19 2/10) built from the old moves.
  Macro-fires FELL to 0.125 (vs 0.647) because the long CRUNCH
  champs barely fire held-out. Macro bounty at floor 3.5; macro
  total 11.9 (cost dominates); 2/500 rounds had no micro champ.
  Verdict: the probe did its job (new tools get used in the micro
  phase now) and held pass went up, but the new moves didn't become
  champions or get banked — the macro phase still crowns old-move
  CRUNCH macros.
- REWARD-VALID-SEQUENCES FIX (2026-11-05, his call — "you read my
  mind, lets do it"): loosen the filters so a valid sequence using a
  new move survives instead of being thrown out for only firing on
  one probe. Implemented NEW_MOVES = {POW_PRODUCT, POW_POW,
  EXPAND_SQUARE, FACTOR_SQUARE} in moves.py; macro_bank.verify_combo
  lowers the fire_rate threshold to 1/7 for combos containing a new
  move (else 0.5); run_macro_bank.evaluate() lowers the macro_gate to
  >=1 probe for sequences containing a new move (else 3); run_crunch
  wired to use verify_combo's per-combo min_fire. Verified: combos
  with a new move and fire_rate 0.143 now ACCEPT (were rejected);
  no-new-move combo at 0.286 still REJECTED (targeted, not blanket);
  MACRO7/8 now pass macro_gate. Tests all pass (smoke 25/25, lexicon
  10/10, lexicon2 7/7, lexicon3 7/7, test_macro_bank 16/16, test_opt
  8/8; golden_hashes re-baselined for moves.py). 50-ROUND RUN WITH
  FIX: the fix works mechanically BUT did NOT move survival —
  micro-champ usage essentially unchanged (Batch 2: 26/498 vs 25/498;
  Batch 3: 35/498 vs 38/498), 0 banked CRUNCH expansions contain a new
  move (0/73, same as before), 0 final macro champs are new-move
  macros, final-champ distribution identical (CRUNCH12 4/10, CRUNCH9
  2/10, CRUNCH19 2/10). Held pass 0.847->0.87, driven by one run (m0
  s=11) going 0.78->1.00 (now two runs at 1.00). WHY: the binding
  constraint is the DENSE requirement (every step must change AND reach
  an unvisited form), not just the fire_rate threshold — most new-move
  combos have fire_rate 0.0 (they stall in the dense check), so lowering
  the threshold doesn't help them; and the stock new macros still fail
  the GATE as single macros (their first step stalls on most probes),
  so the macro_gate exception alone cannot crown them.
- BATCH 4 (2026-11-05, his call — "add more operations. its likely
  that the model simply didn't find it useful"): more operations that
  fit. Gap analysis found 2 patterns with no dedicated move:
  EXPAND_PRODUCT (Mul with >=2 Add factors, fully expanded in one
  step; 1 site on E1, 74 occurrences in micro-champ traces) +
  EXPAND_SQUARE_PROD (Mul with >=1 Add AND >=1 Pow(Add,2), expands
  the square and distributes the rest in one step; 1 site on E0, 536
  occurrences in micro-champ traces) + MACRO11/MACRO12; VOCAB 24->28.
  Rejected after measurement: SPLIT_SUM (normalize flattens — no-op),
  EXPAND_CUBE (0 hits), GROUP_FACTOR (0 hits), etc. Verified:
  test_lexicon4 7/7, smoke 25/25, lexicon 10/10, lexicon2 7/7,
  lexicon3 7/7, test_macro_bank 16/16, test_opt 8/8 (golden loops +
  golden_hashes re-baselined). Added EXPAND_PRODUCT +
  EXPAND_SQUARE_PROD to NEW_MOVES (fire-rate/macro-gate exception).
  50-ROUND RUN WITH VOCAB 28: the Batch 4 moves DID get used —
  39/499 micro-champ rounds (EXPAND_PRODUCT 13, MACRO12 12,
  EXPAND_SQUARE_PROD 9, MACRO11 5), the highest usage of any batch
  (Batch 2: 33/499, up from 26; Batch 3: 38/499). The model found the
  new tools useful in the micro phase. BUT held pass went DOWN
  slightly (0.835 vs 0.87; no runs at 1.00, vs two before),
  macro-fires 0.107 vs 0.13, bounty still at floor 3.5. And still 0
  banked CRUNCH expansions contain ANY new move (0/73 for Batch 2, 3,
  and 4) and 0 final macro champs are new-move macros. Champions are
  SHORTER CRUNCH macros (max CRUNCH12 vs CRUNCH19 — the new moves do
  more work per item, so sequences are shorter), but shorter did not
  mean better generalization. Verdict: more operations got used (the
  model found them useful in the micro phase), but they did not improve
  held-out generalization and still don't survive into the bank or
  become champions — the yardstick is still the issue.
- MARKET-ATTENTION ROUTER (2026-11-05, his call — "pay attention to
  the market my guy"): attention-as-sparring with the market as the
  criterion. Router rule: on each gate probe, attend to the cheapest
  macro that fires there (lowest price; ties by lowest name); a
  macro's attention score = number of probes where it is the cheapest
  firing macro; score 0 = ignored. Winner = highest attention among
  gate-passing (eligible) candidates, tie-broken by lowest total;
  all-zero falls back to lowest total. THE CUT: any banked macro with
  attention 0 in a round is evicted (being ignored is the cut).
  Verified: test_attention 12/12, smoke 25/25, test_macro_bank 16/16,
  test_opt 8/8, lexicon4 7/7. 50-ROUND RUN WITH ROUTER: it made the
  loop WORSE. Held pass FLAT at 0.78 in all 10 runs (mean 0.775 vs
  0.835 Batch 4, 0.87 new-move-fix); bank essentially EMPTY (mean 0.6
  entries, 6 total across 10 runs vs 7.3/73 in Batch 4) — the CUT
  evicts nearly every banked macro (they almost always score 0,
  because a cheaper stock macro fires on the same probes), so the bank
  never accumulates. Mean final total 24.4 vs 10.72 (champs much more
  expensive — stock MACRO3/MACRO4 won 4 runs at totals 35.3/41.1).
  Macro-fires UP (0.275 vs 0.107) but held pass DOWN — firing more on
  held-out probes did not mean passing more. Attention and gate are
  MISALIGNED: the router attends to cheap macros (MACRO5) that cannot
  gate-pass, while the actual winner often has attention 0 (round 49
  champ MACRO3 scored 0; all eligible candidates scored 0, so it fell
  to the tie-breaker). New moves still used in micro (Batch 3: 46/499,
  Batch 4: 43/499) but nothing gets banked (bank is empty). Verdict:
  the router as built hurt the loop — the CUT destroyed the bank and
  attention does not select the winner. The CUT is too aggressive
  (evicting ALL zero-attention macros every round); a softer cut (only
  at cap, or after N rounds of zero attention) is the candidate fix —
  NOT authorized. Router is still live in run_marketplace.py; snapshot
  run_marketplace.py.before-market-attention exists for a revert.
  REVERTED 2026-11-05 (his call — "lets revert it for now"):
  run_marketplace.py restored byte-identical from
  run_marketplace.py.before-market-attention (0 attention references in
  the loop); the router version is backed up at
  /tmp/run_marketplace.py.with-router.bak and attention_router.py +
  test_attention.py are preserved (still pass 12/12) but disconnected,
  so the router can be re-integrated later with a softer cut. Verified
  after revert: smoke 25/25, test_macro_bank 16/16, test_opt 8/8,
  lexicon4 7/7; 6-round run confirms the bank accumulates again (mean
  2.2 entries, up to 4 per run vs 0.6 with the router) and totals are
  back to normal (mean 6.5 vs 24.4 with the router); held pass 0.78
  (normal for a 6-round run).
- GATE LOOSEN LADDER (2026-11-05, his call — "one operation is enough
  to pass... get through the door so they can compete... if it doesn't
  do anything, it's not useful"; ladder: try L1, if not work bump to 2
  probes, then 3, then restart): loosened per-probe forward from >=3
  distinct forms to >=1 changing operation (>=2 distinct forms) and
  macro eligibility from all-probes to >=GATE_MIN_PROBES probes (single
  constant in run_macro_bank.py). LEVEL 1 (>=1 probe): held pass 0.713
  vs 0.835 old gate, TWO runs at 0.00; new moves used MASSIVELY in
  micro champs (Batch 2: 189/500 vs 33/499, Batch 3: 95 vs 38, Batch 4:
  107 vs 39) — the gate WAS blocking them from micro champs — but held
  pass DOWN and still 0 banked CRUNCH with a new move (0/44) and 0
  new-move macro champs. LEVEL 2 (>=2 probes): held pass 0.625, THREE
  runs at 0.00; new-move usage fell back (Batch 2: 38/500, Batch 3: 90,
  Batch 4: 47); still 0 banked (0/66), 0 champs. LEVEL 3 (>=3 probes):
  held pass 0.375, SIX runs at 0.00 (worst); new-move usage at baseline
  (32/27/41); still 0 banked (0/77), 0 champs. NONE WORKED — every
  level made held pass worse than the old gate (0.835), and the stricter
  the probe count the worse it got. The loosened per-probe forward lets
  THIN macros (1 changing operation) through, and thin macros don't
  generalize; the probe count doesn't fix the thinness. RESTARTED (per
  his ladder): gate reverted to the original (FORWARD_MIN_DISTINCT=3,
  all-probes gate) — detectors.py + run_macro_bank.py + golden files
  restored from .before-gate-loosen snapshots, test_gate.py removed
  (loosened versions backed up in /tmp). Verified after revert: all
  tests pass (smoke 25/25, lexicon 10/10, lexicon2 7/7, lexicon3 7/7,
  lexicon4 7/7, test_macro_bank 16/16, test_opt 8/8, test_attention
  12/12); 6-round run normal (held pass 0.78, bank accumulating,
  bounty 3.5).
- Extended lexicon test (2026-11-05, 3 probes × 3 seeds × 4 rounds):
  lexicon mean bounty 66.2 vs M0 60.4 (totals 596 vs 544), wins 6/9
  runs; forms union 1655 vs 1303. Lead is probe-dependent (wins SYNTH
  and SYNTH3, loses SYNTH2). Generated TRAIN/HELD probes admit ZERO
  new primitives (verified by enumeration) — SYNTH2/SYNTH3 are
  synthetic. FIRST CROSSINGS IN PROGRAM HISTORY: 5/18 champions
  crossed all 6 probes 5/5, 0 kills (3 M0, 2 lexicon) — independently
  verified by re-running one champion with the recorded seeds (exact
  distinct counts reproduced). But thin: distinct 3–6 on E0/E1/E2
  (minimum 3). All 5 start with EXPAND_POW (directly or via
  MACRO2/MACRO3); one crossed with no new ops at all. The crossings
  are real but not a lexicon-specific win.
- TRANSFER SELECTION (2026-11-06, Claude's fix — Adrian handed him
  the code with the problem "Mutagen doesn't generalize"; verified
  here against the run files, re-ran the pieces): the diagnosis
  understated two things, both confirmed. FIRST, the held-out score is
  mostly artifact: 6 of the 8 held probes are passed 5/5 by EVERY real
  sequence (even bare MACRO2 — verified: MACRO2/M0/MACRO3/MACRO4 all
  [5,5,1,5,5,5,0,5]); H6 contains (lift - lift), a zero factor, and
  every real sequence scores 0/5 on it (that alone is most of the
  missing ~0.22); the padding-only sequence (ADD_CANCEL, SPLIT_COEFF)
  scores a perfect 1.00 on the old held-out (verified) while scoring
  0 on the transfer metric. So 0.78-0.84 was never a measure of
  generalization, and it rewards padding. THE FIX (run_transfer.py,
  modifies nothing existing — imports the old machinery, separate "TB"
  bank prefix, writes only transfer_results.json): real progress — a
  step counts only if it changes the equation, isn't a padding move,
  and reaches a never-visited form (real_pass = alive AND >=2 real
  steps); fresh shapes every round (8 training families, never
  reused); worst-family ranking (score = the family it does worst on,
  so a specialist scores near zero and only a generalist wins);
  screen-then-confirm (screen on fresh batch A, re-score top 4 + kids
  on fresh batch B, champion picked on B — kills the winner's curse);
  banking verified on fresh shapes. RESULTS (12 rounds x 5 seeds):
  new shapes from training families 0.44 -> 0.96 (all 5 seeds >=0.94);
  families never used in selection 0.72 -> 0.78 (within noise — only
  6 families); champion length (expanded) 19.6 -> 6.8; banked macros
  containing a new move 0 -> 3 per seed in 2 of 5 seeds (Claude wrote
  3 of 5 — corrected by verification; re-ran seed 22, same champion
  and same 3). THE GAP THAT REMAINS: unseen-family transfer 0.78 vs
  plain M0 0.90 (M0 verified at 0.903), 4 of 5 seeds below M0;
  per-family on the seed-22 champion (verified by re-run): 0/8 on diff
  cubes (U1) and 0/8 on a cube of a product (U4), while M0 scores 1.0
  on cube-of-product. So transfer selection fixes "optimizes cheap
  change on known shapes," but it only generalizes across what the
  shape generator covers. NEXT STEP (Claude's proposal, not launched):
  make the generator compositional — random blocks including cube
  variants, higher powers, different combinations; selection stays
  worst-block, and the unseen test is then new combinations plus a few
  held-out block types. Also verified: the old rule's champions score
  exactly the same as plain M0 on the transfer metric (A=0.542,
  B=0.903) — old selection doesn't even beat the starting point on
  new shapes. Files: run_transfer.py + transfer_results.json in
  restart/ (installed from Claude's zip at workspace/user/files/
  files.zip).
- COMPOSITIONAL GENERATOR (2026-11-06, Claude's fix — Adrian handed
  him the code + prompt; verified here against the run files, re-ran
  seed 22 exactly): replaces the fixed TRAIN/UNSEEN family lists with
  a compositional shape generator — random combinations of 2-4 blocks
  (11 training blocks: squared sum, diff squares, sum cubes, diff
  cubes, cube of a product, product of sums, nested power, quadratic
  factor, plain power, higher powers to exp 4, product of sum/pow) +
  filler, worst-block ranking (min over blocks), screen-then-confirm
  and fresh-shape banking preserved. Held out entirely: cube of a sum
  (a+b)^3, product of two squared sums, triple product. RESULTS (12
  rounds x 5 seeds): new shapes from training blocks 0.443 -> 1.000
  (all 5 seeds 1.000); unseen blocks/combinations 0.606 -> 1.000 (all
  5 seeds 1.000, B_kills 0); vs plain M0 on the same unseen set 0.681
  -> 1.000 (+0.319, all 5 seeds beat M0 — the gap is CLOSED and
  reversed); champion length (expanded) 19.6 -> 5.8; per-block: every
  champion 1.00 on all 14 blocks (11 training + 3 held-out), M0
  0.17-1.00 per block. Old rule's champions are the identical
  sequences from the fixed-family run (same seqs/lengths) — only the
  evaluation sets changed. VERIFICATION: re-ran seed 22 exactly
  (same champion TB13 = EXPAND_POW, FACTOR, COLLECT, DISTRIBUTE,
  EXPAND_POW; A=1, B=1, per-block all 1.00, M0 per-block rates
  identical); all 11 machinery files byte-identical to the tree
  (nothing existing modified). DIAGNOSIS of the old failure, confirmed
  consistent with the code: the old champion started with
  SPLIT_COEFF, and the old unseen families U1/U4 had no filler
  coefficients for it to split, so it stalled with 0 real steps. TWO
  FLAGS: (1) the bar is low — a pass is just 2 real steps — so 1.000
  means "does real work on every shape," not "perfect doctor"; but
  the gap vs M0 (0.681) and the old rule (0.606) on the same test is
  real and large. (2) THE NEW MOVES ARE BACK TO ZERO: 0 new moves in
  any champion, 0 banked in any seed (down from 3 per seed in 2 of 5
  seeds in the fixed-family run) — the champions are all core moves
  (EXPAND_POW, FACTOR, COLLECT, DISTRIBUTE). The compositional
  generator fixed generalization, but the lexicon still isn't being
  used. That's the open problem now. Files: run_transfer.py (current,
  compositional) + transfer_results.json in restart/; v1 preserved as
  run_transfer_v1.py + transfer_results_v1.json.
- LEXICON LOCKOUT DIAGNOSIS (2026-11-06, Claude's diagnosis —
  Adrian relayed it; verified here against the code and by
  measurement): the compositional generator fixed generalization but
  the lexicon moves (POW_PRODUCT, POW_POW, EXPAND_SQUARE,
  FACTOR_SQUARE, EXPAND_PRODUCT, EXPAND_SQUARE_PROD) and Batch 1
  primitives (DIFF_SQUARES, DIFF_CUBES, FACTOR_QUADRATIC) were
  completely locked out — 0 in any champion, 0 banked. Four
  compounding causes, ALL VERIFIED: (1) THE 1/7 GATE: NEW_MOVE_MIN_FIRE
  = 1/7 in macro_bank.py; with V = 11 shapes (1 per training block) a
  single-target lexicon macro fires on ~1/11 = 0.091 < 0.143 and is
  rejected. Measured on a real V: POW_PRODUCT+DISTRIBUTE 0.091 (fails),
  EXPAND_PRODUCT+COLLECT+DISTRIBUTE 0.091 (fails), vs core
  EXPAND_POW+DISTRIBUTE 0.564 (passes). CORRECTION (Muse): Batch 1
  primitives are NOT in NEW_MOVES (only Batch 2/3/4 are), so they
  face min_fire = 0.5, not 1/7 — a much bigger blockade than Claude
  described. Also the 2-item combos in Claude's punch examples aren't
  bankable (MIN_COMBO = 3); the bankable 3-item lexicon combos are
  the ones that fail. (2) PUNCH EVICTION: punch = len(combo) x
  fire_rate; bank cap 8, evicts lowest punch. Measured: core
  EXPAND_POW+DISTRIBUTE punch 1.13 vs lexicon 3-item combos ~0.27
  (~4x) — once the bank fills with core macros a specialized one
  can't get in. (3) WORST-BLOCK + HALT: apply_sequence_fast defaults
  to illegal="stop", so a sequence starting with EXPAND_PRODUCT halts
  at step 1 (0 steps executed) on any shape without a product of
  sums. Measured: real_pass 1.00 with a prod_sums primary vs 0.00
  without any prod block; score_fam min(per) = 0 (per = 0 on 9/11
  blocks), so the candidate is discarded. (4) FILLER FREEBIE:
  draw_composite_shape ALWAYS appends _filler (2ab - ab), so every
  shape has a collectable filler term and ~99% have a power.
  Measured: [EXPAND_POW, COLLECT] passes 1.00 with filler
  (mean_real exactly 2.00 — one incidental power expansion + one
  filler collection) and collapses to 0.04 without filler
  (mean_real 1.04; Claude wrote 2%, same conclusion). It does NO work
  on the primary block and still passes REAL_MIN = 2. PROPOSED FIXES
  (Claude's, NOT built/launched): (a) min_fire = 1/|V| for new-move
  combos, or evaluate lexicon combos against shapes with their target
  pattern; (b) specialized bank slots (4 generalist + 4 specialized)
  ranked by punch conditioned on pattern presence; (c) close the
  filler freebie (filler on 20-30% of shapes, or non-cancellation
  filler) and require REAL_MIN >= 3 or primary-block progress. FLAG
  (Muse): fix (b) needs a change to macro_bank.py (existing
  machinery), not just run_transfer.py as Claude wrote; fix (a) can
  live in run_transfer.py by overriding the threshold check, and fix
  (c) can too. Also fix (a) as written does NOT help Batch 1 (they
  face 0.5, not 1/7) unless Batch 1 is added to NEW_MOVES or given
  its own threshold.
- LEXICON FIX BUILT (2026-11-06, Claude's implementation of the
  lockout diagnosis — verified here against the run files, re-ran
  seed 44 exactly): all three fixes live in run_transfer.py only
  (11 machinery files byte-identical). (1) illegal="skip" in
  apply_real — a specialized move skips cleanly on shapes without its
  pattern instead of halting the trace. (2) Non-canceling filler —
  _filler now returns a single monomial (c·a·b, c in 1..3) instead of
  the 2ab - ab cancellation pair, and filler is added to only 40% of
  shapes (diagnosis proposed 20-30%). (3) TransferMacroBank subclass
  with spec_cap = 4 — 4 of 8 slots reserved for combos containing a
  lexicon move (ALL_LEXICON = NEW_MOVES + Batch 1, so Batch 1 is now
  covered); core combos can fill at most 4 slots. (4) Gate adaptation
  — lexicon combos need fire_rate >= 1/|V| = 1/11 (overriding both
  the 1/7 and 0.5 thresholds), with domain-conditioned punch
  (len x 1.0) for lexicon combos. RESULTS (12 rounds x 5 seeds):
  A = 1.000, B = 1.000 for the transfer arm; banked lexicon macros
  4-7 per seed ([4,4,4,4,7] — 2-7 Batch 2-4, 0-4 Batch 1); champion
  length (expanded) 5.2 (vs 19.6 old rule); seed 44 crowns a champion
  using SUM_CUBES (Batch 1) — the first lexicon move in a champion.
  Per-block: every champion 1.00 on all 14 blocks. VERIFICATION:
  re-ran seed 44 exactly (same TB14 SUM_CUBES champion, bank 4
  lexicon / 0 Batch 2-4, A=1, B=1, M0 A=0.742 B=0.722 identical);
  filler freebie CLOSED ([EXPAND_POW, COLLECT] 0.091/0.000 on new
  shapes, vs 1.00 before). THREE FLAGS: (1) THE A/B GAP BETWEEN THE
  ARMS IS GONE under the new metric — the old rule ALSO scores
  A=1.000, B=0.997 on the same metric (its identical champions went
  from 0.443/0.606 to 1.000/0.997 because illegal="skip" lets long
  sequences skip inapplicable moves). The report's framing ("rose
  from 0.781 to a perfect 1.000") compares two different metrics and
  doesn't emphasize the old rule's 0.997. The transfer arm's real
  wins are the banked lexicon macros and the shorter champions, not
  A/B. (2) THE SUM_CUBES CHAMPION'S 1.000 DEPENDS ENTIRELY ON
  "skip" — with illegal="stop" it scores A=0.409, B=0.250 (worse than
  M0); the core moves carry the score and SUM_CUBES rides along. (3)
  THE LEXICON PUNCH IS INFLATED — eff_punch = len x 1.0 for lexicon
  combos (as if fire_rate = 1.0), so the bank's punch ranking is
  distorted in favor of lexicon by design; the punch numbers aren't
  comparable to core entries'. Also the transfer arm's old_held_pass
  dropped to 0.565 (seed 44 at 0, seed 55 at 0.5) — the champions are
  optimized for the "skip" metric and don't do well on the old
  "stop" metric (old held-out is a broken metric, so this is minor,
  but it shows the champions are metric-specific). Files:
  run_transfer.py (current, with fixes) +
  transfer_results.json + compositional-transfer-benchmark-report.md
  in restart/; previous versions preserved as run_transfer_comp_v1.py
  + transfer_results_comp.json (compositional) and run_transfer_v1.py
  + transfer_results_v1.json (fixed-family).
- SECTION 6 ADDED TO THE REPORT (2026-11-06, Claude's update —
  verified here): the benchmark report
  (compositional-transfer-benchmark-report.md) now has a Section 6,
  "Critical Caveats & Structural Realities," documenting the three
  flags Muse raised, with the exact measured numbers. (1) A/B
  equalization is an artifact of illegal="skip" — the old rule scores
  1.000/0.997 under skip, so raw A/B don't separate the arms; the
  real wins are champion compactness (5.2 vs 19.6) and banked lexicon
  macros (4-7 vs 0). (2) The SUM_CUBES champion is a ride-along —
  1.000 under skip, 0.409/0.250 under stop (worse than M0); core
  moves carry the score. (3) Lexicon punch is an artificial admission
  subsidy — eff_punch = len x max(1.0, fire_rate x |V|) for lexicon
  combos, so core and lexicon punch aren't comparable. The executive
  summary framing was also fixed ("Reached 1.000 across all 5 seeds
  on the compositional metric" — no longer "Rose from 0.781...").
  Verified: the zip's run_transfer.py and transfer_results.json are
  byte-identical to the versions already verified; the uploaded
  report matches the zip's report; the updated report is now in
  restart/.
- CYCLE RUN (2026-11-06, Adrian's go: "build what we have so far
  and run the cycle, cast him back into the fire"): the three
  verified transfer/lexicon fixes were built into the shipped
  marketplace-crunch loop as a NEW runner, run_cycle.py (no existing
  machinery file modified). Integration: (1) evaluate() with
  illegal="skip", macro-gate exception extended from NEW_MOVES to
  ALL_LEXICON; (2) TransferMacroBank (cap 8, 4 reserved lexicon
  slots) in place of MacroBank; (3) crunch with the lexicon gate
  (1/|V|, never stricter than verify_combo's min_fire) and the
  lexicon eff_punch subsidy, applied at the call site; (4) held-out
  readout with illegal="skip". Filler fix N/A (gate probes carry no
  filler). Ran 6 rounds x 5 seeds x 2 lines (m0/l0), with a fresh
  run_marketplace.py control on the same seeds. RESULTS vs control:
  banked lexicon macros 0 -> 8 (7/10 lines, all 8 banked macros
  carry a lexicon move: SUM_CUBES, POW_PRODUCT, EXPAND_SQUARE_PROD,
  POW_POW); micro champs with a lexicon move 17/60 -> 31/60; banked
  CYCLE macros used in 5/60 micro champs and win the macro phase in
  4 rounds. BUT final champions still the stock macros in 9/10
  lines (only 1/10 ends on a banked CYCLE macro, vs 4/10 banked
  CRUNCH in the control); held pass 0.775 -> 0.848 (broken metric,
  low weight). Bank smaller overall (8 vs 22) because more crunches
  rejected for 'prefix too short' (21 vs 9): under skip, a lexicon
  move only fires on 1-2 probes, so the 3rd-largest dense prefix
  comes out at 2 and the crunch won't bank it. VERDICT: the lockout
  is broken in the real loop and the tools are being used without
  breaking him, but they are not driving improvement yet — he is a
  generalist carrying specialized tools, not a better doctor. The
  cycle runner is an experiment, not adopted posture; the shipped
  loop (run_marketplace.py) is unchanged. Files: run_cycle.py +
  cycle_results.json in restart/; control in marketplace_results.json.
- SIMPLIFICATION TEST (2026-11-06, Adrian's go — "lets try it"):
  a secondary/external test on the SAME mutation equation
  (run_simplify.py, new file, no machinery modified). The shipped
  loop rewards changing the equation and staying alive, and since
  the bounty flip, doing it with a short cheap sequence — but it
  never measures whether the equation itself gets SMALLER. This test
  bloats each gate probe with the expansion moves (1.2-1.9x node
  count), then asks whether a sequence can bring it back to the
  compact form. Score = node-count shrink + a numeric value check
  (tree-direct, see render bug below) + whether it reaches compact.
  RESULTS: max possible mean shrink (bloated -> compact) is 29.3%.
  Best found is 8.6% (search: FACTOR+MACRO6+COLLECT) and 6.2%
  (hand-built simplifier FACTOR/COLLECT/FACTOR_SQUARE/COLLECT); M0
  2.7%. NOTHING reaches the compact form on any probe (0/7 for
  all). Most sequences GROW the equation — MACRO3 (a champion)
  grows it by 28.7%. The loop's direction is expansion, not
  simplification. All moves value-preserving (0 kills, value_ok
  True throughout). RENDER BUG FOUND (expr.py render, Add branch):
  a Mul term starting with Const(-1) and containing an Add factor
  renders as "-A + B" instead of "-(A + B)" — the "-1" is only
  applied to the first term in the string. The expression TREE is
  correct (value holds); only the DISPLAY is wrong. This first
  looked like a FACTOR sign-flip bug (false alarm — the tree was
  right, the render misled the numeric check, which went through
  the rendered string). The test's value check now evaluates the
  tree directly. The render fix is one line (wrap Add factors in
  parens in the Const(-1) special case, matching what the Mul
  branch already does) — NOT applied; it touches core machinery
  (render feeds sort_key) and is Adrian's call. Files:
  run_simplify.py + simplify_results.json in restart/.
- RENDER BUG FIXED (2026-11-06, Adrian's go — "fix it if you want"):
  one line in expr.py render (Add branch). A Mul term starting with
  Const(-1) and containing an Add factor now wraps the Add in
  parens, matching what the Mul branch already does. Before, -1*(A+B)
  displayed as "-A + B" (the minus only applied to the first term in
  the string); now it displays as "-(A + B)". The expression tree
  was always correct — only the display was wrong. VERIFICATION:
  the exact case now renders correctly and the tree value matches;
  all test suites pass (test_opt 8/8, smoke 25/25, lexicon 10/10,
  attention 12/12, macro-bank 16/16, lexicon2/3/4 7/7 each). The
  golden test first went to 5/8 because golden_new.json was
  generated with the buggy display — the 38 mismatches were ONLY in
  rendered strings (steps/assess/stopped 0 differences). The golden
  was regenerated (38 of 600 traces' rendered strings updated; a
  diff confirmed the ONLY changes are in 'rendered' fields, loops
  unchanged) and test_opt is back to 8/8. The cycle was re-run after
  the fix: key metrics identical (held 0.848, banked lexicon 8,
  banked total 8, same finals, micro-lex 31/60). The fix changed
  nothing but the display.

- WINE RUN (2026-11-06, Adrian's direction — "keep the current
  marketplace with inflation, but add the price with age as quality.
  Like wine, the longer it sits the more expensive it becomes. We
  want our model to be a new wine taste tester, not a traditional
  connoisseur"): new runner run_wine.py + wine_results.json, NO
  machinery modified. WineMarketplace(Marketplace): price(item) =
  base + uses*PRICE_STEP + age*AGE_STEP for banked macros only
  (age = current_round - born_round; AGE_STEP = 0.2, same as
  PRICE_STEP). Stock macros and singles: no age. The price IS the
  quality signal: it tells you how aged the macro is. Ranking stays
  least-total (bounty + avg_cost), so the model picks the cheapest,
  which means the newest — the taste tester. Birth rounds come from
  the bank (bank.add records born=rno).
  RESULT vs a fresh run_marketplace.py control (same 6 rounds x
  seeds 11/22/33/44/55 x lines m0/l0): the age pricing changed
  NOTHING. 0 of 60 rounds differ — identical micro champs, macro
  champs, next bases, final champs, banks, held pass (0.78
  everywhere), micro champs with a banked macro (18/60 both). The
  age price is real and visible: oldest banked macro (m0 s33
  CRUNCH1, born round 1, age 5, 20 uses) costs 6.0 = use 5.0 + age
  1.0; the fresh winners (s22 CRUNCH3, s44 CRUNCH2, born round 6,
  age 0, 1 use) cost 1.2, total 4.7. The model IS a taste tester —
  it picks the fresh cheap macro over the old expensive one — but
  the age charge never tipped a ranking, because age and usage move
  together: the old macros are the heavily used ones, so the usage
  inflation already makes them expensive. The age price is a top-up
  (max +1.0 in 6 rounds), not a tiebreaker. The mechanism is in
  place and the price carries the age/quality signal; a larger
  AGE_STEP or a longer run is the lever that would make it bite.
  run_wine.py is an experiment, NOT adopted posture; the shipped
  loop is unchanged.

- WINE RUN, 50 ROUNDS (2026-11-06, Adrian's go — "run him longer"):
  WINE_ROUNDS=50, same seeds/lines, fresh 50-round marketplace
  control. The age pricing BITES in a long run. 311 of 500 rounds
  differ from the control (first divergence ~round 9; s55 not until
  round 33, its bank was empty until late). Final champs differ,
  banks differ, but held pass is IDENTICAL in all 10 lines (0.88 /
  0.78 pattern unchanged) — the age pricing changes WHICH macro
  wins, not how well it generalizes (broken metric, low weight).
  The model IS a taste tester: final champs are young banked macros
  (ages 2-10) or stock, never the old ones. Oldest banked macro
  (m0 s33 CRUNCH1, born round 1, age 49) costs 35.0 = use 25.2 +
  age 9.8; the age charge is now a major component (up to ~28% of
  the price), not a top-up. Micro champs with a banked macro:
  345/500 wine vs 338/500 control — the wine run uses banked
  macros slightly MORE, not less. The failure mode: s22's bank went
  stale (last successful crunch round 33, no new macro for 17
  rounds), so all its banked macros were old (ages 17-45) and the
  model fell back to stock MACRO4/MACRO3. The age pricing punishes
  old wine, but if no new wine is made, the model has nothing to
  drink but stock. 6-round and 50-round results are backed up as
  wine_results_6round.json / marketplace_results_6round.json.
  run_wine.py is still an experiment, NOT adopted posture.

- TECH RUN, 50 ROUNDS (2026-11-06, Adrian's direction — "flip the
  bounty rule, more bounty is good, flip the operation aging so
  that its truly depreciating, like tech instead of wine"): new
  runner run_tech.py + tech_results.json, NO machinery modified.
  TWO flips at once vs the shipped loop. (1) Bounty: ranking is now
  by PROFIT (bounty - avg_cost), HIGHEST wins — the profit was
  already computed, the flip is to rank by it instead of least
  total. More bounty now raises the score. (2) Aging: depreciating.
  TechMarketplace: price(item) = max(0, base + uses*PRICE_STEP -
  age*AGE_STEP) for banked macros (AGE_STEP 0.2, same magnitude as
  wine, direction flipped; floor 0). Old tech loses value and gets
  cheap; new tech is full price. Stock/singles: no age.
  RESULT vs the fresh 50-round marketplace control: 493 of 500
  rounds differ (first divergence round 1-2 — the ranking flip
  bites immediately). THE BOUNTY FLIP WORKS: micro champs earn full
  bounty 7.0 in 88% of rounds (mean 6.75) vs 28% in the control
  (mean 4.76); only 2% sit at the 3.5 floor (vs 53% control). The
  model does complex work instead of minimal work. THE DEPRECIATION
  IS REAL BUT TOO WEAK: the age discount (max 9.8 at age 49) is
  dwarfed by the usage inflation (use_price up to 30). NO banked
  macro reaches price 0 (0 of 76 free); cheapest banked macro is
  2.4-19.0; oldest macros cost 8.8-20.0 even after the discount.
  Old tech never gets cheap, because the usage price grew faster
  than the age discount. Profits are NEGATIVE in 7 of 10 final
  champs (worst -15.5): the single-macro bounty is stuck at the
  3.5 floor while the cost ballooned over 50 rounds, so the model
  picks the least-bad, not a genuinely profitable option. For
  single macros the profit ranking and the least-total ranking are
  equivalent (bounty constant at 3.5, so both pick the cheapest);
  the flip only bites in the micro phase, where bounty varies.
  Held pass is a wash (mean 0.83 both; tech higher in 3 lines,
  lower in 4, same in 3). The bank stays fresher than wine (last
  crunch mostly rounds 39-49; m0 s11 stopped at 27, l0 s55 at 30).
  THE UNDERLYING ISSUE: the usage inflation is unbounded, so over
  a long run the cost swamps both the bounty and the age discount.
  If the bounty and the age are to matter in a long run, the usage
  price needs a cap or a decay. run_tech.py is an experiment, NOT
  adopted posture.

- GAME: ALGEBRAIC MORPHOGENESIS (2026-11-06, Adrian's direction —
  "make the tournament more selective; hook the mutation equation
  to something with an observable trajectory, a creature evolving
  or Game of Life"). Built by the Google AI Studio agent from
  Adrian's prompt (written by Muse); zip at
  workspace/user/files/algebraic-morphogenesis_-the-7-gate-probes.zip,
  unpacked at workspace/anchorforge/game-review/. VERIFIED by Muse
  (code read + computational checks, no machinery of the Mutagen
  program touched). The 7 gate probes are the real equations (exact
  forms, node counts 20/22/20/21/17/13/13). Each probe is split
  into gene loci; each locus has several algebraically equivalent
  forms (factored / expanded / Horner / collected / split). A
  mutation swaps one locus to a different form. FORM DRIVES SHAPE:
  terms become body segments on a spine, depth becomes armor
  layers, factor count becomes limbs, factored groups grow wings,
  powers become organs (^2 twin eyes, ^3 tri-crest), symmetric
  pairs go wider, negative terms change color. VALUE NEVER
  CHANGES — verified computationally: all 131 combinations of
  locus variants produce the exact same numeric value as the
  starting equation, 0 mismatches; the invariant value is
  displayed and constant, and it is NOWHERE in the fitness
  formula. FITNESS IS SHAPE ONLY: compactness, symmetry, layering,
  sprawl, all from the term structure, weighted by preset
  (BALANCED / COMPACT / DEEP_ARMOR / MULTI_LIMB). BETTER/WORSE
  IS REAL: fitness swings wide across forms (SYNTH 39-77, E1
  31-83); the game shows +N BETTER SHAPE / N WORSE SHAPE with a
  bar and a previous-generation marker, and the best creature gets
  the gold crown. GAP: no selection — all 7 creatures live and
  mutate every generation, none die, none breed. It judges which
  mutation was better but does not run a tournament where the best
  reproduce. That is the open next step if the tournament is to
  select, not just judge.

- GAME v2: REAL ENGINE PORTED (2026-11-07, Adrian's go — "give the
  agent our code, implement this code into the game"). Studio agent
  ported the Python mutation engine (expr.py + moves.py, bundled
  as workspace/your_files/mutagen-engine-for-game.zip) to
  TypeScript as src/engine/expr.ts + moves.ts; the hand-built
  gene loci are GONE, mutations now run through the real 28 moves
  on a real equation tree, with a runtime invariant guard that
  throws if a mutation ever changes the value. Zip:
  workspace/user/files/algebraic-morphogenesis_-the-7-gate-probes__1.zip,
  unpacked at workspace/anchorforge/game-review-v2/. VERIFIED by
  Muse, cross-checked against the Python original: all 7 probes
  render byte-identical; all 196 move applications (7 probes x 28
  moves) — TS changed 85, Python changed 85, 0 value breaks in
  either, and 0 render/changed diffs between TS and Python (the
  port produces byte-identical forms). 300 random mutation chains
  per creature: 0 throws, value never drifted, fitness swings wide
  (SYNTH 32-71, E1 30-86). Shape-fitness KEPT (same weights, no
  bounty/marketplace — zero hits); the creature drawing is
  byte-identical to v1; the app builds (npm run build succeeds;
  plain npm install hits a vite/esbuild peer-version quirk in the
  generated package.json, --legacy-peer-deps works around it).
  The game now runs on the real mutation machinery with shape
  scoring. GAP (same as v1): still no selection — all 7 live and
  mutate each generation, none die or breed.

- GAME v3: SELECTION (2026-11-07, Adrian's go — "okay lets do it").
  Studio agent added tournament selection: each generation the
  lowest-fitness creature dies and the highest-fitness reproduces
  (offspring = copy of the best genome + one fresh mutation, takes
  the dead creature's slot, population stays at 7), with an event
  feed, a lineage census, and a selection toggle (default ON).
  Zip: workspace/user/files/algebraic-morphogenesis_-the-7-gate-probes__2.zip,
  unpacked at workspace/anchorforge/game-review-v3/. VERIFIED by
  Muse (100-generation simulation, 0 failed checks): population
  stays at 7; exactly one death and one birth per generation; the
  offspring's parent name, root lineage, and invariant value all
  match the best creature; the event log is accurate; the died
  creature was the worst and the parent was the best after the
  mutations; the value never drifts per lineage. Fitness trends
  up with selection ON (avg ~87, last 10 gens) vs ~47 with it
  OFF. One lineage takes over completely — after 100 generations
  all 7 slots are E0 (selection works, but diversity is gone).
  FLAG: the agent added a mutation bias not in the prompt —
  when selection is ON, mutations use 'ADAPTIVE' (sample 3 legal
  moves, pick the best 72% of the time) and the offspring picks
  from the top 3. The bias does a large share of the fitness
  lift: ADAPTIVE alone (no culling) holds fitness at ~73 vs ~47
  for pure random mutation; selection on top pushes it to ~87.
  So the fitness trend is selection PLUS biased mutation, not
  selection alone. The lineage takeover is the clean proof
  selection itself works (the bias alone cannot cause a takeover,
  it has no culling). If the fitness number is to be a pure
  measure of selection, the bias should be removed (UNIFORM
  mutations even when selection is on); keeping it is a design
  choice (the model picks good moves). The engine (expr.ts,
  moves.ts) and the creature drawing are byte-identical to v2.

- GAME v3 DECISION (2026-11-07, Adrian's call): KEEP the ADAPTIVE
  mutation bias and keep moving. The bias stays in the game; no
  removal. Status: the game is finished as a standalone piece —
  it does everything asked across v1 (form drives shape,
  shape-only fitness), v2 (real 28-move engine ported), and v3
  (selection: worst dies, best reproduces). It is NOT yet wired
  into the Mutagen program — it does not feed back into the loop.
  Open: bare-bones integration into the Mutagen loop (shape-fitness
  as the ranking yardstick instead of bounty, selection over
  candidate sequences). Not built; needs Adrian's go.

- SHAPE-FITNESS INTEGRATION (2026-11-07, Adrian's go "yeah build it"):
  bare-bones version of the game's yardstick wired into the Mutagen
  loop as a new runner `restart/run_shape.py` (no machinery modified).
  Port: `restart/shape_fitness.py` — extractTermDescriptors +
  computeShapeMetrics from the game (v3 formula), VERIFIED against the
  game's TypeScript engine: 0 diffs on the 7 initial probes AND on
  343 mutated (probe, sequence) pairs. Runner: same micro -> crunch ->
  macro structure as run_marketplace.py, same gate + macro_gate, but
  ranked by mean BALANCED shape-fitness of the resulting equations
  (highest wins) instead of least-total; no marketplace, no pricing.
  RESULTS: the mechanism works — the shape loop's final champs score
  higher shape-fitness (mean 59.3) than the marketplace control's
  (51.7). But the HELD PASS DOES NOT MOVE: 6 rounds 0.785 vs 0.775
  (one line at 0.875, noise); 50 rounds 0.835 vs 0.835 IDENTICAL
  (6/10 lines at 0.875 in both). Verdict: shape-fitness ranking
  selects for fitter forms, but it does not generalize better than
  the bounty ranking on the held pass. The shape-fitness hypothesis
  (compact/symmetric/layered forms generalize better) did not survive
  this test. run_shape.py is an experiment, NOT adopted posture; the
  shipped loop is unchanged. Caveat: the held pass is the known-broken
  readout (6 of 8 probes passed by every real sequence), so this is a
  null on a weak measure — the real transfer metric was not run.

- PRIORITY EQUATION (2026-11-07, Adrian shared the image):
  priority = wh*dc + wg*ng - lift - wdh*dh, where
  lift = clamp(w_lift * log_lift, -cap, +cap).
  (Image: workspace/user/media_library/image/core_equation.png.)
  AS A GATE PROBE — CHECKED, DOES NOT WORK AS-IS, two findings:
  (1) The full equation cannot be represented: the expr vocabulary
  has no clamp and no log (Const/Var/Add/Mul/Pow only). Adding them
  needs new expression node types (the exotic-augmentation work).
  (2) Even with lift treated as an atomic variable (as E0-E2 do),
  the equation is INERT: 15 of 17 singles have ZERO legal sites;
  only FACTOR (1 site, factors out the -1) and ADD_CANCEL (5 sites)
  can touch it. M0 stalls immediately (EXPAND_POW, no sites).
  The ONLY way to pass the gate on it is ADD_CANCEL x3 (padding,
  bounty 0.5, not complex). Swapping it in would make the gate
  nearly unpassable for real sequences and REWARD padding — it
  would break the gate's incentive. Verdict: not a probe as-is.
  Open: add clamp/log node types, or find a richer form of it.

- TWO-ENGINE IDEA (2026-11-07, Adrian's direction): one engine (the
  mutation loop) transforms how the model mutates — one organ, the
  heart. The idea: TWO or more engines, each transforming a DIFFERENT
  part of the model SIMULTANEOUSLY, then bringing their
  transformations back to the main model (chronologically or
  sequentially). Now there are two variables to judge from, and they
  reflect each other — if A transforms well, B reflects it, and vice
  versa. This is a co-evolutionary architecture: a RELATIVE judgment
  (A vs B) instead of an absolute one (A vs a fixed yardstick), which
  is harder to game. OPEN: what Engine B transforms (it must be
  something the moves can work on — an equation; the priority
  equation is inert as-is, so it cannot be B's target without new
  node types or a richer form). Not built; needs Adrian's call on
  what B transforms.

- PRIORITY DENSE (2026-11-07, Claude's delivery, VERIFIED by Muse):
  `restart/priority_dense.py` — a denser, value-identical writing of
  the priority equation, inside Const/Var/Add/Mul/Pow, no new node
  types, no machinery modified. Form:
  -1 + wdh + (dc+ng)*(wg+wh) - dc*wg - ng*wh - lift^2 - 3*lift +
  (1+lift)^2 - wdh*(1+2*dh+dh^2) + dh*wdh + wdh*dh^2.
  VERIFIED: value identical on 10,000 random inputs (Muse's own
  evaluator, 0 mismatches) — it IS the same priority equation, not a
  lookalike. Legal sites 10/17 (was 2/17): ADD_CANCEL 12, EXPAND_POW
  4, DISTRIBUTE 3, FACTOR 2, SPLIT_COEFF 2, DIFF_SQUARES 2,
  FACTOR_QUADRATIC 1, EXPAND_SQUARE 1, FACTOR_SQUARE 1,
  EXPAND_PRODUCT 1; 0 for COMBINE_POW, COLLECT, SUM_CUBES,
  DIFF_CUBES, POW_PRODUCT, POW_POW, EXPAND_SQUARE_PROD. M0 passes
  gate 300/300 but only 117/300 get bounty 1; 183/300 stall at
  COLLECT (bounty 0.5) because COLLECT has no site on the starting
  form. As a probe (Muse's extra check): passable and discriminating
  — MACRO2/3/4 and M0 pass (often thin, 0.5), MACRO6 / FACTOR+COLLECT
  / SUM_CUBES-led fail. Harder side, but a real test, not a wall.
  Still missing: clamp/log (lift atomic). Claude's mentioned variant
  (248/300 bounty 1, 9 live moves) was NOT provided — unverified.
  Open: swap this in as a gate probe (replacing a SYNTH probe), or
  use it as Engine B's target. Needs Adrian's go.

- TWO-ENGINE RUN (2026-11-07, Adrian's go "lets use it for the second
  engine"): `restart/run_two_engine.py` (new runner, no machinery
  modified). Engine A = shipped marketplace loop on the 7 gate probes
  (least-total). Engine B = same loop shape on the dense priority
  equation only (priority_dense.py), bounty-DESC ranking. Separate
  banks. Cross-test after every round: A's champion on the priority
  equation, B's champion on the 7 gate probes. 6 rounds x 10 lines.
  RESULTS: the loop works mechanically and the cross-test DIAGNOSES
  overfitting. Engine A is stable and general: own-target bounty flat
  3.5 (single-macro floor), cross on priority 0.5 every round (passes
  10/10, thin). Engine B OVERFITS to its single target: own-target
  bounty flat 0.5 (thin, COLLECT stalls), but its cross on the gate
  probes DECLINES over rounds (3.35 -> 2.80 -> 3.00 -> 2.75 -> 2.40
  -> 2.40) as it banks more specialized PRIO macros (4-6 per line);
  final B-on-gate pass only 5/10. Held pass (Engine A) 0.78, unchanged.
  Verdict: the mutual reflection is a READOUT, not yet a feedback
  signal — the engines run independently and the cross-scores do not
  change what either engine does. B's decline proves a single-probe
  engine specializes and stops generalizing. For the engines to
  actually improve each other, the cross-scores would need to feed
  back into the ranking (e.g. rank B's candidates by their gate
  cross-score). That is the next step; it needs Adrian's go.
  run_two_engine.py is an experiment, NOT adopted posture.

- TWO-ENGINE WITH FEEDBACK (2026-11-07, Adrian's go "build the last
  thing you said"): `restart/run_two_engine_fb.py` (new runner, no
  machinery modified). Same two engines, separate banks/markets
  (unchanged — Adrian said don't change them). The ONLY change vs
  run_two_engine.py: Engine B now ranks by COMBINED bounty (its
  bounty on the priority equation PLUS its bounty on the 7 gate
  probes), highest wins. Engine A unchanged (least-total).
  RESULTS (6 rounds x 10 lines): the feedback WORKS — it stops the
  overfitting. B's cross on the gate probes, which fell 3.35 -> 2.40
  without feedback, now holds FLAT at 3.5 (the single-macro max) in
  every round. Final B-on-gate pass 10/10 (was 5/10). A's cross on
  the priority equation unchanged (0.5 every round). BUT the feedback
  does not lift anything above the floor: B's champions are still
  thin single macros (bounty 3.5 on the gate, the single-macro cap),
  and Engine A's held pass is unchanged (0.775). Verdict: the
  feedback keeps B general (it stops specializing into a dead end),
  but it does not make either engine better — it prevents the
  decline, it does not create an improvement. The mutual reflection
  is now a working feedback signal, and it works, but the ceiling is
  still the thin single-macro champion. run_two_engine_fb.py is an
  experiment, NOT adopted posture.

- EXPANDED-TYPES RULE (2026-11-07, Adrian's go "lets try it — its the
  call of progress"): COMPLEX now counts op types from the EXPANDED
  singles (a macro counts as the singles it expands into), not the
  original sequence. Changed in detectors.py (one line + docstring;
  backup at detectors.py.before-expanded-types; golden_new.json
  regenerated, backup at golden_new.json.before-expanded-types).
  test_opt.py 8/8 passes after regeneration (147 assess values
  changed, 0 trace mismatches). test_macro_bank 15/16 — the one
  failure is the byte-identical check on detectors.py, which is the
  intended change. RESULTS: the ceiling LIFTS. Single macros can now
  be complex: marketplace 50-round final champ bounties 7.0 (6
  lines), 5.5 (2), 5.0 (2) vs 3.5 in all 10 lines before; Engine B's
  champions earn bounty 7.0 on the gate (was 3.5); Engine A's
  champions earn bounty 1.0 on the priority equation in 7/10 lines
  (was 0.5). BUT the held pass does NOT move: marketplace 50-round
  0.825 vs 0.835 before (one fewer line at 0.875, within noise);
  two-engine held_a 0.78 unchanged. AND the banks SHRINK: marketplace
  50-round bank sizes mean 4.6 (two lines empty) vs 7.3 before.
  Verdict: the rule is principled (expanded types is the honest
  count) and it lifts the bounty ceiling, but it does not improve
  generalization on the held pass, and it shrinks the banks. The
  marketplace's least-total ranking now penalizes the complex macros
  (more bounty = higher total), so it still prefers thin ones. The
  change is IN PLACE (detectors.py modified, golden regenerated).
  Open: keep it, or revert to detectors.py.before-expanded-types.
  Needs Adrian's call.

- PROFIT FLIP (2026-11-07, Adrian's go "flip the bounty from minimum
  amount to maximum like we did a bit ago"): the shipped marketplace
  loop's ranking changed from LEAST-TOTAL (bounty + avg_cost, ASC) to
  PROFIT (bounty - avg_cost, HIGHEST wins) — the tech-run flip,
  applied to the shipped loop. Changed in run_marketplace.py
  (rank_total -> rank_profit; backup at
  run_marketplace.py.before-profit-flip). Combined with the
  expanded-types rule. RESULTS (50 rounds): the combination works
  mechanically and fixes the bank problem. Final champ bounties 7.0
  in ALL 10 lines (was 6/10 under expanded-types + least-total, 0/10
  under the old rule); champions are now banked CRUNCH macros in 8/10
  lines (not thin stock MACRO2); banks full again (mean 7.2 vs 4.6
  under expanded-types + least-total, two empty). Micro champs earn
  full bounty 7.0 in 8/10 lines. BUT the held pass STILL does not
  move: 0.825 (same as expanded-types + least-total, vs 0.835 old).
  The held pass is flat across all three configurations (0.825 /
  0.825 / 0.835) despite the bounty ceiling lifting, the ranking
  flipping, and the winners changing from thin stock to complex
  banked macros. The bottleneck is NOT the ranking, the COMPLEX rule,
  or the bounty ceiling. The change is IN PLACE
  (run_marketplace.py modified). Open: the held pass is insensitive
  to every lever tried so far; the next step is a real generalization
  measure (transfer metric) or a different lever entirely.

- CLAUDE SPEEDUP (2026-11-07, package mutagen-speedup.zip, verified by
  Muse same day): caching only — memoized validate (expr.py), cached
  evaluate (run_macro_bank.py), cached verify_combo (macro_bank.py),
  cached ADD_CANCEL lists (fastmoves.py). MUTAGEN_NOCACHE=1 turns all
  caches off. Did NOT touch gate, COMPLEX, ranking, banking, probes,
  frozen packages, backup. VERIFIED by Muse (independent re-runs, not
  Claude's numbers): shipped 50-round loops reproduce the shipped
  JSONs byte-identically in both trees; speedup ~4.5x (seeds 11-55:
  23.7s -> 5.2s) and ~4.2x (seeds 66-111: 23.8s -> 5.7s); run_tech
  21.6s -> 4.4s; run_two_engine_fb 3.3s -> 1.0s; run_crunch 1.0s ->
  0.2s; run_shape 2.3s -> 1.2s; run_transfer 96s -> 76s (1.26x, the
  smallest gain, as Claude predicted — fresh shapes mean fewer cache
  hits). golden_check.py byte-identical (600 traces, 800 eval, 120
  verify). test_opt.py 8/8, smoke 25/25, lexicon 10/10 in the fast
  tree. test_macro_bank 15/16 in BOTH trees — the one failure is the
  pre-existing detectors.py byte-identical check from the expanded-
  types rule, NOT from Claude. Claude's numbers are honest (ratios
  match Muse's independent measurements). Claude's diagnosis of the
  generalization bottleneck (probes saturated at bounty 7.0, macro
  phase teaches nothing new, no fresh shapes in the shipped loop)
  matches our own findings; his step-1 proposal (fresh-shape
  selection inside the shipped loop) is a proposal, NOT a tested
  result. Status: VERIFIED, NOT yet installed into the shipped
  restart/ tree. Needs Adrian's go to install.

- FRESH-SHAPE LOOP (2026-11-07, Adrian's go "lets work on that
  proposal" — Claude's step 1): new runner run_fresh.py (no machinery
  modified). Fresh shapes every round from the transfer block
  generator (A: 2/block for screening, B: 3/block for confirming),
  ranking by worst-block transfer (score_fam), micro -> crunch ->
  macro structure, standard MacroBank. RESULTS (50 rounds, 10 lines):
  transfer improves dramatically over rounds (round 1 mean 0.32 ->
  round 10 0.93 -> round 25 0.97 -> round 50 0.97); unseen-block
  transfer (held-out cube_sum, prod_pows, triple_prod) 0.55 -> 0.95
  -> 1.00 -> 1.00. Final: worst-block transfer 1.0 in 9/10 lines,
  unseen 1.0 in ALL 10 lines. Control: plain M0 scores worst-block
  transfer 0.00 and unseen 0.50 on a fresh draw — the fresh-shape
  champions are genuinely general, not a metric artifact. BUT: the
  trade-off is real. Gate bounty 5.5 (6 lines) / 7.0 (4 lines) vs
  7.0 in all 10 lines for the shipped profit loop; held pass 0.775
  in ALL 10 lines vs 0.825 shipped. AND the banks are tiny (2-3
  entries vs 7-8 shipped) and all 10 lines converge to the SAME
  champion (CRUNCH1) — no diversity. Verdict: Claude's proposal
  WORKS for what it optimizes (fresh-shape transfer and unseen-block
  generalisation), but it trades off against gate-probe performance
  and has engineering problems (tiny banks, single-champion
  convergence). It is an experiment, NOT adopted posture; the shipped
  loop is unchanged. Open: combine the two yardsticks (fresh-shape
  transfer AND gate bounty), fix the banking, or keep them as
  separate engines (the two-engine idea — Engine A on gate probes,
  Engine B on fresh shapes).

- TWO ENGINES RIGGED CLEAN (2026-11-07, Adrian's go "just rig the two
  engines"): run_two_engine_fb.py updated so Engine A ranks by PROFIT
  (bounty - avg_cost, highest wins), matching the shipped loop's
  profit flip. It used to rank by least-total (out of date). Backup
  at run_two_engine_fb.py.before-profit-rig. Engine B's combined-
  bounty ranking (feedback) unchanged. Expanded-types rule applies
  to both via detectors.py. Claude's speedup is active in both
  engines via the shared machinery (cached validate, cached
  evaluate, cached verify_combo, cached ADD_CANCEL). RESULTS (50
  rounds, 10 lines): the rigged setup is clean and the cross-scores
  are at their ceiling from round 1. A_on_prio bounty 1.0 in ALL 10
  lines, every round (was 0.5 before expanded-types). B_on_gate
  bounty 7.0 in ALL 10 lines, every round (was 3.5 before
  expanded-types, 3.5 flat with feedback before the rule change).
  Held_a mean 0.815 (4 lines 0.875, 6 lines 0.775) vs shipped loop
  0.825 — within noise. A final champs all banked CRUNCH macros;
  B final champs diverse PRIO macros (no single PRIO dominates).
  Both banks full (8/8) in all 10 lines. Verdict: the two engines
  are rigged the first way described (A on gate probes, B on priority
  equation, feedback, separate banks/markets), with the profit flip
  and the speedup active. Both engines are fully general on each
  other's targets. The next step, per Adrian, is to try the
  fresh-shape idea (Engine B on fresh shapes instead of the priority
  equation).

- TWO ENGINES, ENGINE B ON FRESH SHAPES (2026-11-07, Adrian's go
  "your idea has my greenlight, making engine B and new shapes"):
  new runner run_two_engine_fresh.py (no machinery modified).
  Engine A = shipped marketplace loop on the 7 gate probes, PROFIT
  ranking, CRUNCH bank (unchanged from the rigged version). Engine B
  = fresh-shape engine: new shapes every round from the transfer
  block generator, worst-block ranking (score_fam), WITH FEEDBACK
  (combined = transfer + gate_bounty/7, so both terms are 0-1).
  Separate banks (CRUNCH / FRESH). Cross-test every round: A's
  champion on fresh shapes + unseen blocks, B's champion on the gate
  + unseen blocks. RESULTS (50 rounds, 10 lines, 15.5 min run):
  by round 50 EVERYTHING is at its ceiling. A_on_fresh 1.00 in ALL
  10 lines (was 0.30 round 1, 0.30 round 10, 0.57 round 25).
  A_on_unseen 1.00 in ALL 10 lines (was 0.40 round 1). B_on_gate
  7.00 in ALL 10 lines (was 6.55 round 1). B_on_unseen 1.00 in ALL
  10 lines. Held_a mean 0.815 (same as the rigged priority version).
  A final champs diverse CRUNCH macros; B final champs FRESH1 in
  8/10 lines (single-champion convergence, same as run_fresh.py).
  Bank A full (7-8); bank B small (1-6, mean 2.8). Verdict: the
  two-engine fresh setup WORKS. Engine A, trained only on the gate
  probes, learned to handle fresh shapes and unseen blocks (A_on_fresh
  0.30 -> 1.00) as a side effect of selecting for complex macros —
  a good gate macro IS a general macro. Engine B, trained on fresh
  shapes with gate feedback, is fully general on both. The mutual
  reflection improved both engines. Flags: B's bank is small and
  FRESH1 dominates (no diversity in B); the run is slow (15.5 min
  for 50 rounds) because fresh-shape scoring is expensive and the
  caches help less. The metrics are at their ceiling by round 50,
  so they cannot discriminate further — the next step is a harder
  test (more blocks, deeper shapes) or a different yardstick.
  run_two_engine_fresh.py is an experiment, NOT adopted posture;
  the shipped loop is unchanged.

- TWO-ENGINE FRESH, SECOND BATCH (2026-11-07, Adrian's go "run
  another batch of cycles"): fresh seeds 66-111, 50 rounds, 10
  lines. Results replicate Batch 1 (seeds 11-55). Held_a mean 0.863
  (Batch 1: 0.815; three lines score 1.0, a first). A_on_fresh 0.90
  (9/10 lines at 1.0), A_on_unseen 0.95 (9/10 at 1.0), B_on_gate
  7.0 (10/10), B_on_unseen 1.00 (10/10). Bank A full (8/8, all
  lines). Bank B mean 3.0 (Batch 1: 2.8) — the small-bank problem
  REPLICATES across 20 lines. B final champs: FRESH1 5/10 lines
  (Batch 1: 8/10; combined 13/20 = 65%). Bank B only ever holds
  FRESH1/2/3. Combined (20 lines): held_a 0.839, A_on_fresh 0.95,
  A_on_unseen 0.975, B_on_gate 7.0 (20/20), B_on_unseen 1.00 (20/20),
  bank A 7.95, bank B 2.9. Verdict: the two-engine fresh setup works
  and replicates; the bank is the main issue. Package sent to Claude
  (mutagen-code-2026-11-07-bank.zip + claude-prompt-bank-2026-11-07.md)
  with the bank problem front and center: more macros in B's bank,
  more diversity, less FRESH1 dominance, without breaking the
  cross-scores.

- CLAUDE'S BANK FIX, VERIFIED BY MUSE, BATCH 1 (2026-11-07, Adrian
  relayed run_two_engine_fresh_bank.py): Claude's diagnosis was
  RIGHT and Muse's first guess was WRONG. Verification is NOT too
  strict — nearly all candidates pass (fire rate 1.0); 92/100 logged
  rounds ended "already known". The real cause: Engine B only looked
  at the champion's dense prefix each round; once FRESH1 was base,
  that prefix WAS FRESH1, so it was rejected as a duplicate, while
  1-5 other verified prefixes in the round's pool were never looked
  at. Claude's fix (run_two_engine_fresh_bank.py, imports Engine A
  unchanged from run_two_engine_fresh.py): Engine B banks up to 3
  prefixes per round from EVERY confirmed candidate, plus a
  DiverseFreshBank — clones (same final equation on >=90% of
  reference shapes) never take a second slot, eviction removes the
  MOST REPLACEABLE entry (not lowest punch), last holder of a move
  type is protected. RESULTS (50 rounds, seeds 11-55, 10 lines, run
  took 51 min vs 15.5 min original — signature computation is
  expensive): bank B FULL 8/8 in ALL 10 lines (was mean 2.8);
  FRESH1 in final champs 0/10 (was 8/10); B final champs ALL
  DIFFERENT (FRESH43, FRESH47, FRESH33, FRESH49, FRESH24, FRESH35,
  FRESH34, FRESH44, FRESH16, FRESH28); bank holds 7-9 distinct move
  types (was ~3); pair similarity 0.0-0.01 (macros genuinely
  different). Cross-scores: held_a 0.838 (was 0.815), B_on_unseen
  1.0 (was 1.0), A_on_fresh 0.9 (was 1.0 — l0 s=33 at 0), A_on_unseen
  0.9 (was 1.0 — same line at 0), B_on_gate 6.8 (was 7.0 — 6 in 2
  lines). CAVEAT: Engine A's champion differs in ALL 10 lines vs
  baseline, because Claude's file shifts the shared RNG (Engine B's
  banking consumes RNG Engine A would have used). So the cross-score
  dips are likely RNG noise, not a flaw in the banking — but that is
  not proven without a re-run on a separate RNG. The bank fix itself
  is solid. Batch 2 (seeds 66-111) running in background for the
  full 20-line comparison.

- CLAUDE'S BANK FIX, BATCH 2 + COMBINED 20-LINE VERDICT (2026-11-07,
  Muse verification): Batch 2 (seeds 66-111, 50 rounds, 10 lines,
  47 min run) replicates Batch 1. Bank B FULL 8/8 in ALL 10 lines
  (was mean 3.0); FRESH1 in final champs 0/10 (was 5/10); B final
  champs FRESH38 x3, FRESH30, FRESH21, FRESH46, FRESH32, FRESH33,
  FRESH18, FRESH40; bank holds 7-9 distinct move types (mean 7.9);
  pair similarity 0.0-0.032. Cross-scores Batch 2: held_a 0.825
  (was 0.863), A_on_fresh 0.85 (was 0.90), A_on_unseen 0.85 (was
  0.95), B_on_gate 6.75 (was 7.0 — one line l0 s=111 at 4.5),
  B_on_unseen 1.0 (was 1.0). COMBINED 20 LINES (both batches):
  bank B 8/8 in ALL 20 lines (was mean 2.9); FRESH1 0/20 (was 13/20
  = 65%); move types mean 7.9 (was ~3); held_a 0.832 (was 0.839);
  A_on_fresh 0.875 (was 0.95); A_on_unseen 0.875 (was 0.975);
  B_on_gate 6.78 (was 7.0); B_on_unseen 1.0 (was 1.0). VERDICT: the
  bank fix WORKS and replicates across 20 lines. The cross-scores
  dip slightly (A_on_fresh/unseen down ~0.1, B_on_gate down ~0.2),
  likely from the RNG shift (Engine A's champion differs in all
  lines vs baseline because Claude's file consumes shared RNG
  differently) — not proven to be caused by the banking itself.
  The one outlier is B_on_gate 4.5 in l0 s=111 (Batch 2). The fix
  is a real improvement to the bank; whether to adopt it into the
  shipped loop's posture is Adrian's call.

- ADOPTED (2026-11-07, Adrian's go "yeah man lets adopt it"):
  Claude's bank fix is now the adopted posture for the two-engine
  fresh setup. The adopted runner is run_two_engine_fresh_bank.py
  (Engine B banks up to 3 prefixes per round from every confirmed
  candidate, DiverseFreshBank with clone protection and
  replaceability-based eviction). The original run_two_engine_fresh.py
  remains as the pre-fix reference. The shipped marketplace loop
  (run_marketplace.py) is UNCHANGED — the bank fix is specific to
  Engine B in the two-engine fresh runner, not the shipped loop.
  Verified across 20 lines (50 rounds each): bank B 8/8 in all 20,
  FRESH1 0/20, 7-9 move types per line, cross-scores mostly holding
  (held_a 0.832, B_on_unseen 1.0, A_on_fresh 0.875, B_on_gate 6.78).

- GEMINI'S SPEED OPTIMIZATION, VERIFIED BY MUSE (2026-11-07, Adrian
  relayed run_two_engine_fresh_bank-2.py + mutagen-code-2026-11-07-
  speed-optimized.zip): Gemini's report claims 100% bit-for-bit
  identical output and ~5x speedup. Muse verified independently by
  running the optimized runner (copied as
  run_two_engine_fresh_bank_fast.py, Claude's version untouched) on
  both batches, 50 rounds each, 20 lines total. RESULT: the bit-for-
  bit claim HOLDS. Batch 1 output identical to
  two_engine_fresh_bank_b1.json (all 10 runs, all 50 rounds, all
  champions, all scores). Batch 2 output identical to
  two_engine_fresh_bank_b2.json. All 20 lines match exactly.
  SPEEDUP (measured on Muse's VM, 4 CPUs, runner defaults to 2
  workers): Batch 1: 24.1 min vs Claude's 51.4 min = 2.1x. Batch 2:
  17.4 min vs Claude's 46.9 min = 2.7x. Combined: 41.5 min vs 98.3
  min = 2.4x. Gemini's claimed 4.7x/4.4x is higher than measured
  here — likely a faster machine on Gemini's side — but the speedup
  is REAL and the results are IDENTICAL. Gemini's profiling was
  also right: the bottleneck was NOT signature computation (~1.3%)
  or multi-candidate verification (~2.3%), it was the recursive
  preorder walk, action-list allocation in apply_sequence_fast, and
  redundant assess_trace calls in apply_real. The optimizations
  (iterative preorder, inlined EXPAND_POW/DISTRIBUTE fast paths,
  streamlined apply_real, signature memoization, multiprocessing
  pool) all live inside the runner file only; no machinery modified.
  One flag: the zip's included two_engine_fresh_bank_results.json
  is only a 2-run, 5-round smoke test, not the full batches — so
  Gemini's full-run outputs were not in the bundle; Muse's own
  re-runs are the verification. The optimized runner is NOT yet
  adopted as the canonical bank-fix runner; that is Adrian's call.

- ADOPTED, GEMINI'S SPEED OPTIMIZATION (2026-11-07, Adrian's go
  "make their additions canon"): Gemini's optimized runner is now
  the canonical two-engine fresh bank runner. The file
  run_two_engine_fresh_bank.py now contains Gemini's optimized
  version (iterative preorder, inlined EXPAND_POW/DISTRIBUTE fast
  paths, streamlined apply_real, signature memoization,
  multiprocessing pool). Claude's pre-speedup version is backed up
  as run_two_engine_fresh_bank.py.before-gemini-speedup. The
  temporary run_two_engine_fresh_bank_fast.py copy is removed.
  Verified by Muse before adoption: bit-for-bit identical output
  across all 20 lines (both batches, 50 rounds each), 2.4x faster
  combined on Muse's VM (Batch 1: 24.1 min vs 51.4 min; Batch 2:
  17.4 min vs 46.9 min). Smoke test after adoption (2 rounds, 1
  seed) runs clean in 2.7s. The shipped marketplace loop
  (run_marketplace.py) is UNCHANGED.

- THREE ENGINES, ENGINE C = SHAPE-FITNESS (2026-11-07, Adrian's go
  "Shape-fitness — the creature game phenotype as Engine C"): new
  runner run_three_engine.py (A=gate probes, B=fresh shapes,
  C=shape-fitness, separate CRUNCH/FRESH/SHAPE banks, cross-test
  all three ways each round). Engine C ranks by MEAN BALANCED
  shape-fitness on the 7 gate probes (game v3 formula, BALANCED
  weights 0.38/0.37/0.25), standard MacroBank (cap 8, prefix
  "SHAPE"), standard crunch_micro_champ. RESULTS (50 rounds, seeds
  11-55, 10 lines, 27.2 min run): Engine C DOES optimize shape —
  C_shape mean 72.24 vs A 47.98 and B 53.3; C_on_gate 7.0 in ALL 10
  lines (shape selection does not break the gate); held_c 0.865,
  HIGHER than held_a 0.805 (shape champions generalize better on
  held-out gate probes than profit champions). BUT Engine C does NOT
  generalize to fresh shapes: C_on_fresh 0.125, C_on_unseen 0.35.
  Its champions are shape specialists — best-looking equations on
  the gate probes, no transfer to new shapes. FLAGS: Bank C is small
  (mean 3.3, 2-5 entries) — it uses the standard champion-only
  crunch, the same problem Engine B had before Claude's fix;
  SHAPE3 dominates 6/10 lines. Engine A and B are unaffected:
  A_on_fresh 1.0, B_on_gate 6.4 (vs 6.8 in two-engine Batch 1,
  within noise). VERDICT: Engine C is a good shape specialist and
  a poor generalist — the same specialist pattern as before. No
  single engine generalizes across all yardsticks. The three-engine
  setup is an experiment, NOT adopted posture; the adopted two-engine
  fresh bank runner is unchanged.

- NEURAL NET, ENGINE B, CLAUDE'S PACKAGE (2026-11-07, Adrian's go "make a
  briefing/prompt for Claude"): Claude delivered mutagen-net-code.zip — four
  NEW files for restart/ (net_tokens.py, net_policy.py, run_net_engine.py,
  test_net_policy.py), nothing existing touched. Muse VERIFIED (all 22 tests
  pass, independent 6-round smoke run): (1) closed-form prior == random
  propose() (60k draws, TV 0.013-0.018); (2) untrained net == baseline prior
  EXACTLY (output weights start at zero); (3) analytic gradient == finite
  difference (worst rel err 6.8e-07); (4) bandit check: mass on rewarded
  edits 0.025 -> 0.987, no collapse (max_prob 0.041); (5) random arm ==
  adopted micro_phase_fresh_multi BIT-IDENTICAL (4 rounds, candidates +
  champions + banks); (6) smoke: training runs every round, loss moves, TV
  to prior grows, weights change, ledger + colour report written. DESIGN:
  net plugs into Engine B (yardstick already transfer); the mutated object
  is the move sequence, one proposal = one edit (replace/insert/delete/swap);
  REINFORCE with one Adam step/round, numpy by hand (no torch); reward =
  0.5*mean(family cells) + 0.5*mean(gate cells) - 0.5 if any kill; credit =
  R(child) - R(parent) (paired difference); tokens = instance IDs + ledger,
  colour = hue(class) / saturation(confidence) / brightness(earned credit);
  grid = THREE STRIPS, not a cube (7 gate + 11 family + 3 unseen = 21
  cells; unseen logged only, never rewarded). STANDING-RULE CHANGE, named
  plainly by Claude: this arm TRAINS — Adrian's call whether it stays.
  CEILING FLAG (Claude's, confirmed by Muse's 6-round smoke): after 6 rounds
  all four runs are already at fresh 1.0 / unseen 1.0, and by round 6 NO
  proposed edit improves on the base (frac_improve 0.3/0.65 in round 1 -> 0
  in round 6). The net can only learn to avoid damage, not to find
  improvements. A null result on the 50-round comparison is quite possible.
  Claude has NOT yet run the tests' 50-round verification (pending); the
  bundle will be rebuilt with those results and the colour report.

- RULE CHANGE APPROVED (2026-11-07, Adrian's go "im cool with the rule change"):
  the no-training standing rule is lifted for the policy net. Training by
  REINFORCE on transfer reward is now allowed; the loop's ranking, eligibility
  and bank remain untouched. This is specific to the net arm, not a blanket
  change to the program. The old rule ("LLM step purely observational, no
  training and no reward modification") no longer binds the net arm.

- NET VERIFICATION, 50-ROUND COMPARISON (2026-11-07, Claude's run, Muse
  VERIFIED from the JSONs): 3 matched lines only (m0, seeds 11/22/33, 50
  rounds each; l0 and seeds 44/55 NOT run — ~4-5 min/line, session limit).
  Random vs net, Engine B, paired shapes. VERDICT: NULL on transfer.
  Final-round means (3 lines): random gate 6.67 / fresh 1.00 / unseen 1.00 /
  shape 48.0; net gate 6.67 / fresh 1.00 / unseen 1.00 / shape 47.3. Last-10
  means: random 6.60/1.00/1.00/48.7, net 6.60/0.97/0.99/49.4. Paired diffs
  (final): gate [1,0,-1] mean 0, fresh [0,0,0], unseen [0,0,0], shape
  [3.0,-0.72,-4.43] mean -0.72. All within noise except shape averaged over
  ALL rounds: net 4.3 lower ([-2.59,-7.02,-3.31], mean -4.306) — a metric
  neither arm optimises. BUT the net DID learn at the proposal level
  (matched-state probe, 15 probes, fixed state, fresh shapes never trained
  on): E[R(child)-R(base)] prior -0.236 -> net -0.099; gain +0.07 early
  (rounds 1-15) -> +0.17 mid (16-30) -> +0.14 late (31-50). Muse's
  additional check: P(edit improves) actually DROPPED under the net
  (0.0176 -> 0.0045) — the net learned to be CONSERVATIVE, avoiding damaging
  edits, not to find improving ones. It learned caution, not discovery.
  WHY (Claude's, confirmed): champion already at ceiling on fresh shapes
  (1.00), so no edit can improve on it. CONFOUNDS (Claude's, honest): tiny
  sample (3 lines); arms drift into different bases; net uses its own numpy
  RNG; learning rate never tuned (default 5e-3 only); unseen blocks never
  rewarded. OPEN CALL (Claude's): to see whether a net can help, it needs a
  harder start or a harder yardstick — Engine B's starting point is already
  saturated. Code in bundle identical to the verified first bundle except
  run_net_engine.py gains a NET_LINES env var (benign, lets the runner take
  a subset of lines). Ledgers real: 1391/1371/1363 edit rows with full fields.

- FOUR ENGINES, ENGINE D = SIMPLIFICATION (2026-11-07, Adrian's go "lets do
  a number of things. both in that order" — step 1): new runner
  run_four_engine.py (A=gate, B=fresh, C=shape, D=simplification, separate
  CRUNCH/FRESH/SHAPE/SIMP banks, cross-test all four ways). Engine D ranks
  by MEAN SHRINK on the 7 BLOATED gate probes (highest wins; bloated probes
  are deterministic, fixed bloat seed). Two design deviations from the
  standard loop, both named: (1) micro phase drops macro_gate (shrinking
  sequences are FACTOR/COLLECT-heavy with no firing macro, so macro_gate
  would filter out exactly what D needs; gate still applies, plus no simp
  kills and value_ok); (2) advance picks the BETTER of macro champ / micro
  champ by shrink (single macros are structurally bad at simplification —
  mostly expansion moves that grow — while multi-move micro champs shrink;
  macro-first advance kept resetting D to a growing stock macro). RESULTS
  (50 rounds, seeds 11-55, 10 lines, 23.8 min): Engine D DOES optimize
  simplification — D_simp mean 0.192 (19.2%), best line 0.277 (27.7%, vs
  29% possible max); the simplify test's best was 8.6%. D_gate mean 4.95
  (trades off vs gate). D_fresh 0.2, D_unseen 0.55 — does NOT transfer.
  D_shape 53.9 (middling). held_d 0.795 (vs held_a 0.845). KEY FINDING:
  Engine D is the ONLY engine that shrinks — A_simp -0.445, B_simp -0.627,
  C_simp -0.026 (all grow). The simplification yardstick pulls in the
  OPPOSITE direction from everything else, exactly as Claude predicted:
  the net now has to learn that the same move is good for one engine and
  bad for another. FLAGS: Bank D nearly empty (mean 0.8, 0-2 entries) —
  the SIMP bank is not filling (long micro champs, dense prefix issue);
  D final champs are long sequences (6-16 moves), not single macros.
  Engine A/B/C unaffected: A_on_fresh 0.95, B_on_gate 6.9, C_shape 71.3.
  VERDICT: Engine D is a good simplification specialist and a poor
  generalist — same specialist pattern as C. The four-engine setup is an
  experiment, NOT adopted posture; the adopted two-engine fresh bank runner
  is unchanged.

- ENGINE-ID INPUT TO THE NET (2026-11-07, Adrian's go "lets do a number of
  things. both in that order" — step 2): Claude's missing piece, implemented
  in net_policy.py (no machinery touched, net files only). STATE_DIM 49 -> 53
  (first 4 dims are a one-hot for which engine the net serves: A/B/C/D).
  state_features() and build_pstate() take engine_id="B" by default;
  run_net_engine.py NetProposer passes engine_id="B" (Engine B's runner).
  Without it, rewards from different engines cancel — an edit good for one
  engine and bad for another looks the same to the net. With it, the net can
  learn engine-specific policies. VERIFIED: all 22 tests still pass; the
  untrained net still proposes exactly like the prior (v=0, engine-independent);
  a trained net (v nonzero) produces different proposal distributions per
  engine (TV 0.11). The shared grid with one strip per engine (Claude's
  second piece — the net seeing how a sequence scores on EVERY engine's
  yardstick at once) is NOT built yet; it needs evaluating every candidate
  on all four yardsticks and is the next step if Adrian wants it.

- CALCULUS PROBE (2026-11-07, Adrian's go "lets do calculus" — step 3):
  New node type Deriv(var, expr) in expr.py (d/dvar form) + symbolic
  differentiation (differentiate(): sum/product/power/chain rules, nested
  Deriv commutes) + DERIV_EXPAND move in moves.py/fastmoves.py (replaces
  Deriv with the computed derivative — value-preserving: the derivative is
  evaluated, not changed). VOCAB now 29 (18 singles + 11 macros). Probe
  equations CALC1-5 (run_calculus_probe.py, results in
  calculus_probe_results.json). RESULTS: DERIV_EXPAND fires on all 5 probes
  and preserves value (value_ok True, no kills). BUT the model CANNOT
  currently handle calculus equations: M0 fails the gate on 4/5 probes
  (only CALC3 passes, bounty 0.5); stock macros pass 1/12 on CALC1/2/4/5,
  4/12 on CALC3. The existing moves do not fire on Deriv nodes, and M0
  contains no DERIV_EXPAND, so the equation barely transforms and fails
  forward (needs >=3 distinct forms). The calculus machinery works; the
  loop has not learned to use it. To make the model handle calculus it
  would need sequences containing DERIV_EXPAND (seed it, or a calculus
  engine ranking by DERIV_EXPAND usage). Test impact: golden_new.json loops
  regenerated (traces untouched, 600/600 still match); test_lexicon updated
  (18 singles, 29 VOCAB). All suites pass: test_opt 8/8, smoke 25/25,
  lexicon 10/10, net 22/22, attention 12/12. test_macro_bank 15/16 — the 1
  failure is the byte-identical check listing detectors.py (expanded-types,
  pre-existing), moves.py and test_lexicon.py (this calculus change). The
  calculus work is a probe, NOT adopted posture; the shipped loop's yardstick
  is unchanged (it now samples DERIV_EXPAND in proposals, which has no sites
  on non-calculus equations and is skipped).

- GEMINI'S BANK-D FIX (2026-11-08, Adrian relayed mutagen-bank-d-fix-2026-11-07.zip;
  Muse checked WITHOUT running the full runner, per Adrian's word "dont
  verify the runner this time"). DIAGNOSIS (500 rounds replayed via
  diagnose_bank_d.py, verified against the baseline four_engine_results.json):
  bank_d sizes [2,1,0,1,2,1,0,1,0,0] match the baseline EXACTLY; reg_prefix==2
  in 185 rounds (37.0%, report's number exact); no micro champion in 2 rounds
  (exact); bloated chg prefix mean 5.72 (report 5.74, rounding); reg prefix
  mean 3.34 (report 3.35, rounding). Causes: prefix too short L=2 (185,
  37.0% — gate header EXPAND_POW/DISTRIBUTE then a lexicon/shrinking move
  with no site on >=5 compact probes, illegal="stop" halts at L=2 while
  bloated probes execute 5.74 changing steps); fire_rate < min_fire (152,
  30.4% — FACTOR after DISTRIBUTE undoes DISTRIBUTE, fails _is_dense);
  cross-bank collision (90, 18.0% — MacroBank.known() is global, A/B/C bank
  the same combos first and D rejects them even when bank_d is empty);
  within-bank repeat (60, 12.0% — D advances via multi-move micro_d 97.8%
  of rounds, leading prefix frozen while crunch only inspects ex[:L]).
  SHARP FINDING: 5 of the 6 distinct combos banked in the baseline actually
  GROW the bloated probes (negative shrink) — the baseline bank was not just
  empty, its few entries were mostly harmful. FIX (all inside
  run_four_engine.py, 425 diff lines; no shipped files or A/B/C functions
  modified): DiverseSimpBank (bank-local known(), clone dedup via bloated
  signatures, last-holder protection, monotonic shrink eviction),
  extract_bloated_candidates (multi-candidate extraction from ALL eligible
  micro variants, bloated prefixes + active subsequences + gate-header +
  shrinking-body windows), verify_combo_simp (gate on regular probes, 0
  kills, value_ok, mean_shrink > 0, multi-seed fire_rate), crunch_simp_multi.
  Also adds install_four_engine_optimizations + _cached_run_seq (speed).
  RESULTS (numbers verified from the JSONs in the bundle): Bank D 0.80 -> 8.00
  (full, all 10 lines in the Engine-D-only 50r runs; 8/8 in the seed-11 full
  run); D_simp 0.192 -> 0.226 (gated) / 0.281 (ungated) / 0.285 (seed-11 full);
  D_gate 4.95 -> 5.20 / 5.35 / 7.00 (seed-11 full). 6r: Bank D 0.10 -> 5.60
  (gated) / 6.00 (ungated). FLAG: in the seed-11 FULL four-engine run, B_gate
  DROPS 7.00 -> 4.50 (4.0/5.0) — Engine B's gate performance fell, possibly an
  RNG shift from the new code (same pattern as Claude's bank fix) or an
  interaction; only 2 lines so far, needs the full 10-line run to judge.
  NOTE: the "Fixed 50r Engine D" 10-line rows (gated/ungated) have NO JSONs in
  the bundle — those two rows are unverified. INTEGRATION: Gemini worked from
  the pre-calculus bundle, so his run_four_engine.py drops in cleanly (my
  run_four_engine.py is byte-identical to the bundle version; the fix is
  purely additive). Do NOT copy his expr.py/moves.py/fastmoves.py/
  run_simplify.py — those are pre-calculus versions. Only run_four_engine.py
  is the fix. NOT adopted yet — Adrian's call.

- ADOPTED, GEMINI'S BANK-D FIX (2026-11-08, Adrian's go "adopt it"):
  Gemini's run_four_engine.py is now the four-engine runner (my version backed
  up as run_four_engine.py.before-gemini-bankd). DiverseSimpBank +
  extract_bloated_candidates + verify_combo_simp + crunch_simp_multi. Smoke
  test after adoption (6 rounds, seed 11): bankD=7 (m0) and 8 (l0) after just
  6 rounds (was 0-1 in my version); D_simp 0.061/0.12, D_gate 4.5/7.0. The
  bank fills. Full 50-round verification NOT run (per Adrian's word). The
  B_gate flag from the seed-11 full run (7.00 -> 4.50) stands as an open
  question until a full run is done. The shipped loop and the adopted
  two-engine fresh bank runner are UNCHANGED.

- SHARED GRID, ONE STRIP PER ENGINE (2026-11-08, Adrian's go — Claude's
  second piece): implemented in net_policy.py + run_net_engine.py. STATE_DIM
  54 -> 75 (+21 shared grid; 49 originally, 53 after engine-ID, 54 after
  calculus added DERIV_EXPAND to MOVE_ORDER). The
  last 21 dims of the net's state are one strip per engine's yardstick: A
  bounty per probe (7, 0/0.5/1), C shape-fitness per probe (7, /100), D
  shrink per bloated probe (7, -1..1). The B strip is the 18-cell grid
  already in the state, not repeated. shared_grid() in run_net_engine.py
  computes the strips; NetProposer builds the bloated probes once and passes
  the shared grid to build_pstate(). VERIFIED: all 22 net tests pass; the
  shared grid differs between sequences in the informative way — M0: A bounty
  0.64, D shrink 0.027, C shape 0.57; FACTOR-heavy: A bounty 0.14, D shrink
  0.093, C shape 0.75. An edit that helps one engine and hurts another now
  looks different to the net. Smoke test (6 rounds, random+net, seed 11):
  both arms complete. COST FLAG: the net arm is slower with the shared grid
  (21s/37s vs 5s/16s for random on 6 rounds) — each PState costs an evaluate()
  + mean_shape_fitness() + 7x run_seq(). Needs optimization before a 50-round
  run (this is in the Claude bundle). The shared grid is built, NOT yet
  validated on a full run; the net has not yet been shown to learn from it.

- CLAUDE SHARED-GRID REPLY (2026-11-08, Adrian relayed): Claude could NOT run
  anything — no timings, no test results, no B_gate verdict. Cause (Adrian's
  word): a technical error on his end choosing the model — he chose "chat"
  instead of "task", so Claude had no execution/network. What Claude DID send
  (from reading the code only, hypotheses until timed): (1) A strip repeats
  work the Scorer already did — pass S.info(seq)["ev"] into propose(); (2)
  D strip calls more than it uses — run_seq also runs assess_trace + value_ok
  but the strip only reads nodes_out, so call apply_sequence_fast directly and
  take node_count; (3) no cache — propose runs up to 5x/round, a dict keyed on
  tuple(seq) saves repeats, possibly across rounds; C strip unjudged (cannot
  see whether evaluate produces the same final states as mean_shape_fitness).
  (2) B_gate drop: lean is RNG shift (one shared rng, D's batch consumes draws
  that change what B sees from round 2 onward; B's code path untouched), but
  unproven; with only 2 lines it could be partly noise. Cheap test: give each
  engine its own stream (random.Random(seed*100 + engine_offset)) in both
  runners, run the 6-round smoke, compare B's per-round trajectory. Adrian to
  re-send in task mode. The zip (mutagen-shared-grid-for-claude.zip, 397 KB,
  68 files) was handed to Adrian for Claude.

- CLAUDE SHARED-GRID OPTIMIZATION (2026-11-08, task mode, VERIFIED BY MUSE
  and ADOPTED): Claude ran the full zip (1 core, seed 11, 6 rounds). Findings:
  (1) the shared grid is NOT what makes the net arm slow — profiled 0.15s of
  8.4s (m0) and 0.215s of 22.4s (l0), ~1-2% of net-arm time; 89-92% is in
  score_fam. My "slower" reading was a cache artifact (arms back-to-back in
  one process). In fresh processes: random m0 2.8s, l0 6.5s; net m0 3.7s, l0
  9.5s — net is ~1.3-1.5x slower, not several times. Most of the gap is
  matched_probe (runs only on the net arm every 5 rounds; with
  NET_PROBE_EVERY=0 net m0 2.8s / l0 7.5s vs random 2.8s / 6.5s). (2) His
  changes in run_net_engine.py: D strip calls apply_sequence_fast directly
  (same seed 777, illegal='skip') instead of run_seq (skips assess_trace +
  value_ok); NetProposer caches the grid per sequence (dict keyed on
  tuple(seq)); A strip untouched (RMB.evaluate already memoized). Speedup:
  shared_grid calls 30 -> 16, profiled time 0.215s -> 0.097s on net l0.
  VERIFIED BY MUSE: 22/22 net tests pass; compare_shared_grid.py: 201
  sequences, 0 mismatches (bit-identical); 6-round smoke completes and final
  sequences match the baseline smoke exactly (random m0 FRESH5, l0 FRESH5;
  net m0 FRESH9, l0 FRESH6). Backup: run_net_engine.py.before-claude-opt.
  His files: run_net_engine.py (adopted), diag_four_engine_isolated.py,
  compare_shared_grid.py (all in restart/).
- B_GATE DROP INVESTIGATION (2026-11-08, Claude + Muse verification): at 6
  rounds the drop does NOT reproduce — B_on_gate identical across pre-fix,
  adopted, and isolated runners (m0 7, l0 5.5). The 50-round drop (7.00 ->
  4.50) is still unexplained; neither Claude nor Muse ran the 50-round
  four-engine verification. TWO LEAK CHANNELS CONFIRMED BY MUSE: (1) shared
  RNG stream — all four engines draw from one random.Random(seed); D's draws
  depend on Bank D, so a different Bank D changes what A/B/C see from round
  2 onward; (2) shared MACROS registry — DiverseSimpBank.add() writes
  MACROS[name] = combo, so SIMP* macros sit in the global registry during
  the run (Muse verified: up to 7 by round 6 in m0 seed 11; Claude counted
  up to 10) and macro_insert samples from all of MACROS, so A/B/C CAN propose
  them. CORRECTION TO CLAUDE'S "DECISIVE TEST": Muse could NOT reproduce
  "isolated champions match pre-fix in every round." The isolated diag
  diverges from pre-fix at round 2 in both lines (m0: A R2/R4, B R2-R6; l0:
  A R2-R6, B R5-R6). Reason: splitting D onto its own stream does NOT restore
  the pre-fix stream for A/B/C — in pre-fix D consumed draws from the shared
  stream, so A/B/C's round-2+ draws shift either way. The isolated version
  is a third random trajectory, not a restoration. ALSO: at 6 rounds no SIMP*
  appears in any A/B/C champion, so the observed adopted-vs-pre-fix divergence
  at 6 rounds is RNG, not the SIMP* leak. The SIMP* leak is a real mechanism
  that could bite at 50 rounds but has not bitten at 6. OPEN DESIGN DECISION
  (Adrian's call, Claude left the shipped runner unchanged): whether A/B/C
  should be blind to D's macros, and whether each engine gets its own RNG
  stream. The diag script (diag_four_engine_isolated.py) is the isolated
  version Claude tested with — it is NOT the shipped runner.

- B_GATE DROP — RESOLVED (2026-11-08, Claude's 50-round runs + Muse
  verification): the drop does NOT reproduce. Claude ran all three variants
  at 50 rounds, seed 11, both lines (~5 min each on 1 core): pre-fix B_gate
  7/6 (mean 6.5), adopted 7/5.5 (mean 6.25), blind 7/6 (mean 6.5). No 4.5
  anywhere. Muse verified every number in his JSONs (fe50_pre.json,
  fe50_adopted.json, fe50_blind.json) plus all divergence points: adopted vs
  pre-fix B first differs R8 (m0) / R5 (l0); blind vs pre-fix first differs
  A/B/C R4/R5/R27 (m0) and R9/R10/R16 (l0); finals m0 A CRUNCH6/CRUNCH5
  (pre/blind), C SHAPE1/SHAPE2. Blinding changes D: m0 D_simp 0.277 -> 0.204
  (pre-fix 0.161), D_gate 5.0 -> 6.0; l0 D_simp 0.326 vs 0.320. BASELINE
  MISMATCH EXPLAINED (Muse verified): Claude's pre-fix l0 B_gate 6 vs my
  Nov 7 baseline 7 is the calculus VOCAB change (28 -> 29). Muse re-ran the
  pre-fix runner with DERIV_EXPAND removed (VOCAB 28) at 50 rounds, seed 11:
  it reproduces the Nov 7 baseline EXACTLY — all 50 rounds, all champions,
  both lines (m0 B_gate 7, l0 B_gate 7, l0 C_gate 3.5, D_simp 0.037/0.277).
  VERDICT: B_gate is noise-sized (0.5 steps, one seed, two lines); the leak
  is real (champions diverge after D banks) but not shown harmful (no gate
  cost at 50 rounds); blinding alone does not restore pre-fix behavior and
  changes D's results. Claude's read, endorsed by Muse: KEEP the adopted
  runner as it is. Only if paired comparisons across engines must be clean
  would both be done together (separate D stream + blinding), judged over
  several seeds. Claude's files: run_four_engine_blind_test.py,
  fe50_pre.json, fe50_adopted.json, fe50_blind.json (in /tmp/claude_fe50/;
  the blind runner is a separate copy, shipped files untouched).

- NET 50-ROUND COMPARISON WITH SHARED GRID (2026-11-08, Adrian's go "build
  run the 50 round"): full 10-line comparison (m0/l0 x seeds 11/22/33/44/55),
  both arms (random, net), 50 rounds, running in background from ~07:49 EST.
  Output: net_engine_results_shared_grid_50r.json; log /tmp/net50_shared_grid.log.
  First line done: random m0 s=11, FRESH41, gate 5.5, fresh 1, unseen 1,
  shape 50.0 (134s). Estimated total ~1-1.5 hours. When done, Adrian's
  direction is to KEEP ADDING ENGINES — the Frankenstein/chimera model is
  the point. Candidates on the shelf: Lexicon engine (Claude's recommendation),
  Adversary engine (proposed, not authorized). Adrian to choose the next one.

- NET 50-ROUND COMPARISON WITH SHARED GRID — DONE (2026-11-08, Adrian's go
  "build run the 50 round"): full 10-line comparison (m0/l0 x seeds
  11/22/33/44/55), both arms, 50 rounds, ~105 min total. Output:
  net_engine_results_shared_grid_50r.json. VERDICT: NULL ON TRANSFER, same
  as the 3-line verification — the shared grid did not change it. Final
  round: random gate 6.20 / fresh 0.90 / unseen 0.88 / shape 53.8; net gate
  6.50 / fresh 0.95 / unseen 1.00 / shape 52.2. Paired net-random (bootstrap
  95% CI over 10 lines): gate +0.30 (-0.2, 0.75), fresh +0.05 (-0.15, 0.3),
  unseen +0.125 (0, 0.35), shape -1.63 (-6.83, 3.55) — every interval
  includes zero. Matched-state probe: E[R] prior 0.707 -> net 0.854;
  E[delta] -0.238 -> -0.091; P(improve) 0.0252 -> 0.0167. The net still
  learns CAUTION, not discovery — it loses less per edit, but is less likely
  to pick an improving one. The defensive gain grows over the run (+0.074
  rounds 1-15, +0.186 rounds 16-30, +0.174 rounds 31-50) but does not turn
  into better champions. Claude's open call stands: the net needs a harder
  start or a harder yardstick. NEXT (Adrian's direction): keep adding
  engines — Frankenstein/chimera is the point. Merged waiting list (14):
  Engine E Calculus, Chimera Relay, Engine C bank fix, engine isolation,
  net across all four engines, Engine H Hostile Wall, Lexicon engine,
  Adversary engine, Priority engine, harder test, combined yardstick,
  external evaluator, full priority equation (clamp/log), Protected-Key
  Sparring / attention-as-sparring. Adrian to choose the next one.

- ABC LAYER, DESIGN REFINEMENTS (2026-11-08, Adrian's words, folded into
  claude-prompt-abc-layer-2026-11-08.md): (1) the net does NOT pick the
  winner — it proposes at the start, the loop picks the winner at the end,
  reward flows back as credit when its sequences win, recorded in the
  color-coded token ledger (hue = edit class, saturation = confidence,
  brightness = EMA credit). The net learns what works best by watching which
  of its proposals end up winning. No judge/selector role for the net.
  (2) Per-axis percentile rewards: a specific bonus when the net's child
  lands in the top slice (e.g. 75th/90th percentile) of a strip's score
  distribution. Normalizes across axes on different scales and pays directly
  for the broadly-fit winner — top slice of EVERY axis, not just a better
  average. (3) The hill is more engines, but only if the net is SCORED on
  them — seeing four strips is not scoring on four strips. The four strips
  (one per engine) are already in the state; the reward must use them.

- ABC LAYER — BUILT BY CLAUDE, VERIFIED BY MUSE, ADOPTED (2026-11-08,
  Adrian's idea, prompt claude-prompt-abc-layer-2026-11-08.md): new
  restart/abc_layer.py (ABCLayerProposer: Net A minimalist / Net B
  maximalist / Net C random; all_propose_keep_best selection, 7/7/6 budget;
  REINFORCE credit strictly partitioned per net; joint yardstick transfer +
  gate/7 + max(0,shrink) + shape/100; HeadroomBank of C/D sequences;
  PercentileTracker, 120-variant window, 75th-percentile threshold, +0.05
  per axis, +0.10 synergy for all-4-axes top slice), restart/test_abc_layer.py
  (22 tests), restart/diag_abc_temperament.py, run_net_engine.py wired with
  arm="abc" (random/net arms untouched — Muse verified: own 6-round smoke
  reproduces random FRESH5/FRESH5 and net FRESH9/FRESH6 exactly).
  VERIFIED BY MUSE: 22/22 net tests + 22/22 ABC tests pass in my tree;
  6-round smoke completes for all three arms, both lines, finals match
  Claude's exactly (abc m0 FRESH4, l0 FRESH1); temperament diagnostic
  reproduces his numbers exactly. HONEST CAVEATS (Muse's checks, not
  Claude's claims): (1) the temperament difference is TINY — TV(A,B)
  0.018-0.021 sits at the untrained-noise floor (original net tests:
  untrained vs prior TV <=0.018); P(improve) diffs ~0.004 (0.6397 vs 0.6360
  headroom, and Net B is slightly WORSE on the other two states); op-mass
  shifts ~0.5pp. The two nets have barely diverged after 6 rounds.
  (2) The percentile "maximalist advantage" is a call-count artifact:
  Net B earned +5.30 vs Net A +3.40 in TOTAL, but B was called 124 times
  vs A's 66. Per call: diagnostic A 0.0515 vs B 0.0427 (A ahead); smoke m0
  tied (0.048 vs 0.047); smoke l0 B slightly ahead (0.089 vs 0.080). No
  consistent per-call edge. (3) The broadly-fit synergy bonus (+0.10)
  NEVER fired in the smoke run — smoke_abc_6r.json shows all_fired: 0 in
  every round of both lines, contradicting the report's parenthetical
  "achieved 2 times during l0 seed 11 run". (4) ABC 6-round gate 5.00 is
  the lowest of the three arms (random 6.25, net 5.75) but shape is highest
  (54.1 vs 50.4/49.6) — 6 rounds, 2 lines is noise either way. VERDICT:
  built and working, temperament NOT yet proven to matter — the maximalist
  is maximalist in training setup, not yet in behavior. Needs a longer run
  to see if the temperaments actually separate. Backup:
  run_net_engine.py.before-abc-layer.

- ABC 50-ROUND COMPARISON (2026-11-08, Adrian's go "cycle it 50 times"):
  full 30-line comparison (m0/l0 x seeds 11/22/33/44/55), all three arms
  (random, net, abc), 50 rounds, running in background from ~14:36 EST.
  Output: net_engine_results_abc_50r.json; log /tmp/net50_abc.log. The
  question: do the temperaments separate over 50 rounds (TV, P(improve),
  percentile bonuses per call, synergy-bonus firing), and does the abc arm
  beat random/net on gate/fresh/unseen/shape. Estimated total ~3-3.5 hours
  (last 2-arm run took ~105 min; abc arm is slower than net).

- CLAUDE C ACCELERATOR (2026-11-08, relayed by Adrian, VERIFIED BY MUSE —
  NOT ADOPTED): Claude built accelerator.py + fast_accel.c/.so (C preorder
  traversal + replace_at_path, sort_key/render caching, sequence expansion
  + shape-fitness caching), auto-installed via a try/except hook in
  run_net_engine.py and abc_layer.py that silently skips on failure. Target
  is the real bottleneck — Gemini's "89% of time in tree searching" matches
  Claude's profile (89-92% of net-arm time in score_fam). VERIFIED BY MUSE:
  the .so loads on my machine; 22/22 net tests + 22/22 ABC tests pass with
  it active. BUT IT CHANGES RESULTS: my accelerated 6-round smoke gives
  finals matching Claude's smoke_abc_6r_opt2.json (random l0 FRESH2, net m0
  FRESH3, net l0 FRESH2, abc m0 FRESH5, abc l0 FRESH3), NOT the baseline
  (FRESH5/FRESH5/FRESH9/FRESH6/FRESH4/FRESH1) — diverging from round 1 in
  4/6 lines. Claude's smoke_abc_6r_opt.json matches the baseline exactly,
  but that run was almost certainly made with the accelerator INACTIVE
  (the silent except-pass hook hides a failed load), so it is not evidence
  the accelerator preserves results. Speedup on my 6-round smoke is modest
  (~58s vs ~73s unaccelerated, ~20%), not the per-function 2.8x/1.5x
  claimed. VERDICT: do NOT adopt as-is. An optimization must be
  bit-identical (the rule Claude's and Gemini's speedups both met); this
  one is not. Likely cause: the C preorder traversal order differs from
  Python's (move site selection depends on traversal order). Needs a fix
  + a bit-identical re-verification before any adoption. The running ABC
  50-round cycle is unaffected (it loaded the pre-accelerator code at
  startup). Files kept in /tmp/claude_abc_opt/; NOT installed in restart/.

- CLAUDE C ACCELERATOR v2 (2026-11-08, relayed by Adrian, VERIFIED BY MUSE
  — ADOPT AFTER THE 50-ROUND RUN): Claude dropped the C accelerator
  entirely (no accelerator.py / fast_accel.* in the v2 zips) and replaced it
  with a pure-Python optimization: score_four_strips() in abc_layer.py now
  takes the already-computed shared grid (shared=sg) and reads the A/C/D
  strips from it instead of recomputing RMB.evaluate() + mean_shape_fitness()
  (the reuse Claude and Gemini both proposed). The run_net_engine.py hook
  is gone; run_net_engine.py is byte-identical to the adopted version.
  VERIFIED BY MUSE: 22/22 net tests + 22/22 ABC tests pass in the v2 tree;
  Claude's smoke_clean_6r.json matches the baseline on all 6 finals, and
  my own two v2 smoke runs also match on all 6 finals — BIT-IDENTICAL.
  (The old opt2 file is kept in the zip as the record of the broken v1.)
  Speedup could NOT be fairly measured — the 50-round ABC cycle is hogging
  the single CPU during verification — but the optimization removes
  redundant evaluate + shape-fitness work per PState by construction.
  ADOPTION HELD until the 50-round ABC cycle finishes, to keep that run's
  provenance clean (it loaded the pre-v2 code at startup). Then install
  abc_layer.py (v2) in place of the adopted one. Files in /tmp/claude_abc_opt2/.

- SINGLE-NET REDESIGN (2026-11-08, Adrian's corrections — DESIGN IN PROGRESS,
  build authorized, talk first): the ABC layer was built as THREE nets
  (A minimalist, B maximalist, C random) on Muse's wrong answer to Adrian's
  "why are there two nets" — Muse said one net can't be both temperaments.
  Adrian corrected it: there is supposed to be ONE net. SETTLED: one net,
  two modes (A minimalist, B maximalist); C stays as the random control,
  not a net. Minimalist/maximalist are defined by WHAT IS PAID, not by the
  net's attitude: minimalist = paid on one axis (transfer only),
  maximalist = paid on four axes (transfer + gate + shrink + shape).
  The net's motive is always the same — maximize the reward, full effort
  either way; "cautious"/"bold" are our words for what full effort looks
  like under a narrow vs wide paycheck. Lab law: no such thing as cheating.
  REWARD RULE (Adrian): the net is paid ONLY for successfully predicting
  sequences that make it through the machine — no partial credit on
  individual strips. The four-axis joint reward + percentile bonuses from
  Claude's ABC build are NOT the design. SCORER RUBRIC (Adrian, from the
  10x10 times-table image): each strip is an axis, graded 1–10; four
  strips = a 4-axis chart (radar); combined grade = PRODUCT of the four
  axis grades, max 10,000, darker = higher. Diagram updated:
  workspace/your_files/mutagen-abc-dataflow-diagram.png (v2, radar rubric
  in the scorer box; micro phase now shows one net, two modes + control).
  OPEN: (1) what counts as "through the machine" — the sequence becoming
  the round's advancing champion, or also passing the gate? (2) how the
  net knows its mode — a mode flag in its input (Muse's call), separate
  training rounds per mode, or no modes with temperament emergent?
  (3) the 50-round three-net cycle still running — kill it or let it
  finish for the temperament-separation answer?

- SINGLE-NET DESIGN, CONTINUED (2026-11-08, Adrian's answers):
  * THE MACHINE = the cross-examination stage, the scorer. A sequence
    makes it through when it reaches the scorer AND has the best 4-axis
    distribution there. That is the survival criterion the net is paid to
    predict.
  * THE GUESS: the net guesses BEFORE. It proposes its shape — its
    prediction of the color distribution — before the mutation runs.
    Scored on the WHOLE distribution at once, via PERCENTILE bands from
    the empirical-rule bell curve (68% / 95% / 99.7%): the tighter the
    band the actual distribution lands in, the better the guess.
  * A UNIT = one edit. Whatever gets banked as a unit is a unit (a banked
    macro counts as one unit, not its component edits).
  * "MODE" IS MUSE'S WORD, NOT ADRIAN'S — he asked "wdym mode." The
    switch between minimalist/maximalist as a setting on the net is
    Muse's framing; how the net knows which temperament to use is still
    an open question in Adrian's terms.
  * THREE-NET 50-ROUND CYCLE ENDED 2026-11-08 ~17:35 EST on Adrian's
    word ("end the three net"). Partial results preserved in
    net_engine_results_abc_50r.json: 25/30 lines (random 10 + net 10 +
    abc m0 5; abc l0 never ran). The three-net structure is dead; the
    single-net version replaces it.

- ABC 50-ROUND PARTIAL RESULTS (2026-11-08, run ended on Adrian's word;
  25/30 lines: random 10 + net 10 + abc m0 5; abc l0 never ran). Final
  round means: random gate 6.20 / fresh 0.90 / unseen 0.88 / shape 53.8;
  net 6.50 / 0.95 / 1.00 / 52.2; abc 7.00 / 0.95 / 1.00 / 45.9.
  Paired on m0 (5 seeds): abc−random gate +0.60, fresh −0.05, unseen
  +0.00, shape −6.4; abc−net gate +0.40, fresh −0.05, unseen +0.00,
  shape −5.4. HEADLINE: abc maxed the gate (7.0) on all 5 m0 lines —
  the only arm to do that — but shape paid for it (45.9 vs ~53).
  Fresh/unseen flat. TEMPERAMENTS DID SEPARATE over 50 rounds (unlike
  the 6-round smoke's TV ~0.02): Net A moved far from the prior
  (TV 0.42, entropy 3.97 vs prior 4.61) and actually learned to IMPROVE
  (matched-probe P(improve) 0.63 vs prior 0.34, E[delta] +0.01);
  Net B stayed near the prior (TV 0.19, entropy 4.44, P(improve) 0.44,
  E[delta] −0.09). BACKWARDS from the design: A is the one that learned,
  B barely moved. Synergy bonus DID fire in the long run (A 61, B 90
  across the 5 lines; 0 times in the 6-round smoke). Per-call percentile
  bonus still favours A (0.087 vs 0.080). Net A became a near-pure
  inserter (insert mass ~0.99); B kept some replace (~0.06).
  CAVEAT: dead three-net structure, 5 lines, m0 only — a record, not a
  verdict on the single-net design. The separation itself is the
  specialist problem Adrian named: the split just re-created it.

- SINGLE-NET PREDICTION MACHINE — BUILD AUTHORIZED 2026-11-08 ("lets build
  the new machine"). Prompt + bundle handed to Adrian for Claude:
  workspace/your_files/claude-prompt-single-net-2026-11-08.md and
  mutagen-single-net-for-claude.zip (147 files, ~3 MB: full restart/
  tree + prompt + protocol + data-flow diagram + partial ABC results).
  THE BUILD: retire abc_layer.py (three nets dead); arms random + net
  only; the single net chooses a mutation AND proposes its shape (4-axis
  mean + spread, predicted BEFORE the mutation runs); token tracker
  color IDs (one edit = one unit, banked macro = one unit); scorer
  grades 1–10 per axis, combined grade = product (max 10,000); the guess
  is scored on the whole distribution at once by empirical-rule
  percentile bands (68 / 95 / 99.7); training on prediction accuracy
  ONLY — no partial credit, no joint-yardstick reward, no percentile
  bonuses as a reward. Loop unchanged (micro → scorer → keep-best →
  macro/crunch/bank → advance → gate). New files: scorer_rubric.py,
  test_single_net.py, smoke_single_net_6r.json. Verification owed:
  tests pass, 6-round smoke for random + net, per-round prediction
  accuracy reported. The diagram's "MODE A / MODE B" labels are
  superseded — there are no modes. One net, one job: predict the shape.

- SINGLE-NET PREDICTION MACHINE — BUILT BY GEMINI, VERIFIED BY MUSE,
  ADOPTED 2026-11-08 (Claude timed out, so Adrian gave the build to Jim).
  Gemini's build: scorer_rubric.py (NEW, 4-axis rubric + percentile
  scoring), test_single_net.py (NEW), net_policy.py / net_tokens.py /
  run_net_engine.py (single net + shape prediction + rubric wiring).
  abc_layer.py, test_abc_layer.py, diag_abc_temperament.py REMOVED.
  Backups: *.before-single-net. VERIFIED BY MUSE: 22/22 net tests +
  22/22 single-net tests pass in Gemini's tree AND in my tree after
  adoption; my own 6-round smoke reproduces Gemini's smoke EXACTLY
  (random FRESH5/FRESH5, net FRESH12/FRESH11; bands random all 68, net
  m0 68,95,95,95,95,99.7, net l0 68,95,99.7,99.7,99.7,99.7; pred_rew
  0.680/0.680/0.913/0.936). GEMINI'S SHORTCUT FIND CONFIRMED: the
  untrained net now starts at the neutral rubric midpoint (mean 5.5,
  spread 1.15, band 68 in round 1) and climbs as it learns (z falls
  2.07 → 0.98 on m0); the shape head's spread is clipped to [0.35,
  4.0] and trained by regression toward the actual spread, so the
  wide-spread shortcut is closed. CAVEATS (minor, not blockers): the
  band LABELS follow Adrian's wording (tightest match = "99.7"), which
  is the reverse of the textbook empirical-rule naming (tightest =
  68%) — the reward ordering (tighter = higher) is correct. The
  per-unit credit blends the whole-distribution reward with the unit's
  own band (0.5/0.5), so the token-level signal is a mix, not pure
  whole-distribution. The v2 shared-grid reuse lives on inside
  scorer_rubric.score_four_strips; the C accelerator stays unadopted.
  The three-net ABC layer and its 50-round partial results are now
  history only. Next: a longer run of the single net to see whether
  the prediction keeps improving past round 6.

- SINGLE-NET 50-ROUND RUN LAUNCHED 2026-11-08 ~18:18 EST (Adrian's go
  "okay lets run it"). Command: PYTHONHASHSEED=0 NET_ARMS=random,net
  NET_SEEDS=11,22,33,44,55 NET_ROUNDS=50
  NET_OUT=net_engine_results_single_net_50r.json, nohup, pid 11317
  (98% CPU confirmed). Log: /tmp/net50_single.log. Scope: 20 lines
  (random+net x m0+l0 x 5 seeds), 50 rounds. Estimated ~2 h (the last
  2-arm 50-round run took ~105 min for the same shape; the single-net
  arm does extra shape-prediction + rubric work). When it finishes,
  report: final-round gate/fresh/unseen/shape per arm; whether the net's
  prediction keeps improving past round 6 (band hits and z over rounds);
  paired net−random differences with CIs. The dead three-net ABC run's
  partial file (net_engine_results_abc_50r.json, 25/30 lines) stays as
  history only.

- PARALLEL RUN KILLED BY VM RESTART 2026-11-08 ~18:52 EST (same restart
  that hit the AWS login in the main chat). All 5 seed processes died;
  /tmp logs wiped. Only 5/20 lines had finished (random m0 x 5 seeds;
  final gate 5.5/6.5/7/6/7, fresh 1, unseen 1, shape 46-62) and were
  saved in the per-seed JSONs. RELAUNCHED ~19:41 EST, same 5-process
  split, fresh output files, logs now in restart/ (net50_single_s*.log)
  so a restart can't wipe them. Pids 7346-7350, all 5 confirmed
  running. Est ~20-30 min.

- STATUS 2026-11-08 ~20:12 EST: 7/20 lines done in ~30 min. Seed 22's
  process DIED silently after its 1st line (no traceback; 5 procs x
  ~1.2 GB each exceeded the ~8 GB box, ~900 MB free at check — OOM
  kill is the working explanation). 4 procs alive (seeds 11/33/44/55).
  CORRECTION to the 20-30 min estimate: the box has 4 visible CPUs but
  only 1.5 shared CPUs of capacity, so each process gets ~30% of a
  core — the parallel speedup is ~1.5x, not 4x. Remaining 13 lines at
  the current aggregate rate (~4 min/line) is ~50 min more. WATCHDOG
  installed (restart/net50_watchdog.py, pid 10525, log
  net50_watchdog.log): checks every 60 s, knows each live process's
  seed from /proc/<pid>/environ, relaunches a dead seed only when
  <4 procs are alive AND >1500 MB is free. It will bring seed 22 back
  (fresh file, redoing its 1 finished line) once a slot frees up.
  Note: the net arm runs after the random arm in each process, so no
  net lines have finished yet — random m0 gates 5.5-7, random l0 6,6.

- SPEED PROFILE 2026-11-08 ~20:15 EST (Adrian: "we need to add speed
  gains"): cProfile of 2 lines x 3 rounds (random arm, 22.3M calls,
  67.9 s wall under CPU contention). Top self-time: preorder_iter 11.5 s
  (tree walk for move sites), isinstance 4.6 s (7M calls), __hash__
  ~6 s tottime / ~13 s cumtime (2.2M calls), normalize 3.2 s / 10.3 s
  cumtime, sort_key 1.8 s / 5.1 s, validate ~1.9 s / 6 s. Cache check
  (1 line x 3 rounds): normalize 100,769 hits / 19,763 misses (84%),
  render 116,946 / 5,417 (96%), currsizes far below maxsize — caches
  are healthy and NOT thrashing, so no cache-sizing win exists. The
  code is already memoized everywhere (hash, normalize, render,
  preorder, sites, validate, Nov 7 speedup). Remaining cost is
  genuinely NEW work per candidate: each new tree pays hash + normalize
  + validate + walk once. VERDICT: no safe big code win left; the
  remaining levers are (a) a bigger machine (cloud — the real lever),
  (b) fewer candidates/rounds (changes the experiment), (c) a rewrite
  of the tree layer (incremental site-finding, cheaper dispatch —
  real but risky, needs golden-test verification). Do NOT re-profile
  from scratch; this is the standing answer until the code changes.

- SPEEDUP BRIEF PREPARED 2026-11-08 ~20:22 EST (Adrian's workflow:
  Claude or Gemini builds the speedup; Muse verifies with a small
  smoke test here, they corroborate by running the same smoke there).
  Trust is in the RESULTS, not the code: the optimized code must
  reproduce the reference bit-identically or it does not go in — the
  C accelerator was rejected on exactly this bar, the shared-grid opt
  passed it. Package in ~/workspace/your_files/:
  mutagen-speedup-brief-2026-11-08.md (goal, measured profile, cache
  data, acceptance bar) + mutagen-speedup-for-claude.zip (68 files:
  restart/*.py except the watchdog, smoke_single_net_6r.json,
  golden_check.py, golden_new.json, golden_hashes_new.json).
  Acceptance bar: 6-round smoke bit-identical to
  smoke_single_net_6r.json; golden_check passes; test_single_net 22/22
  + test_net_policy 22/22 + test_opt pass; reported speedup >= ~1.3x
  or not worth installing. CORRECTION 2026-11-08 ~20:24 EST (Adrian):
  Gemini 4 CAN read zips (switch to Gemini 4 in the model settings) —
  the old "Gemini cannot read zips" limit was the older model. The zip
  works for both Claude and Gemini 4; no single-file version needed.

- SINGLE-NET 50-ROUND RUN COMPLETE 2026-11-09 ~03:40 EST (merged file
  net_engine_results_single_net_50r.json, 20/20 lines). Final-round
  means: random gate 6.20 / fresh 0.90 / unseen 0.875 / shape 53.84
  (gate==7 in 3/10); net gate 6.30 / fresh 0.95 / unseen 1.00 / shape
  49.52 (gate==7 in 6/10). Paired net-random (same line+seed), all
  CIs include zero: m0 gate +0.30 [-0.09,+0.69], fresh 0, unseen 0,
  shape -5.40 [-11.87,+1.07]; l0 gate -0.10 [-1.19,+0.99], fresh +0.10,
  unseen +0.25 [-0.13,+0.63], shape -3.25 [-11.12,+4.61]. VERDICT:
  TRANSFER IS NULL (same as the old policy net). The net maxes the
  gate more often and has perfect unseen, but nothing is significant.
  PREDICTION: does NOT keep improving past round 6 — it peaks in
  rounds 11-20 (mean pred_rew 0.996, 98/100 bands at 99.7) then
  DECLINES to 0.900 by rounds 41-50, with 0-band (z>3) hits appearing
  only in rounds 31+ (2 in 31-40, 5 in 41-50). Seed 22 net m0 was
  the best single prediction line (pred_rew 0.987, FRESH19, gate 7).
  The 50-round run needed a rescue: seed 22's process died twice
  (OOM); its net lines were finished with a net-only rerun on the
  OLD code to keep the comparison on one code version.
- SPEEDUP PACKAGE VERIFIED 2026-11-09 ~04:00 EST (Gemini-built from
  Adrian's brief, zip workspace/user/files/mutagen-single-net-speedup__1.zip;
  verified in scratch dir anchorforge/speedup-verify/, live tree
  untouched). ALL CLAIMS PASSED. Diff: exactly 5 files changed
  (expr.py, fastmoves.py, run_net_engine.py,
  run_two_engine_fresh_bank.py, shape_fitness.py); moves.py,
  detectors.py, ledger.py, run_marketplace.py, tests and golden files
  byte-identical. 6-round smoke: my optimized run is BIT-IDENTICAL
  to my baseline re-run (secs stripped). NOTE: vs the STORED
  reference file there is a last-bits float difference in the net's
  round-1 train loss — but the baseline re-run shows the EXACT same
  difference, so it is configuration drift in the reference file,
  not a package change. Golden: byte-for-byte identical (600 traces,
  800 eval, 120 verify). Tests: test_single_net 22/22,
  test_net_policy 22/22, test_opt 8/8 (incl. smoke 25/25, lexicon
  10/10). Speedup measured here (clean, box quiet, back-to-back):
  6-round smoke 35 s -> 11 s = 3.18x (claim 3.21x); 50-round net m0
  seed 11: 151 s -> 45 s = 3.36x (claim 3.56x); net l0 533 s -> 162 s
  = 3.29x. cProfile calls: baseline 110.35M -> optimized 18.45M =
  5.98x fewer (claim 5.37x; my baseline 110.35M matches their
  110.84M within 0.5%). Mechanism confirmed in the files (12-bit
  subtree masks, precomputed _h/_nc/_dp/_rank/_norm/_ok,
  norm_add/norm_mul/norm_pow/replace_and_normalize, per-site memo).
  ADOPTION: HELD for Adrian's go. If adopted, copy the 5 changed
  files into restart/ with .before-speedup backups; the 50-round
  results above stay valid (they were run on the old code, and the
  new code is bit-identical on every check).
- SPEEDUP ADOPTED 2026-11-09 ~04:08 EST (Adrian's go "install the
  speedup"). The 5 files were copied into restart/ with
  .before-speedup backups (no runs in progress at install time).
  Post-install verification in the live tree: 6-round smoke
  BIT-IDENTICAL to the baseline re-run; golden byte-identical;
  test_single_net 22/22, test_net_policy 22/22, test_opt 8/8. The
  speedup is now the live code. The 50-round results above stand
  (run on the old code; the new code reproduces them exactly).
- TARGET DRIFT — open design problem, briefed to Claude 2026-11-09:
  the net's prediction peaks in rounds 11-20 (pred_rew 0.996) and
  declines to 0.900 by rounds 41-50, with 0-band hits only in
  rounds 31+. Working hypothesis: the score distribution drifts as
  champions lengthen and the bank fills, so predictions trained on
  all past rounds equally go stale. Package:
  mutagen-target-drift-brief-2026-11-09.md +
  mutagen-target-drift-for-claude.zip (live tree incl. speedup +
  net_engine_results_single_net_50r.json). Acceptance bar: late-round
  prediction improves (rounds 41-50 pred_rew above the 0.900
  baseline, fewer 0-band hits) with no early-round (1-20) or
  transfer regression; tests + golden still pass.

- DRIFT-FIX PACKAGE RECEIVED 2026-11-09 ~07:17 EST (Claude-built,
  zip workspace/user/files/mutagen-drift-fix__1.zip). PRELIMINARY
  VERIFICATION (scratch dir anchorforge/drift-verify/, live tree
  untouched) — ALL CLAIMS CHECKED OUT. Diff: only net_policy.py and
  run_net_engine.py differ (the latter is a single hook line:
  policy.observe_round(shape_eval["actual_distribution"])).
  Mechanism: moving anchor (count-adaptive EMA, alpha_n =
  max(0.3, 1/n), neutral round 1), bounded head (residual +-1.5 mean,
  +-0.4 log-spread), head LR 0.04 -> 0.004. Recomputed from THEIR
  result files: per-block pred_rew 0.964 / 0.997 / 0.984 / 0.989 /
  0.986; 0-band hits 0/0/1/0/0 (total 1); overall 0.984; finals gate
  6.90 / fresh 1.00 / unseen 1.00 / shape 51.63. Random arm IDENTICAL
  to my baseline (no differing runs). Paired bootstrap recomputed
  with the repo's own paired_boot: gate +0.70 (0.3, 1.15), fresh
  +0.10 (0, 0.3), unseen +0.12 (0, 0.35), shape -2.21 (-8.39, 4.96)
  — matches the relay exactly; baseline paired was gate +0.10
  (-0.5, 0.6), shape -4.33 (-8.97, 0.22). Smoke in scratch tree:
  prefix-equivalent to their 50-round first 6 rounds except 1-ULP
  float noise in train loss/grad_norm (cross-machine artifact;
  same as the reference-file drift). Tests 22/22, 22/22, 8/8.
  Golden byte-identical to baseline. Speedup intact (smoke 11 s).
  DECIDING CHECK: my own independent 50-round run launched
  2026-11-09 ~07:20 EST in the scratch dir, SERIAL (one process,
  pid 3114) to avoid the OOM that killed seed 22 twice last time;
  est ~25 min. The gate paired interval is positive, but per
  Claude's own note (and the brief) do NOT read it as the net
  beating random on transfer — one run per line, 10 lines, no change
  aimed at transfer.

- DRIFT FIX VERIFIED + ADOPTED 2026-11-09 ~08:02 EST (Adrian's go
  "okay run it"). MY OWN independent 50-round run (scratch dir,
  drift-fix code, 20/20 lines, file my_drift_fix_50r.json)
  REPRODUCED Claude's numbers EXACTLY, block for block: per-block
  pred_rew 0.964 / 0.997 / 0.984 / 0.989 / 0.986; 0-band hits 0/0/1/0/0
  (total 1); overall 0.984; finals gate 6.90 / fresh 1.00 / unseen
  1.00 / shape 51.63; paired gate +0.70 (0.3, 1.15), fresh +0.10,
  unseen +0.12, shape -2.21 (-8.39, 4.96). My random arm identical
  to the baseline. ALL SIX acceptance criteria pass on my run:
  late rounds 0.986 > 0.900 with 0 zero-band hits in 31-50;
  early rounds 0.964 / 0.997 (no regression); task means better on
  all four (gate 6.90 vs 6.30, fresh 1.00 vs 0.95, unseen 1.00 same,
  shape 51.63 vs 49.52); tests 22/22, 22/22, 8/8; golden
  byte-identical; speedup intact (smoke 11 s). INSTALLED into
  restart/ with .before-drift-fix backups (net_policy.py,
  run_net_engine.py only). Post-install verification in the live
  tree: 6-round smoke matches my 50-round first 6 rounds (1e-12
  tolerance); tests 22/22, 22/22, 8/8; golden byte-identical. The
  drift fix is now the live code. NOTE: the gate paired interval
  is positive, but per Claude's own note do NOT read it as the net
  beating random on transfer — one run per line, 10 lines, no
  change aimed at transfer. The live 50-round baseline for future
  comparisons is now net_engine_results_single_net_50r.json (old
  code) PLUS my_drift_fix_50r.json (new code) — same seeds, same
  arms, different code versions.

- 100-ROUND LONG RUN COMPLETE 2026-11-09 ~10:42 EST (live tree,
  drift-fix code, 20/20 lines, net_engine_results_single_net_100r.json;
  merged via merge_100r.py, backup .before-merge). VERDICT: THE
  DRIFT FIX HOLDS TO ROUND 100. Determinism PASS (first 50 rounds
  of every line match the 50-round drift-fix run exactly). Per-block
  pred_rew rounds 51-100: 0.974 / 0.980 / 0.961 / 0.974 / 0.964
  (overall 0.977) vs 0.986 at rounds 41-50 — a MILD late sag, not
  a collapse; 5 zero-band hits total across 1000 net-rounds (1 in
  the first half, 4 in the second), vs 7 in rounds 31-50 pre-fix.
  Task flat round 50 -> 100: gate 6.90, fresh 1.00, unseen 1.00,
  shape 52.94 (up from 51.63). TRANSFER STILL NULL: paired
  net-random at round 100 — gate +0.50 (CI -0.1 to 1.4), fresh
  +0.03, unseen 0.00, shape +1.40 (CI -4.3 to 6.7); every CI
  includes zero. NOTE: the gate interval that looked positive at
  round 50 (+0.70, 0.3 to 1.15) does NOT hold at round 100 — it
  now includes zero. The net still does not beat random. Next step
  (Adrian's call): pick the next engine from the 14 waiting.

- TOURNAMENT OF MACHINES — design discussion Nov 9 (Adrian's idea,
  NOT built, NOT adopted). Problem: the net does the bare minimum
  (predicts safe, finds nothing better than random). Proposal: a
  population of whole single-net machines; fitness = TASK SCORES
  (what the net finds), not prediction accuracy; gate = beat random;
  losers discarded, winners copied with a shake. CORRECTION (Muse,
  Nov 9): the "+1.0 gate probe" bar proposed for the gate is
  IMPOSSIBLE — gate is saturated (random ~6.2/7, ceiling 7, max
  margin ~0.8). The gate bar must be smaller or on a different
  axis. OPEN QUESTION (Adrian): once machines beat random, where
  next? Answer agreed in discussion: ADD ENGINES — the engines are
  the new goals with headroom; the tournament is the floor (kills
  lazy), the engines are the moving ceiling (new things to learn).
  SEQUENCE REVISED Nov 9 (Muse's call, owned): ENGINES FIRST,
  then tournament. Reason: the tournament needs a signal to select
  on, and the current axes are saturated (gate/fresh/unseen near
  max) — there is almost nothing to select on. A new engine gives
  the tournament a real axis where machines differ. So the engine
  comes first to give the tournament something to work with; the
  tournament then selects on it. (Reverses the earlier
  'tournament first' note in this same entry.)

- ROADMAP (Adrian's plan, Nov 9): use the engines/modules to SLOWLY
  move the model from math transformations into language, physics,
  calculus. Math stays the FOUNDATION, kept SEPARATE from every
  other task. Each new domain is its own engine/task with its own
  yardstick. The NET bridges the gap between domains itself — we do
  NOT hard-code the connections; the understanding emerges from the
  net handling multiple separate tasks. Sequencing (Adrian's
  refinement Nov 9): calculus (Engine E — closest, still equations,
  Deriv node already in vocabulary, the bridge from math into
  physics) -> physics (equations + physical meaning) -> CODING (the
  intermediary — formal and rule-based like physics, but written to
  be read like language; yardstick is behavior-preserving
  transformation: the code still does the same thing after the
  change) -> language (furthest leap, needs a new representation).
  The yardstick generalizes at each step: math preserves VALUE,
  code preserves BEHAVIOR, language preserves MEANING. Physics,
  coding and language yardsticks are NOT yet fully defined (what
  counts as a good transformation in each is an open design
  question); calculus is the concrete next build.

- GEMINI'S ENGINE E IDEAS RECEIVED 2026-11-09 ~12:19 EST (file
  workspace/user/files/mutagen_engine_e_calculus_ideas.md).
  Fork: Path A (calculus first) — reasoning sound (exact/fast
  verification vs slow/noisy LLM judging; tournament needs an
  unsaturated axis now). Idea 1 (post-deriv unfreezing + Engine E
  with DiverseCalcBank): the Pow(base,1) FOSSIL BUG is CONFIRMED
  by Muse — differentiate() builds Pow(base,1) when exp==2,
  norm_pow does NOT collapse it, and the probe results show the
  fossils (2*y*x^1, 2*(1+x)^1) blocking DISTRIBUTE/COLLECT.
  Verify-on-calculus-probes for the calc bank is the right pattern
  (same as Engine D's simp bank). CORRECTION: the Deriv-traversal
  bug is REAL but lives ONLY in run_four_engine.py's override —
  nothing in the net-engine chain imports it, and base expr.py
  already traverses into Deriv — so it does NOT explain the net
  engine's calculus failure. Idea 2 (5th axis + asymmetric
  upper-tail bonus): CONFIRMED the net is blind to Deriv (zero
  Deriv references in net_policy.py; shared_grid strips A-D are
  polynomial only) and symmetric band scoring punishes upward
  breakthroughs (z uses absolute value; z>3 -> band 0). BUT it
  changes N_AXES 4->5 (combined grade max 10,000 -> 100,000),
  the most invasive of the three. Idea 3 (DERIV_MERGE +
  DERIV_LIFT): value-preserving and integer-exact for n in
  {2,3,4} within MAX_EXP=4; makes calculus two-way and directly
  addresses the stall at 2 distinct forms. The three ideas attack
  different layers (representation/bank, net/scorer, vocabulary)
  and are complementary. Awaiting Claude's three ideas to compare.

- POW(base,1) FOSSIL FIX — DONE 2026-11-09 ~12:23 EST (Adrian's go
  "fix the flaw"). Gemini's Idea 1 bug, confirmed and fixed by Muse
  in expr.py (backup expr.py.before-powfix): (1) differentiate()
  returned e.base when e.exp==2 instead of Pow(e.base,1);
  (2) norm_pow collapses Pow(b,1) -> b; (3) _normalize_cached
  collapses Pow(b,1) -> b on the r==4 path. VERIFIED: probe outputs
  are clean (CALC2 2*x*y + y^2, CALC3 x + 2*(1+x) — no ^1 fossils).
  Tests 22/22, 22/22, 8/8. Golden byte-identical before/after.
  6-round smoke matches the drift-fix installed smoke exactly.
  HONEST RESULT: M0 still passes only 1/5 calculus probes (CALC3,
  bounty 0.5) — the fossil fix alone does NOT unlock calculus.
  Gemini's prediction (CALC3 -> full 1.0 bounty, CALC1/CALC2
  unlocked) did NOT materialize for M0; the stall has deeper
  causes (M0's moves lack sites on post-derivative expressions).
  The fix is necessary but not sufficient — the full Engine E
  build (bank + ranking, possibly Idea 3's new moves) is still
  needed. Adrian to hand the fixed code to Gemini to run; Muse
  works on Engine E after that.

- ENGINE E BUILD HANDED TO CLAUDE 2026-11-09 ~12:35 EST. Adrian
  clarified Gemini was to run the tests to verify the pow fix —
  Muse had already run them (22/22, 22/22, 8/8, golden identical,
  smoke matches), so no re-run needed. Fresh bundle
  (mutagen-engine-e-for-claude.zip, live tree incl. pow fix) +
  build brief (mutagen-engine-e-build-brief-2026-11-09.md) given
  to Adrian for Claude to build Engine E. Brief: build the Engine
  E runner + DiverseCalcBank (verify on calculus probes) and
  Idea 3's DERIV_MERGE/DERIV_LIFT moves; Idea 2 (5th axis) only
  if it fits cleanly. Acceptance: M0/net passes >=4/5 CALC probes,
  bank >=6/8, smoke/tests/golden pass. Muse to verify Claude's
  build when it arrives (same relayed-package verification as
  before).

- ENGINE E BUILT BY MUSE 2026-11-09 (~12:45-13:10 EST) — Claude timed
  out, so Adrian had Muse build it directly (Gemini Argon available
  but not needed for the build). Two parts:
  (1) IDEA 3 MOVES: DERIV_MERGE (linearity: d/dv(A)+c*d/dv(B) ->
  d/dv(A+c*B)) and DERIV_LIFT (exact power-rule inverse: c*u^exp ->
  d/du(sign*u^(exp+1)) for |c|==exp+1, exp in {1,2,3}) added to
  moves.py + fastmoves.py; VOCAB now 33 (20 singles + 13 macros);
  MACRO13=(DERIV_MERGE,DERIV_EXPAND), MACRO14=(DERIV_LIFT,DERIV_MERGE,
  DERIV_EXPAND); both in NEW_MOVES. Backups moves.py.before-engine-e,
  fastmoves.py.before-engine-e. Probe: MACRO14 passes CALC1 bounty 1.0
  (full complex, 4 distinct states — Gemini's trace verified),
  CALC4 0.5, CALC5 0.5; MACRO13 passes CALC5 0.5. Stock sequences
  cover 4/5 probes; only CALC2 uncovered (2*x*y has two vars, can't
  lift under the single-var rule — multi-var lift is a known gap).
  Gemini's MACRO13-"bounty 1.0 complex" claim is WRONG: a 2-move
  macro can never reach 3 changing steps, so MACRO13 caps at 0.5.
  (2) ENGINE E RUNNER run_engine_e.py: 7 calculus anchors (CALC1-5 +
  CALC6 product-rule + CALC7 multi-derivative), DiverseCalcBank
  (verified on calculus probes, clone detection by calc behavior),
  calc_score = deriv_resolved * (0.5*pass + 0.5*shrink), base seeded
  in calculus territory (DERIV_EXPAND, EXPAND_POW, COLLECT).
  KEY FINDING: the loop first GAMED Engine E — it passed all 7 probes
  with polynomial moves and never resolved a Deriv (calc_score 0.0).
  Fixed by making the gate require deriv resolution on every probe
  and seeding the base with DERIV_EXPAND. RESULT (3 seeds x 6 rounds):
  mean calc_pass 0.952 — seeds 11 and 33 pass 7/7, seed 22 passes
  6/7; calc_score 0.714-0.786; bounty 5-7; bank fills with calculus
  combos (all contain DERIV_EXPAND). REGRESSION WORK: caught and
  fixed a real fast-path bug (DERIV_LIFT _site_params returned (0,)
  for non-liftable Muls, diverging fast/slow — fixed to check
  _deriv_lift_info); lexicon test VOCAB count updated (18->20
  singles, 29->33); loop golden regenerated (vocabulary change);
  test_net_policy draws 60k->200k (TV 0.0202->0.0114, sampling noise
  from larger key space, prior correct); reference smoke regenerated
  (pred_rew unchanged 0.944/0.936 — drift fix intact). Tests now:
  test_opt 8/8, test_net_policy 22/22, test_single_net 22/22,
  lexicon 10/10, test_macro_bank 15/16 (pre-existing failure).
  Files: restart/run_engine_e.py, restart/engine_e_results.json,
  restart/run_calculus_probe.py (now tests MACRO13/14).

- ENGINE P (PHYSICS) BUILT BY MUSE 2026-11-09 (~13:08-13:30 EST,
  Adrian's go "lets add a physics engine"). Design: kinematics +
  dimensional consistency. A lightweight dimension layer in
  run_engine_p.py (NOT in expr.py core): dimensions as (M,L,T)
  tuples; dimension_of() walks the tree (Add needs all terms same
  dimension; Deriv d/dvar has dim(inner)-dim(var)). Verified:
  d/dt(position)=velocity, m*v^2=energy, x0+v0 inconsistent.
  7 probes (P1 position, P2 velocity, P3 d/dt position, P4 d/dt
  velocity, P5 second derivative, P6 energy m*v^2, P7 impulse+
  momentum), all dimensionally consistent by construction.
  phys_score = dim_ok * (0.5*pass + 0.5*deriv_resolved). RESULT
  (3 seeds x 6 rounds): pass=1.0, dim_ok=1.0, phys_score=1.0,
  bounty=7 on ALL seeds — all 7 probes pass with full bounty and
  perfect dimensional consistency. TWO FIXES along the way:
  (1) clean textbook equations are already simplified (nothing for
  the loop to do) — probes rebuilt messy (repeated terms, factorable
  patterns) like the gate probes; (2) illegal="stop" killed sequences
  on probes without Derivs — switched evaluate to illegal="skip"
  (matches the calculus probe). The "skip" fix ALSO improved
  Engine E: all 3 seeds now 7/7, calc_score 0.929 (was 0.714-0.786).
  HONEST CAVEATS: (1) physics is SATURATED — phys_score hits 1.0 in
  1-2 rounds, the loop's existing moves were sufficient, it learned
  nothing new; physics is "solved" but gives no hard selection
  signal for the tournament. (2) The physics bank does NOT fill
  (bank=0): verify_combo requires a combo to fire densely on ALL
  probes, but the physics probes are diverse (some have Derivs,
  some don't), so no single combo fires on all of them — a known
  limitation of mint/verify for diverse probe sets. Tests all pass
  (test_opt 8/8, test_net_policy 22/22, test_single_net 22/22).
  Files: restart/run_engine_p.py, restart/engine_p_results.json.

- GEMINI'S ENGINE F (PHYSICS) PROPOSAL — VERIFIED BY MUSE 2026-11-09
  (~13:15 EST, file workspace/user/files/mutagen_engine_f_physics_proposal.md).
  VERIFIED CORRECT: (1) the dimension table + propagation rules match
  the live Engine P implementation; (2) all 7 of his PHYS probes are
  dimensionally consistent; (3) 6/7 claimed move chains produce
  value-correct results matching his targets (PHYS1,2,3,4,5,7 — the
  exact factored form differs slightly in a few, values are right);
  (4) the ADD_CANCEL dim_kill claim CONFIRMED by direct test —
  ADD_CANCEL injects '+ a - a' (acceleration) into an energy equation,
  making it dimensionally inconsistent (dim=None). WRONG: PHYS6's
  claimed target 2*m*v is WRONG — the chain gives 2*m*u + 2*m*v,
  because d/dv(m*u^2) = 0 (u is constant w.r.t. v); Gemini treated it
  as 2*m*u, which would need u to depend on v with du/dv=1.
  DESIGN GAP: CHAIN_STEP (Section 4) is NOT value-preserving under
  the current evaluator — the evaluator treats x and v as independent,
  so Deriv("t",f)=0, but CHAIN_STEP rewrites it as v*d/dx(f)+a*d/dv(f)
  (nonzero). It needs a time-dependent evaluation model, not just a
  new move. Also: his stricter dim_ok (EVERY intermediate state, not
  just final) is an improvement over Engine P's final-state-only
  check; his S_regime metric is vague (not implementable as stated);
  PHYS_BLOCKS generator is named but not specified. His probe set is
  BETTER/HARDER than Engine P's P1-7 (Hooke, relativistic dispersion,
  Konig) — a candidate upgrade for Engine P later. Adrian's direction:
  move on to coding (Engine G) next.

- GEMINI'S ENGINE G (CODING) PROPOSAL — VERIFIED BY MUSE 2026-11-09
  (~13:28 EST, file workspace/user/files/mutagen_engine_g_coding_proposal.md).
  VERIFIED CORRECT: (1) BOTH PHYS6 fixes work (d/dv(2*m*u*v) and
  d/du(m*u^2) both land on 2*m*v) — he owned the PHYS6 error and fixed
  it. (2) CHAIN_STEP evaluator mismatch correctly acknowledged.
  (3) CODE probe algebraic cores: CODE1 -> 2*x, CODE4 -> (1+t0)*(2+t0),
  CODE5 -> x*x (=x^2), CODE6 both branches expand to IDENTICAL forms
  (BRANCH_FOLD fires), CODE7 -> 2+y — all verified. (4) The 4 code
  moves (INLINE_LET, EXTRACT_CSE, BRANCH_HOIST, BRANCH_FOLD) are
  value-preserving by case analysis. WRONG: CODE2's BRANCH_FOLD will
  NOT fire as specified — EXPAND_SQUARE((a+b)^2) gives 2*a*b + a^2 + b^2
  but the written else-branch is a^2 + 2*a*b + b^2 (same value, different
  term order, NOT syntactically ==). Fix: BRANCH_FOLD must compare
  canonical/normalized forms, not raw AST equality. (CODE6 works
  because BOTH branches go through EXPAND_SQUARE.) IMPLEMENTATION
  COST: Let/IfPos are NOT free — adding 2 node types requires updating
  >=8 functions in expr.py (_preorder_rel, replace_at_path,
  _normalize_cached, node_count, symbols_of, validate, render,
  differentiate) + a new env-based evaluator (eval_prog). The claim
  that "all 18 moves already work inside code blocks" is true only
  AFTER that integration. Subtlety: symbols_of needs scoping awareness
  (a Let-bound var is not free) or ADD_CANCEL could inject a bound var.
  code_fitness metrics (E_compute/B_clean/R_read) are underspecified
  (like S_regime in physics) — need precise definitions. The language
  bridge (Let=pronoun, IfPos=discourse framing) is a nice analogy, not
  a verifiable claim. STATUS: proposal is mostly sound and ready to
  build from (with the CODE2 fix noted). Awaiting Adrian's go to build
  Engine G.

- ENGINE G (CODING) BUILT BY MUSE 2026-11-09 (~13:31-14:00 EST,
  Adrian's go "okay please fix it. and build G"). Design: behavior-
  preserving transformation of small programs. Two new node types in
  expr.py (Let rank 6, IfPos rank 7) + scope-aware substitute() and
  differentiate() (through Let via substitution, so d/dx of a bound
  var is correct) + 8 updated rank-switching functions
  (_preorder_rel, _nodes_with_mask, replace_at_path,
  replace_and_normalize, _normalize_cached, _symbols_frozenset
  [bound vars NOT free], validate, render). Four code moves in
  moves.py + fastmoves.py (VOCAB 33 -> 37): INLINE_LET (beta-
  reduction), EXTRACT_CSE (name a repeated subtree), BRANCH_HOIST
  (hoist a common term/factor out of IfPos), BRANCH_FOLD (collapse a
  dead IfPos). THE FIX (Gemini's CODE2 catch): BRANCH_FOLD compares
  CANONICAL (normalized) branch forms, not raw AST equality — the
  term-order difference (2*a*b + a^2 + b^2 vs a^2 + 2*a*b + b^2) no
  longer blocks the fold. Evaluator code_eval.py: eval_prog (pure,
  deterministic, env-based), behavior_ok (12 branch-stratified inputs,
  Let-inlined first so Deriv eval is scope-correct — the CODE7 catch:
  normalize() collapses d/dx(f) to 0 when f is a bound Var, so Lets
  must be substituted BEFORE normalizing a Deriv), scope_ok (unbound
  local / shadowing = Code Kill). Yardstick: code_score =
  behavior_ok * scope_ok * (0.5*pass + 0.5*shrink). RESULT (3 seeds x
  6 rounds): pass=1.0, behavior_ok=1.0, scope_ok=1.0 on ALL seeds;
  code_score 0.929/0.929/0.857; bounty 6.5/7/7. All 7 CODE probes
  verified (winning chains reach their targets, behavior preserved).
  REGRESSION: test_opt 8/8, test_net_policy 22/22, test_single_net
  22/22, lexicon 10/10, test_macro_bank 15/16 (pre-existing byte-
  identical failure). Loop goldens + reference smoke regenerated
  (VOCAB change); net pred_rew UNCHANGED (0.944/0.936 — drift fix
  intact). Engine E and Engine P re-checked with VOCAB 37: both still
  pass 7/7. HONEST CAVEATS: (1) code_score is capped by the shrink
  term (0.857-0.929) because expanding a square to unify branches
  GROWS the expression (CODE2/CODE6) — node count is not always
  aligned with "good code" (control-flow removal is the real gain).
  (2) The code bank does NOT fill (bank=0) — same mint/verify
  limitation as physics (diverse probes, no combo fires densely on
  all). Files: restart/run_engine_g.py, restart/code_eval.py,
  restart/engine_g_results.json.

- GEMINI'S SELF-DOCTORING REVIEW (2026-11-09 ~14:26 EST, file
  workspace/user/files/mutagen_self_doctoring_gemini_review_2026_11_09.md)
  — VERIFIED BY MUSE, all key claims check out (see below).
  (1) CRITICAL CATCH: the proposal's Section 4c sketch (flat input
  variables for b._rank / _const(b.n**exp) / Pow(b,exp)) ERASES the data
  dependency on b. INLINE_LET then fakes a shrink by deleting the Let
  (k=4 -> k=1 on norm_pow, k=4 -> k=0 on norm_deriv) and behavior_ok
  still scores 1.0 because the test env supplies the flat vars — a
  yardstick-gaming mirage that breaks Python on round-trip (NameError).
  FIX: dependency-preserving carrier terms — b._rank ->
  Mul((Var("attr_rank"), Var("b"))), _const(b.n**exp) ->
  Mul((Var("op_const_pow"), Var("b"), Var("exp"))), Pow(b,exp) ->
  Mul((Var("op_pow"), Var("b"), Var("exp"))). With carriers Var("b")
  appears all 4 times; INLINE_LET on factored norm_pow rightly GROWS
  27 -> 34 nodes (shrink=False). On an UN-FACTORED norm_pow (34 nodes)
  EXTRACT_CSE genuinely discovers let t0 = ... (34 -> 27).
  INLINE_LET delta formula d = 3k - 5 VERIFIED by direct test
  (k=0:-5, k=1:-2, k=2:+1, k=4:+7).
  (2) Boolean-as-number KEEP (do not add a boolean node — touches 10+
  rank-switching functions); use LINEAR guard 2-exp, not quadratic
  1-(exp-1)^2 (the quadratic injects a synthetic Pow the machine then
  "simplifies" — fake doctoring of translator-invented scaffolding).
  exp >= 1 at every call site, so 2-exp is exact. String equality
  (inner.name == var) as a precomputed indicator is fine IF multiplied
  by Var("inner") so the dependency is preserved.
  (3) Do NOT re-attach object.__setattr__(res, "_norm", True) blindly:
  if a rewrite returns an unnormalized input on some path, blindly
  setting _norm=True mutates a shared/cached Expr and corrupts
  _normalize_cached. Attach the flag INSIDE the op_pow/op_deriv carrier
  (coupled to the Pow construction site); early returns already carry
  _norm=True.
  (4) Pow.exp MUST be a literal Python int in 0..MAX_EXP (expr.py
  __post_init__ sets MASK_INVALID otherwise; validate() rejects it) —
  so Pow(b, exp) cannot use Pow with Var("exp"); the carrier-term
  workaround is required. VERIFIED in live code.
  (5) TEST GAPS (all real): exp==0 on non-Const bases — norm_pow
  (Const(5),0)=1 but norm_pow(Var(x),0)=x^0, a REAL inconsistency in
  live expr.py (norm_pow checks exp==1, not exp==0). Const(-2) odd/even
  exp sign-folding. Const(5),exp==1 overlapping-guard boundary (both
  guards true, both return Const(5)). Rank-collapsing unnormalized
  bases — Add((Const(2),Const(-2))) is rank 2 before normalization but
  rank 0 after (VERIFIED: norm_add([2,-2])=0, rank 0); catches a
  mutation that checks base._rank instead of b._rank.
  (6) SCOPE CALL: norm_pow as written is a TRICK patient — already
  hand-doctored (Nov 9 speedup extracted the b = ... binding); no
  shorter valid Python form exists. Start with compute_shape_metrics
  (shape_fitness.py), which has THREE genuine unsimplified redundancies
  in live code: raw_compact 20 -> 14 (INLINE_LET+DISTRIBUTE+COLLECT;
  inlines unfactored, collects to -8.5*term_count+15.0*factored),
  raw_symmetry 35 -> 24 (INLINE_LET x2 + EXTRACT_CSE + FACTOR x2;
  t0 = 1/max(1,term_count), 24*t0*(factored+symmetric)), preset_total
  58 -> 46 (BRANCH_FOLD + EXTRACT_CSE; BALANCED branch and else branch
  compute the EXACT same expression — VERIFIED in live code — so
  BRANCH_FOLD collapses it; EXTRACT_CSE pulls t0 = 25*symmetry).
  Plus norm_pow un-factored -> CSE-factored 34 -> 27 (rediscovers the
  b = ... binding; passes 600 golden traces when substituted back).
  (7) BUILD SKETCH (Engine S PoC, 5 steps): ast_bridge.py (Python AST
  -> dependency-preserving Expr, carriers for attribute access),
  behavior_ok/scope_ok on branch-stratified inputs (reuse code_eval.py),
  propose/rank loop 6 rounds x 3 seeds with STRICT shrink
  (final_nc < init_nc), expr_to_python back-translation (verify
  compile() + zero unbound names), swap into live module + golden
  harness (test_opt 8/8, lexicon 10/10, net_policy 22/22, single_net
  22/22, mean_shape_fitness on 7 gate probes).
  OPEN DECISIONS (Gemini's questions, for Adrian): (a) 4-patient
  mini-suite (norm_pow CSE recovery + 3 shape_fitness blocks) vs
  norm_pow + raw_compact only; (b) Gemini builds run_self_doctor_poc.py
  vs Muse builds it from the spec.

- DECISION (Adrian, 2026-11-09 ~14:33 EST): full 4-patient mini-suite
  AND Gemini builds the PoC runner (Muse verifies against the golden
  harness). Build brief mutagen-self-doctoring-build-brief-2026-11-09.md
  + v2 bundle mutagen-self-doctoring-for-gemini-v2.zip handed to Adrian.
  Acceptance bar: all 4 patients run 6 rounds x 3 seeds; behavior_ok =
  scope_ok = 1.0 on every champion; expected shrink on at least 3 of 4
  (raw_compact 20->14, raw_symmetry 35->24, preset_total 58->46, norm_pow
  un-factored 34->27); every back-translated Python compiles with zero
  unbound names; runner is a new file only, no existing file modified.
  Awaiting Gemini's build.

- ENGINE S POC — VERIFIED BY MUSE 2026-11-09 (~15:24 EST). Luna (GPT-6.1,
  Codespaces) built run_self_doctor_poc.py (647 lines; repo commit 76db02a
  "self doctoring build"). Muse downloaded it from bttmlss/MUTAGEN-AI- and
  re-ran it in a scratch copy of the live tree: ALL FOUR patients reproduce
  Luna's numbers EXACTLY (same node counts, same doctor_scores, same
  winning seeds AND same winning sequences, deterministic).
  raw_compact 20->14 doctor 1.000 (seed 22); raw_symmetry 41->28 doctor
  1.000 (seed 33); preset_total 58->62 doctor 0.500 (seed 22, NO shrink);
  norm_pow 45->35 doctor 1.000 (seed 11). ACCEPTANCE BAR MET: all 4 ran
  6 rounds x 3 seeds; behavior_ok=scope_ok=1.0 on every champion; strict
  shrink on 3 of 4 (bar was >=3); every back-translated Python compiles
  with zero unbound names; runner is a new file only.
  INDEPENDENT FUNCTION CHECKS (Muse, not Luna's harness): norm_pow 0
  mismatches / 12 boundary cases (exp==0 Const/Var, negative Const,
  rank-collapse Add(2,-2)->Const(0)) — preserves the original behavior
  exactly INCLUDING the live exp==0 inconsistency; raw_compact 0/240
  exact; preset_total 0/486 exact (all presets); raw_symmetry raw values
  differ in last bits on 163/1152 cases (worst 1.42e-14, float reorder
  noise) BUT Luna's behavior check uses an explicit 1e-9 tolerance
  (runner line 592) and the ROUNDED/clamped symmetry output matches
  exactly on 10,800/10,800 cases — the noise is real but immaterial.
  REGRESSION (scratch copy, runner present): test_opt 8/8, lexicon 10/10,
  net_policy 22/22, single_net 22/22, macro_bank 15/16 (pre-existing).
  INSTALLED 2026-11-09 (~15:28 EST, Adrian's "install it"): runner copied
  into restart/run_self_doctor_poc.py, byte-identical to the verified
  scratch copy (sha256 f5f93b9eeb...). Re-run in the live tree reproduces
  the same numbers; regression in the live tree: 8/8, 10/10, 22/22, 22/22.
  The doctored functions themselves are NOT substituted into any live
  file — the runner is a PoC only.
  STANDING FINDING: preset_total's BRANCH_FOLD does not work as Gemini
  described — BRANCH_FOLD compares an IfPos's DIRECT branches, but the
  BALANCED/else duplicate is separated by the nested dispatch chain, so
  the fold cannot reach it (best on the specified path 51 nodes, not 46;
  the selected champion grew to 62). Either BRANCH_FOLD needs a
  nested-dispatch form, or preset_total needs a different move.

- SUBSET EXTENSION (Luna) — VERIFIED BY MUSE 2026-11-09 (~17:20 EST).
  Luna (GPT-6.1, Codespaces) commit 7041a59 "Extend translator scalar call
  subset". Changes 4 files: expr.py (new Call node, rank 8, whitelisted
  float/round 1-arg and min/max 2-arg, arity-checked, MASK_INVALID
  otherwise); run_self_doctor_poc.py (AstBridge: module int constants,
  integer-valued float literals, min/max/float/round calls, FunctionDef
  with a single return, docstring skip; new patient axis_grade from
  scorer_rubric); code_eval.py (eval_prog/inline_all_lets/scope_ok handle
  Call via Python builtins); self-doctoring-engines-plan.md (write-up).
  VERIFICATION (Muse, scratch copy of live tree + Luna's 4 files):
  all 4 existing patients reproduce the live baseline EXACTLY (same
  node counts, same winning seeds AND sequences): raw_compact 20->21 s33,
  raw_symmetry 41->35 s11, preset_total 58->58 s11, norm_pow 45->49 s11.
  norm_deriv reproduces identically (23->22). Translator-engine
  generations for all 4 existing patients match the baseline log exactly.
  NEW PATIENT axis_grade: doctor 1.000, bounty 1.0, seed 22; generations
  19->17, 17->15, 15->37, all verify — matches Luna's claim exactly.
  Independent check of the doctored axis_grade vs the original: 0
  mismatches on 934 cases (Luna's 17 inputs, a 908-case sweep incl. ints
  and negatives, and 9 rounding-tie cases). Regressions in scratch:
  test_opt 8/8, lexicon 10/10, net_policy 22/22, single_net 22/22,
  macro_bank 15/16 (pre-existing), smoke 25/25. Yardstick, moves, and
  bounty untouched (moves.py/fastmoves.py/tests unchanged). No doctored
  code substituted into any live file. Luna's counts check out: 6
  functions now wired (shape 3, expr core 2, scorer 1); 5 areas still
  wholly blocked (move, bank, marketplace, net, orchestration).
  CAVEAT (latent, not blocking): differentiate() raises TypeError on a
  Call node — honest (min/max/float/round are not differentiable in this
  system), and currently unreachable (Deriv nodes only come from
  DERIV_LIFT on clean monomials; Call nodes only from translation; no
  move merges them). The fast path handles Deriv moves on Call
  expressions gracefully (stops/skips, no crash). Only a direct eval_prog
  on a Deriv-of-Call would raise. INSTALLED 2026-11-09 (~17:28 EST,
  Adrian's "install that"): the 4 files copied into restart/ (backups
  .before-subset-extension), byte-identical to the repo copies. Re-run in
  the live tree reproduces the same numbers (5 patients, same
  seeds/sequences); regressions in the live tree: 8/8, 10/10, 22/22,
  22/22, 15/16 (pre-existing), smoke 25/25; translator engine axis_grade
  generations 19->17, 17->15, 15->37 in the live tree. REPO SYNCED
  2026-11-09 (~17:29 EST, commit 2b2f05d): live protocol (with both
  verification entries) + the subset-extension prompt pushed to main;
  repo protocol now carries the PoC and subset-extension entries.

- UNBLOCK FIVE AREAS (Claude Sonnet 5.5) — VERIFIED BY MUSE 2026-11-09
  (~17:45 EST). Claude opened Net + Marketplace (2 of 5 areas) by
  decomposition: anything the translator cannot read becomes a named
  parameter ("hole") with the original source kept as scaffolding; the
  numeric core goes through the existing translate/mutate/score/
  translate-back loop (run_decompose_unblock.py). DIFFERENTIATE FIX
  (expr.py, 19 lines only): differentiate() now handles Call — float(a)
  -> da (float is the identity on values, NOT piecewise-constant; Muse's
  prompt said 0 and was wrong, Claude corrected it), round(a) -> 0,
  min/max follow the branch the builtin selects with Python's
  first-arg-wins tie rule (min -> IfPos(a-b, db, da); max -> IfPos(b-a,
  db, da)). VERIFICATION (Muse, scratch copy of live tree + Claude's 3
  files): Claude's finite-difference test passes on 6 Call expressions;
  Deriv moves over Call expressions do not crash, behavior holds; Muse
  independently verified the formulas at ties and off-ties and the float
  identity (d/dx float(x*x) = 2x). NEW PATIENTS (3 seeds, 6 rounds, 3
  generations): EditPolicy.pi_mix (Net) 11->9 doctor 1.000 bounty 1.0
  seed 11 (doctored to the lerp form forward + eps_mix*(p0 - forward));
  run_net_engine.reward (Net) 15->18 doctor 1.000 bounty 1.0 seed 11;
  Marketplace.total 3->3 doctor 1.000 bounty 1.0 seed 11 (a commutation
  — trivial); Marketplace.price clean null (5->5, score 0.0). All
  compile, roundtrip PASS. CAVEAT (real, bounded, reported by Claude):
  doctored pi_mix/reward are algebraically identical but not always
  bit-exact on arbitrary floats — Muse's independent 500-case sweep:
  pi_mix 95/500 bit-exact, reward 242/500, max abs diff 1.11e-16 (<=1
  ULP); total 200/200 bit-exact. The doctor's behavior check uses
  dyadic inputs (exact), so it passes; on general floats the doctored
  functions differ by one rounding step. CENSUS (reproduced exactly):
  Move 0/59, Bank 0/26, Marketplace 2/15 (price, profit), Net 2/74
  (reward, pi_mix), Orchestration 0/47. Move is a dead end for
  decomposition (tree surgery, no numeric core); Bank/Orchestration
  need loops, dict mutation, early returns in the subset. Cores tiny
  (<=6 op nodes) — opens the areas as patients, not interesting ones.
  Census says Marketplace profit is liftable but Claude ran total
  instead — profit still open. All 6 existing patients reproduce
  exactly (PoC 5 + norm_deriv 23->22); translator generations match
  the baseline log; regressions 8/8, 10/10, 22/22, 22/22, smoke 25/25,
  macro_bank 15/16 (pre-existing). Yardstick, moves, bounty untouched.
  No doctored code substituted into any live file. Claude's own
  correction (relayed 2026-11-09 ~18:06 EST): a 5-operator core is not
  a function worth doctoring; he should not have called Net and
  Marketplace "open"; total is a yardstick quirk (forward+alive pays
  for any changing step, a commuted addition counts), not progress.
  NEXT (Claude's proposal, Muse's recommendation, Adrian's call):
  statement-level if/elif/early-return converted to nested IfPos —
  five mid-size functions blocked only by that (Bank combo_ok_shape 61
  nodes, rank 56; Net token_class 46, unit_token_name 63; Move
  _nparams 85). Risk: if they test strings, sets, or isinstance rather
  than numbers, the equation form cannot hold them either. Floor
  proposed by Claude for future "new patient" claims: a core of at
  least ~20 nodes with real branching, doctored to something other
  than a reordering; bounty alone cannot tell you a patient is
  meaningful. INSTALLED 2026-11-09 (~18:08 EST, Adrian's "install the
  tree files and commit for now"): the 3 files copied into restart/
  (expr.py backup .before-claude-unblock), byte-identical to the
  verified copies; expr.py diff vs the pre-install backup is exactly
  the 19-line differentiate block. Re-run in the live tree reproduces
  the same numbers (PoC 5 patients, decomposition 4 patients, expr-core
  norm_deriv 23->22); regressions in the live tree: 8/8, 10/10, 22/22,
  22/22, 15/16 (pre-existing), smoke 25/25; test_differentiate_call
  DIFF_CALL PASS in the live tree.

- IF/RETURN EXTENSION (Claude v2) — VERIFIED BY MUSE 2026-11-09 (~18:15
  EST). run_decompose_unblock.py now converts statement-level
  if/elif/early-return to nested IfPos (branch_expr handles not/and/or/
  chained compares; >=/<= encoded only when both sides are provably
  int, else the whole test is a boolean hole; non-numeric returns
  lifted as holes; holes that raise become POISON so a core consulting
  them hits a TypeError and gets rejected). VERIFICATION (Muse, scratch
  copy + v2 file): combo_ok_shape (Bank) 30 nodes / 4 branches / 7
  arith ops -> 30->29 doctor 1.000 bounty 1.0 seed 33, compile yes,
  54/54 live cases bit-exact; Muse's independent 500-combo sweep
  500/500 exact; the only change is folding 14-len+1 into 15-len;
  output int 0/1 where live returns bool (equivalent). rank (4/1/0),
  token_class (13/4/0), _nparams (16/5/0) all NULL (score 0.0, no
  verified champion — routing/branching, 0 arithmetic ops).
  unit_token_name will not lift (ValueError "assignment inside a
  branch"). CENSUS (meaningful >=20 nodes, >=4 arith ops): 1 of 221
  functions (combo_ok_shape only). PRE-EXISTING BUG FOUND (Claude,
  confirmed by Muse): AstBridge.condition translates >= as strict >
  and <= as strict < (wrong at equality) — run_self_doctor_poc.py
  lines 112-115. No existing patient affected (Muse checked all
  patient sources — none use >= or <=). Claude deliberately did NOT
  fix it in AstBridge (to keep the six patients reproducible); the
  lifter overrides condition and is faithful. Decision pending: fix it
  now and re-verify, or leave it latent. All existing patients
  reproduce exactly with v2 (v1 patients + PoC 5 + norm_deriv);
  regressions 8/8, 10/10, 22/22, 22/22, smoke 25/25, macro_bank
  15/16 (pre-existing), DIFF_CALL PASS. INSTALLED 2026-11-09 (~18:19
  EST, Adrian's "yes install and commit"): v2 run_decompose_unblock.py
  copied into restart/ (v1 backup .before-v2), byte-identical to the
  uploaded copy. Re-run in the live tree reproduces the same numbers
  (branching 4 targets, v1 4 patients, PoC 5 patients); regressions in
  the live tree: 8/8, 10/10, 22/22, 22/22, 15/16 (pre-existing), smoke
  25/25; DIFF_CALL PASS; census in the live tree Move 2/59, Bank
  2/26, Marketplace 2/15, Net 3/74, Orchestration 0/47.

- SEQUENCE (Adrian, 2026-11-09 ~18:18 EST): after the v2 install and
  commit, move on to the neural net arena. The engines phase has done
  enough — the codebase can now doctor functions across shape, expr
  core, scorer, Net, Marketplace, and Bank (10 patients: the 6
  original + pi_mix, reward, total, combo_ok_shape). Move and
  Orchestration remain blocked. The net iteration is next.

- NET ARENA (Muse, built 2026-11-09 ~18:33 EST, smoke-tested, NOT yet
  committed — awaiting Adrian's go). Adrian's direction: a larger-scale
  arena targeting the neural net itself — spin up entire versions of
  the net loop, give each net a small mutation, run them in parallel,
  keep the champion that beats random, iterate on that champion, loop.
  Runner: restart/run_net_arena.py (new file). DESIGN (Muse's calls):
  population P (default 4); member 0 is the incumbent (unmutated base
  weights), members 1+ are the base plus Gaussian noise (sigma default
  0.1, noise std = sigma * max(1.0, std of that array), so ~10% of each
  array's scale, absolute sigma for all-zero arrays). Each member runs
  the net arm (arm="net", training ON, the real operating mode) on the
  SAME (line, seed) pairs in the SAME order (paired comparison; the
  only difference is the net's weights), one policy object per member
  reused across its pairs (like pretrain), so the member has a single
  trained net at the end. Random runs once on the same pairs as the
  shared baseline. FITNESS = mean of the four normalized net-minus-
  random margins (gate/7, fresh, unseen, shape/100), mean across all
  rounds (more stable for short evaluations). "Beats random" is
  fitness > 0; the individual margins are reported so the size of any
  win is visible. The champion's final trained weights become the next
  generation's base. If no member has fitness > 0, that generation
  reports a null and still carries forward the best member, labeled.
  Parallelism via a process pool (workers default 1 = serial fallback;
  each member gets a unique tag so ledger/html files do not collide).
  Cost: the full 50-round / 20-line run is ~105 min serial, so the
  arena defaults to a SHORT evaluation (rounds=10, lines=m0,
  seeds=[11]) — a champion found on a short evaluation should be
  validated on a longer run before it is trusted. SMOKE TEST (Muse):
  pop 2, gens 1, rounds 2, serial — works (member 1 champion fitness
  +0.0103); pop 3, gens 2, rounds 2, workers=2 — parallel works (gen 1
  champion +0.0103, gen 2 champion +0.0132), champion weights save and
  load cleanly (v and Wm nonzero after mutation + training). HONEST
  LIMITS: the fitness values on a 2-round evaluation are noise-sized
  (+0.01) — the smoke test proves the MACHINERY, not that the arena
  finds a net that beats random in a meaningful way. The gate is
  saturated (random ~6.2/7, max margin ~0.8), so the fitness margin is
  expected to be small and noisy and the arena may return a null. The
  short evaluation also measures early-round performance (random gate
  2.75 on 2 rounds vs ~6.2 on 50), not converged performance. The
  machine has ~1.5 shared CPUs, so 4 workers each get ~30% CPU —
  parallel is structured in but will not be 4x faster here.
