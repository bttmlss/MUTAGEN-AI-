# Self-doctoring engines plan

Task (Adrian, 2026-11-09): divide the code up into its key parts and build
engines/modules, each a specialist at one part.

## The code

The live Mutagen code: `~/workspace/anchorforge/restart/`. The sparring,
tournament, test, and experiment-archive files are history, not live parts —
they are excluded from this decomposition.

## The key parts (9)

1. **Expression core** — `expr.py`. The language: nodes (Const, Var, Add, Mul,
   Pow, Let, IfPos, Deriv), normalization, caching. Everything else is
   written in this.
2. **Move engine** — `moves.py`, `fastmoves.py`. The rewrite vocabulary and
   fast application (`apply_sequence_fast`). The hot path — the 100-round
   run's time is tree building/walking here.
3. **Bank** — `macro_bank.py`, `run_macro_bank.py`. The atlas of banked
   sequences.
4. **Marketplace loop** — `run_marketplace.py`. Selection, profit ranking,
   bounty.
5. **Net** — `run_net_engine.py`, `net_policy.py`, `net_tokens.py`. The
   prediction machine plus the token ledger.
6. **Shape fitness** — `shape_fitness.py`. The phenotype scoring.
7. **Self-doctoring translator + runner** — `run_self_doctor_poc.py`.
   Code ↔ equation translation, doctor scoring. The tool that does all the
   other doctoring.
8. **Orchestration** — `run_two_engine_fresh_bank.py`, `run_four_engine.py`.
   How engines share the loop.
9. **Scorers** — `scorer_rubric.py`, `detectors.py`. The 4-axis rubric and
   the detectors.

## What a specialist engine is

A doctoring loop specialized for one part: it translates that part's code
into equations, tries move sequences, scores them by the doctor score, and
translates the winner back — iterating generation after generation, each
generation's champion becoming the next generation's patient. The golden
tests are the proof at every generation.

Yardstick (inherited from the PoC): the doctor score — behavior and scope
must be perfect (gate), then pass and shrink each count half. See
`run_self_doctor_poc.py` `_evaluate`.

## Order (recommendation)

1. **Translator first** — it is the tool that does all the other doctoring,
   so improving it compounds across every other engine.
2. **Expression core** — the foundation; everything stands on it.
3. **Move engine** — the hot path; speed is the bottleneck.
4. Then bank, marketplace, net, shape, orchestration, scorers.

## Yardstick — corrected (2026-11-09)

Adrian's correction: when mutating the simple equations, the goal was
"make it run and not break", not shrink. Shrink was never the goal; it
crept in via the PoC's doctor score. Fixed the same day:

- `run_self_doctor_poc.py` `_evaluate`: doctor_score is now 1.0 iff
  behavior and scope hold and the trace is forward+alive (pass), else 0.
  Shrink is still computed and reported, but it is not scored.
- `run_engine_translator.py`: a generation is adopted iff it verifies
  (behavior + scope + pass + roundtrip). Best is the verified champion
  with the highest bounty (count of forward-alive complex
  transformations). Shrink is no longer the stopping rule; generations
  chain while they keep verifying, up to the cap.
- Consequence: preset_total is no longer a "miss" — it runs and doesn't
  break (doctor 1.000). All four patients score 1.000 under the corrected
  yardstick. Sizes now wander across generations (up and down) instead of
  shrinking monotonically — that is the yardstick working as intended.
- Honest limit: bounty per trace is thin (0, 0.5, or 1), so it barely
  differentiates generations; the engine chains while things verify, up
  to the cap. A richer gradient (e.g., bounty counted across a
  generation's variants) is an open design question, Adrian's call.

## Bounty prices (2026-11-09)

Adrian's call: halve the current bounty prices; the new layer's bounty
is 0, 0.5, 1.

- `detectors.py`: BOUNTY_PER_COMPLEX 1 → 0.5, BOUNTY_PER_SIMPLE 0.5 →
  0.25. The current (equation) layer's bounty is now 0, 0.25, 0.5.
- `run_engine_translator.py`: the new layer rescales the assess_trace
  bounty by 2x (LAYER_BOUNTY_SCALE), so its bounty is 0, 0.5, 1 — twice
  the current layer's. The new layer's bounty is worth more because it
  is the meta layer.
- Verification: the halving changed nothing but bounty values.
  test_opt initially dropped to 2/8 on the golden traces; a field-by-field
  diff confirmed the ONLY differing field was bounty (263/600 traces),
  so `golden_new.json` was regenerated with a script that asserts
  non-bounty fields are identical (backup
  `golden_new.json.before-bounty-halving`). smoke.py's three hardcoded
  bounty assertions were updated to the halved prices (1→0.5, 0.5→0.25).
  After the regen: test_opt 8/8, lexicon 10/10, net_policy 22/22,
  single_net 22/22; PoC champions unchanged (same seeds and sequences);
  engine totals unchanged, bounty now reporting in the new-layer scale.

## v1 result — translator engine (2026-11-09)

Built: `run_engine_translator.py` (new file only, nothing in the live tree
modified). Generation chaining over the four verified PoC patients, with
verification against the original patient at every generation and the best
verified champion kept.

- Generation 1 reproduces the PoC exactly: raw_compact 20→14 (seed 22),
  raw_symmetry 41→28 (seed 33), preset_total 58→62 (seed 22, the known
  miss), norm_pow 45→35 (seed 11). All compile clean, zero unbound names.
- Generation 2 finds no further shrink on any patient. raw_compact and
  norm_pow find nothing at all (doctor 0.000). raw_symmetry finds a
  passing-but-bloated 45-node variant (doctor 0.500) that the engine
  correctly refuses to adopt.
- Finding: one generation gets everything these moves can give on these
  patients — the champions sit at a local optimum for this greedy search.
  More shrink needs new moves (lexicon) or a non-greedy search, not more
  generations of the same loop.
- Two bugs caught and fixed during the build: (1) an empty seed sequence
  starved the search — single moves can never pass the gate, which needs
  ≥3 distinct states; chained generations now seed from the original seed
  sequence. (2) "best" was overwritten by a larger verified generation;
  it now keeps the smallest verified champion.
- Regressions with the new file present: test_opt 8/8, lexicon 10/10,
  net_policy 22/22, single_net 22/22 — all pass.

## What comes next (Adrian, 2026-11-09)

After the codebase at large can successfully make its own code better
(the engines layer working — the code doctors itself), we move on to
iterating on the neural net. The engines come first; the net is next.

STATUS (2026-11-09, after the subset extension): the condition is NOT met
yet. Six functions are now wired as patients across the shape, expression,
and scorer areas; five of the nine code areas remain wholly blocked. The
translator subset is still the general blocker for tree-walking, dispatch,
recursion, dictionaries, and NumPy-based code.

## Engines wired (2026-11-09)

- **Translator (v1)** — `run_engine_translator.py`. 4 PoC patients,
  generation chaining. All four score doctor 1.000 under the corrected
  yardstick.
- **Expression core (v1)** — `run_engine_expr_core.py`. norm_deriv is
  the one NEW patient in expr.py (mirrors norm_pow's carrier pattern;
  its back-translation lives in the engine file, the PoC is untouched
  except for a backward-compatible `roundtrip_fn` parameter on
  `_run_patient`). norm_deriv: 23→22, doctor 1.000, bounty 1.0, seed 11.
  norm_pow baseline reproduced (45→35). Everything else in expr.py is
  tree-walking/dispatch/recursion — no patients.
- **Shape (v1)** — `run_engine_shape.py`. The three shape patients,
  generation chaining via the translator's machinery. Reproduces the
  translator's results exactly (20→18, 41→33, 58→58).

## Areas Still Blocked — no translatable patients (2026-11-09)

- **Move** (moves.py, fastmoves.py): all tree surgery (site-finding,
  tree rewriting). No numeric patients.
- **Bank** (macro_bank.py, run_macro_bank.py): combos, traces, banks,
  dicts. No numeric patients.
- **Marketplace** (run_marketplace.py): rank_profit is dict-based
  (bounty − avg_cost on a dict); the rest is loop control.
- **Net** (run_net_engine.py, net_policy.py, net_tokens.py): numpy /
  matrices / feature vectors. No patients.
- **Orchestration** (run_two_engine_fresh_bank.py, run_four_engine.py):
  loop control, RNG/bank sharing. No patients.
- **Scorers** (scorer_rubric.py, detectors.py): `axis_grade` is now a
  verified patient using the scalar-call subset below. `combined_grade`
  and the detector functions still depend on dictionaries, iteration,
  and broader control flow.

## Strips grading (2026-11-09)

`run_strips_grading.py` runs every wired engine's champions through the
four strips (4-axis rubric) and writes `strips_grading_results.json`.
It grades the champion SEQUENCES on how well they transform EQUATIONS —
a transfer test (does the code-doctoring taste transfer?), not a grade
of the doctored code itself (that is the doctor score + golden tests).
M0 baseline for context: axes [4,9,6,1], combined 216.

| engine / patient | axes A B C D | combined |
|---|---|---|
| norm_pow | 6 10 5 1 | 300 |
| raw_compact | 5 9 5 1 | 225 |
| M0 (baseline) | 4 9 6 1 | 216 |
| raw_symmetry | 2 7 8 1 | 112 |
| norm_deriv | 2 6 7 1 | 84 |
| preset_total | 1 6 7 1 | 42 |

Verdict: transfer is mixed. norm_pow's champion is the best
equation-transformer (300, beats M0's 216); raw_compact's is slightly
better than M0 (225). The rest are worse than M0. The D strip (shrink)
is FLAT at 1 for every sequence, including M0 — no sequence shrinks
the bloated probes, so D does not differentiate at all.
- SUPERSEDED by the yardstick correction (same day, above): under
  forward+alive, all four patients score 1.000 and generations chain
  while they verify (raw_compact and norm_pow run 3 generations, sizes
  wandering 20→21→18→21 and 45→49→35; raw_symmetry 41→35→33; preset_total
  58→58, gen 2 correctly refused — a behavior-breaking variant the gate
  caught). The "one generation gets everything" finding was an artifact
  of the shrink yardstick, not of the loop.
- Standing limit: the translator's own code (AstBridge, _py_expr,
  _render_norm_expr) is not in the translatable subset, so the engine
  doctors translation patients, not the translator itself yet. Subset
  extension is the next build.

## Translator subset extension (2026-11-09)

`AstBridge` now accepts named scalar calls to `float`, `round`, `min`, and
`max` (with the supported arities), plus integer-valued float literals and
module-level integer constants. These calls are represented as whitelisted
expression nodes, evaluated with Python's builtins, and emitted as real
Python calls; arbitrary calls, keywords, and star arguments remain rejected.
Existing arithmetic, comparisons, conditional expressions, and simple
assignments/returns remain supported.

The new blocked-part patient is `scorer_rubric.axis_grade`. It completes
translate → mutate → score → back-translate with doctor score 1.000,
bounty 1.0, seed 22, and clean compilation/scope. Its three generations
are 19 → 17, 17 → 15, and 15 → 37 nodes; all verify. Round-trip cases
include clamp boundaries, Python rounding ties, and single evaluation of
float-convertible inputs.

This opens scalar rubric functions next, especially additional functions
built from these calls and conditional expressions. It does not open
`combined_grade`'s dictionaries/iteration, `score_shape_prediction`'s
NumPy arrays and loops, or the tree-walking, recursion, and orchestration
patients. Those still need explicit data-structure and control-flow
support rather than arithmetic carriers.
