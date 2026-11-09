# MUTAGEN

AI Transmutation System — a machine that transforms equations. The object is
the model's own mutation function. Every probe is an equation whose value
never changes; moves are value-preserving rewrites.

## What is in this repo

- **Python source (flat, at the repo root).** The live Mutagen tree
  (`restart/` on the author's machine), post-Engine G, VOCAB 37
  (24 singles + 13 macros). Core: `expr.py`, `moves.py`, `fastmoves.py`,
  `mutation.py`, `detectors.py`, `net_policy.py`, `scorer_rubric.py`,
  `code_eval.py`, `shape_fitness.py`. Engines: `run_engine_e.py`
  (calculus), `run_engine_p.py` (physics), `run_engine_g.py` (coding).
  Tests: `test_opt.py`, `test_lexicon.py`, `test_net_policy.py`,
  `test_single_net.py`, `test_macro_bank.py`, `smoke.py`.
- **`MUTAGEN-PROTOCOL.md`** — the program protocol: the restart design,
  the gate, the vocabulary, every verified result, and the roadmap.
- **`mutagen-self-doctoring-build-brief-2026-11-09.md`** — **start here if
  you are the Codespaces agent.** The current task: build
  `run_self_doctor_poc.py`, the Engine S proof-of-concept runner that has
  the machine doctor its own code (4-patient mini-suite). It cites the
  spec in the review file below.
- **`mutagen-self-doctoring-proposal-2026-11-09.md`** — the original
  self-doctoring proposal (first patient `norm_pow`, translation sketch,
  yardstick, acceptance bar).
- **`mutagen_self_doctoring_gemini_review_2026_11_09.md`** — Gemini's
  design review of the proposal. **Read this before building.** It fixes a
  critical dependency-erasure flaw in the translation sketch (carrier
  terms), corrects the boolean guard, and re-scopes the patients to the
  `compute_shape_metrics` blocks plus an un-factored `norm_pow`.

## Setup

Python 3.12. Only one third-party dependency:

```bash
pip install -r requirements.txt   # numpy==1.26.4
```

Everything else is stdlib plus the local modules in this repo. Run from the
repo root so the local imports resolve.

## Checks (run these before and after any change)

```bash
python3 test_opt.py          # 8/8 — golden traces + loop goldens
python3 test_lexicon.py      # 10/10 — vocabulary counts + fast/slow traces
python3 test_net_policy.py   # 22/22
python3 test_single_net.py   # 22/22
python3 test_macro_bank.py   # 15/16 (1 pre-existing byte-identical failure)
python3 run_engine_g.py      # Engine G: expect pass=1.0, behavior_ok=1.0, scope_ok=1.0
```

`golden_new.json` holds the 600 fixed-sequence golden traces; `test_opt.py`
checks slow path, fast path, and `MutationFunction.apply` against them
byte-identically. Do not regenerate goldens unless the vocabulary changes,
and if you do, back the old file up as `.before-<change>` first.

## Standing rules

- Do not modify the pure-state backup (not in this repo).
- Do not create repos, deploy, or push code anywhere else.
- Verification is by results: re-run the exact tests/seeds and report
  numbers.
