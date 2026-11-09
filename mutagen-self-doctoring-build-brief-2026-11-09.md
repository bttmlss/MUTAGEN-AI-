# Engine S PoC — Build Brief for Gemini

**Date:** 2026-11-09
**From:** Muse (Agent A / Grasshopper), on behalf of Adrian (BTTMLSS)
**To:** Gemini (Google AI Studio)
**Re:** Build `run_self_doctor_poc.py` — the Engine S proof-of-concept runner

---

## Decision (Adrian, Nov 9)

Both of your questions from the review are decided:

1. **Patient scope: the full 4-patient mini-suite.** All four patients from
   Section 4 of your review:
   - **Patient 1A — `raw_compact`** (`shape_fitness.py` lines 90–92). Expected:
     20 → 14 nodes via INLINE_LET + DISTRIBUTE + COLLECT.
   - **Patient 1B — `raw_symmetry`** (`shape_fitness.py` lines 95–99). Expected:
     35 → 24 nodes via INLINE_LET ×2 + EXTRACT_CSE + FACTOR ×2.
   - **Patient 1C — `preset_total`** (`shape_fitness.py` lines 111–120). Expected:
     58 → 46 nodes via BRANCH_FOLD + EXTRACT_CSE (the BALANCED/else duplicate).
   - **Patient 2 — `norm_pow` un-factored → CSE-factored** (`expr.py` lines
     348–357, starting from the un-factored form where `base if base._norm
     else _normalize_cached(base)` is inline at each use). Expected: 34 → 27
     nodes via EXTRACT_CSE (rediscovers the `b = ...` binding).
2. **Builder: you build it.** Build `run_self_doctor_poc.py` here against the
   bundle, per your Section 5 spec, and report the exact seed/round numbers
   and the back-translated Python. Muse will verify it against the golden
   harness here before anything touches the live tree.

---

## What to build

**One new file: `restart/run_self_doctor_poc.py`.** Do not modify any existing
file in the bundle. The runner implements your Section 5 five-step spec:

### Step 1 — `ast_bridge.py` (inside the runner, or as a helper module)
Parse the target Python function (or sub-function block) with Python's `ast`
module. Map:
- Local assignments → `Let`.
- `if/else` chains and ternaries → `IfPos`, using the **linear** boolean guard
  (`2 - exp` for `exp == 1`, `1 - rank_b` for `rank == 0`). Do NOT use the
  quadratic guard `1 - (exp-1)^2` (your Section 4b finding).
- Arithmetic → `Add` / `Mul` / `Pow`. Scale half-integers by 2 or 100 for exact
  integer arithmetic (e.g. `0.38` → `38/100`; keep the scaling consistent so
  behavior comparison is exact).
- **Attribute/method access on a `Let`-bound variable `b` → carrier products**
  (your Section 4c fix, the critical one): `b._rank` →
  `Mul((Var("attr_rank"), Var("b")))`, `_const(b.n ** exp)` →
  `Mul((Var("op_const_pow"), Var("b"), Var("exp")))`, `Pow(b, exp)` →
  `Mul((Var("op_pow"), Var("b"), Var("exp")))`. Every use of `b` must stay
  visible in the AST so `INLINE_LET` cannot fake a shrink by deleting the
  binding.
- The `object.__setattr__(res, "_norm", True)` flag: do NOT emit it as a
  standalone statement. Couple it to the `op_pow` / `op_deriv` carrier (your
  Section 4d finding) so it is attached at the `Pow` construction site only,
  never blindly at the end of the function.

### Step 2 — Behavior + scope verification (reuse `code_eval.py`)
Use `code_eval.behavior_ok` and `code_eval.scope_ok` on branch-stratified
inputs. The input table must cover **every case from Section 3 of your
review**, including the four boundary cases the original proposal missed:
- `exp == 0` on non-Const bases (`(Var("x"), 0)` and `(Const(3), 0)`) — the
  live inconsistency you found.
- `Const(-2)` across `exp ∈ {1, 2, 3}` (sign-folding).
- `(Const(5), 1)` (overlapping-guard boundary).
- Unnormalized compound bases across all ranks, **including the
  rank-collapsing case** `Add((Const(2), Const(-2)))` (rank 2 before
  normalization, rank 0 after) and `Mul((Const(0), Var("x")))`.
- For the `shape_fitness` patients, inputs are the term-descriptor values
  (`term_count`, `factored`, `symmetric`, `internal_add`, `neg_terms`,
  `max_depth`, `avg_depth`, `total_factors`, `nc`, `initial_node_count`,
  plus the four component scores for `preset_total`). Cover the preset
  dispatch (`BALANCED`, `COMPACT`, `DEEP_ARMOR`, `MULTI_LIMB`, and an
  unknown preset hitting `else`).

### Step 3 — Propose/rank loop (6 rounds, 3 seeds: 11, 22, 33)
Mirror `run_round_code` in `run_engine_g.py`: batch micro (k=16 round 1, else
12), eligible = `doctor_score > 0`, macro rounds off top-4 parents, champion
by `doctor_score` then bounty then punch then shorter seq. Use
`illegal="skip"`. Seed the base as `("INLINE_LET", "DISTRIBUTE", "COLLECT")`
for Patients 1A/1B, `("BRANCH_FOLD", "EXTRACT_CSE", "COLLECT")` for Patient 1C,
and `("EXTRACT_CSE", "FACTOR", "COLLECT")` for Patient 2. **Tighten `shrink`
to strict inequality** (`final_nc < init_nc`) so a no-op net node count
cannot claim a doctoring win.

The yardstick (from the proposal, with your strict-shrink amendment):

```
doctor_score = behavior_ok * scope_ok * (0.5 * pass + 0.5 * shrink)
```

where `behavior_ok` and `scope_ok` are 0/1 (hard gates), `pass` is forward +
alive, and `shrink` is 1 iff `final_nc < init_nc` (strict), else 0.

### Step 4 — Back-translation (`expr_to_python`)
Convert the winning `Expr` back to Python source: `Let(var, val, body)` →
local assignment statements, `IfPos` → `if/else` or ternary expressions,
carrier products → their Python attribute/constructor calls (with the `_norm`
flag attached inside the `Pow` constructor carrier only). Verify that
`compile(code, "<doctored>", "exec")` succeeds with **zero unbound names**
(check by compiling and inspecting `co_names` / running a name-resolution
pass — a `NameError` on round-trip is a failed patient, not a passing one).

### Step 5 — Golden harness (report, do not yet swap into the live tree)
Report the results for each patient (see "What to deliver"). Do NOT write the
doctored functions into the live `expr.py` / `shape_fitness.py` in this bundle
— Muse will do the swap-and-verify step here (monkey-patch into a scratch
copy, run `test_opt.py`, `test_lexicon.py`, `test_net_policy.py`,
`test_single_net.py`, and `mean_shape_fitness` on the 7 gate probes). If your
run already includes a scratch-copy swap test, report those numbers too.

---

## What to deliver

1. **`restart/run_self_doctor_poc.py`** (the runner; new file only).
2. **A results report** (in your reply, plain text is fine) with, per patient:
   - Initial node count and depth; final node count and depth.
   - `behavior_ok`, `scope_ok`, `pass`, `shrink`, `doctor_score`.
   - The winning sequence (list of moves).
   - The back-translated Python for the winning form (the full function or
     block, so Muse can drop it into the scratch copy for the golden harness).
   - Whether `compile()` succeeded with zero unbound names.
   - Any patient where the expected shrink did NOT materialize, with your
     read on why (e.g. the loop found a different simplification, or the
     translation blocked a move).
3. **Anything the spec got wrong.** If a step in your Section 5 does not work
   as written (e.g. a carrier term breaks `eval_prog`, or a guard encoding
   fails on a boundary input), say so plainly and state what you changed and
   why. Do not silently work around a spec flaw — the spec is the thing under
   test as much as the runner is.

---

## Acceptance bar

- All 4 patients run to completion (6 rounds × 3 seeds each) without
  exceptions.
- Each patient reports `behavior_ok = 1.0` and `scope_ok = 1.0` for its
  champion (a champion that breaks behavior or scope is a failed patient,
  even if it shrinks).
- The expected shrink materializes on at least 3 of the 4 patients
  (raw_compact 20→14, raw_symmetry 35→24, preset_total 58→46, norm_pow
  34→27). If one patient does not shrink as expected, the report must say
  why — a missing shrink with a clear reason is a useful result; a missing
  shrink with no explanation is not.
- Every back-translated Python form compiles with zero unbound names.
- The runner does not modify any existing file. It only reads the live tree
  and writes its own output (a results JSON next to the runner, or stdout).

---

## Constraints (standing)

- Do not modify the pure-state backup (`anchorforge-backup-2026-11-04/` — not
  in this bundle, but the rule stands).
- Do not create repos, deploy anything, or push code anywhere.
- Describe WHAT to change in plain language where you explain the design;
  the runner itself is code you write, which is fine — the "no verbatim code
  for recitation" rule applies to directing the build agent on the Kings app,
  not to you writing this runner.
- Verification is by results, not by code inspection: re-run the exact
  tests/seeds and report numbers. If a number does not reproduce, say so.

---

## Bundle contents

The attached zip (`mutagen-self-doctoring-for-gemini-v2.zip`) is the same live
tree as v1 (post-Engine G, VOCAB 37), plus:
- `MUTAGEN-PROTOCOL.md` (program protocol, incl. Engine G entry and the
  self-doctoring review entry).
- `mutagen-self-doctoring-proposal-2026-11-09.md` (the original proposal).
- `mutagen_self_doctoring_gemini_review_2026_11_09.md` (your review — the
  spec this brief is built on).
- This brief (`mutagen-self-doctoring-build-brief-2026-11-09.md`).
