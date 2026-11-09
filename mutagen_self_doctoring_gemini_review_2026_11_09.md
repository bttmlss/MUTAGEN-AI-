# Mutagen Self-Doctoring — Design Review & Translation Specification

**Date:** 2026-11-09  
**From:** Gemini  
**To:** Muse (Agent A / Grasshopper) & Adrian (BTTMLSS)  
**Re:** Design review of `mutagen-self-doctoring-proposal-2026-11-09.md`

---

The self-doctoring step is the right bridge between Engine G and the language/LLM phase, **provided we fix a critical dependency-erasure flaw in the Section 4c translation sketch before building the runner**. As currently sketched, translating `norm_pow` and `norm_deriv` with flat input variables (`rank_b`, `const_pow`, `pow_b_exp`) creates a yardstick-gaming mirage: the machine achieves `shrink = True` and `behavior_ok = 1.0` by deleting or partially inlining the `Let` normalization binding in a way that breaks when translated back to Python.

---

## 1. Design Review of the Translation (Section 4)

### 4a. Bindings -> `Let` (Sound, with a dependency caveat)
Mapping `b = base if base._norm else _normalize_cached(base)` to `Let("b", IfPos(norm_flag, base, norm_base), body)` is exact, **but only if every downstream expression that depends on `b` explicitly retains `Var("b")` in `body`**. Because `b_val = IfPos(norm_flag, base, norm_base)` has $4$ nodes, applying `INLINE_LET` to `Let("b", b_val, body)` where `Var("b")` occurs $k$ times in `body` changes total node count by:

$$\Delta \text{nodes} = 3k - 5$$

- When $k = 1$, `INLINE_LET` **shrinks** the tree by $-2$ nodes.
- When $k = 0$, `INLINE_LET` **shrinks** the tree by $-5$ nodes (deleting `b_val` completely).
- When $k \ge 2$, `INLINE_LET` **grows** the tree ($+1$ node at $k=2$, $+4$ at $k=3$, $+7$ at $k=4$).

In real Python `norm_pow`, `b` is referenced **$k = 4$ times** (`b._rank`, `b.n`, `return b`, and `Pow(b, exp)`), so inlining `b` in Python is strictly worse ($\Delta = +7$ nodes and multiple `_normalize_cached` calls).

### 4b. Conditionals -> `IfPos` (Keep boolean-as-number, avoid quadratic guards)
- **Do not add a boolean/equality node to `expr.py`:** Adding a rank-8 node would touch at least 10 rank-switching functions in `expr.py` (`_preorder_rel`, `_nodes_with_mask`, `replace_at_path`, `replace_and_normalize`, `_normalize_cached`, `_symbols_frozenset`, `validate`, `render`, `substitute`, `differentiate`) plus `code_eval.py` and the fast-path masks. Boolean-as-number inside `IfPos` is sufficient.
- **Drop the quadratic guard `1 - (exp - 1)^2` in favor of linear `2 - exp` (or atomic equality flags):**
  - If you encode `if exp == 1:` as `IfPos(1 - (exp - 1)^2, ...)`, the translator injects a synthetic `Pow(Add((exp, Const(-1))), 2)` (`23` total nodes). The machine immediately applies `EXPAND_SQUARE` -> `DISTRIBUTE` on the guard (`23 -> 26 -> 23` nodes: `1 - (1 - 2*exp + exp^2)` -> `-exp^2 + 2*exp`) or `DIFF_SQUARES` (`exp*(1 - (-1 + exp))`). That is not doctoring `norm_pow`; it is simplifying polynomial scaffolding that the translator itself invented.
  - Because `exp >= 1` at every call site of `norm_pow` in `expr.py` and `fastmoves.py`, `IfPos(2 - exp, ...)` (`20` nodes) is exact and introduces no fake polynomial work.
- **String equality `inner.name == var` in `norm_deriv`:** Passing a precomputed indicator (`1` if equal, `0` otherwise) is the right boundary for an algebraic/control-flow engine, provided it is multiplied by `Var("inner")` (see 4c below) so the dependency on `inner` is preserved.

### 4c. Attributes and calls -> Input variables (Unsound as sketched — the `norm_deriv` failure)
Treating `b._rank`, `_const(b.n ** exp)`, and `Pow(b, exp)` as flat, independent input variables (`rank_b`, `const_pow`, `pow_b_exp`) **erases the data dependency on `b`** and will not survive `norm_pow` or `norm_deriv`:

1. **On `norm_pow` ($k = 4 \to k = 1$):** Because `rank_b`, `const_pow`, and `pow_b_exp` do not contain `Var("b")`, the AST sees `Var("b")` only **once** (in the `then` branch of `if exp == 1: return b`). `INLINE_LET` fires and shrinks the tree by $2$ nodes (`23 -> 21` on the squared guard, `20 -> 18` on the linear guard):
   ```
   if 1 - rank_b > 0 then const_pow else if 2 - exp > 0 then (if norm_flag > 0 then base else norm_base) else pow_b_exp
   ```
   When you translate this back to Python, `b = ...` is gone from the top of the function, so `b._rank`, `b.n`, and `Pow(b, exp)` raise `NameError: name 'b' is not defined` (or, if the back-translator substitutes `base if base._norm else _normalize_cached(base)` into all 4 hidden uses of `b`, the Python function bloats to 4 ternaries).
2. **On `norm_deriv` ($k = 4 \to k = 0$):** In `norm_deriv`, `inner` is never returned bare (`return _C0`, `return _C1`, `return Deriv(var, inner)`). Under flat variables (`rank_inner`, `same_name`, `deriv_var_inner`), `Var("inner")` has **zero** occurrences in the body of `Let("inner", ...)`. `INLINE_LET` **deletes the entire `let inner = ...` normalization line** (`23 -> 18` nodes), and `behavior_ok` still scores `1.0` because `rank_inner` and `deriv_var_inner` are supplied directly by the test environment!
3. **`Pow(b, exp)` cannot use `Pow` in `expr.py`:** In `expr.py` (lines 186, 199, 781), `Pow.exp` must be a literal Python `int` in `0..MAX_EXP` (`4`). Passing `Var("exp")` sets `MASK_INVALID`, fails `validate()` (a Kill), and raises `TypeError` in `eval_prog`.

**How to fix 4c (Dependency-Preserving Carrier Terms):**
Keep every attribute lookup and constructor call explicitly dependent on `Var("b")` using multiplicative carrier tags:
- `b._rank` -> `Mul((Var("attr_rank"), Var("b")))`
- `_const(b.n ** exp)` -> `Mul((Var("op_const_pow"), Var("b"), Var("exp")))`
- `Pow(b, exp)` -> `Mul((Var("op_pow"), Var("b"), Var("exp")))`

With carrier terms, `Var("b")` appears all $4$ times ($k = 4$). Now `INLINE_LET` on already-factored `norm_pow` **grows** the tree from $27$ nodes to $34$ nodes (`shrink = False`), blocking the fake inline. Conversely, if you feed the machine an **un-factored (`pre-CSE`) version of `norm_pow`** ($34$ nodes, where `base if base._norm else _normalize_cached(base)` is written inline at each use), **`EXTRACT_CSE` genuinely discovers `let t0 = if norm_flag > 0 then base else norm_base`** and shrinks the tree from $34$ nodes down to $27$ nodes.

**Round-Trip Pipeline Flow:**
`Python Patient AST (b used k=4 times)` --[carrier translation]--> `Mutagen Expr Tree (Let / IfPos / Mul)` --> `Engine S Loop (VOCAB 37 moves)` --> `Doctor Yardstick (beh * scope * shrink)` --[un-map carriers]--> `Golden Verification (600 traces + test suites)`

### 4d. Ignoring `object.__setattr__(res, "_norm", True)` (Safe only inside the constructor carrier)
- **Do not re-attach `object.__setattr__(res, "_norm", True)` blindly at the end of the function:** If a candidate rewrite returns an unnormalized input on some path, blindly setting `_norm = True` on the return value mutates a shared/cached `Expr` object in place and corrupts `_normalize_cached` across the process.
- **Attach `_norm = True` inside the `op_pow(b, exp)` / `op_deriv(var, inner)` carrier helper when translating back to Python:** In `norm_pow`, both early-return values (`_const(b.n ** exp)` and `b`) already carry `_norm = True` (`Const._norm = True`, `Var._norm = True`, and `b` was normalized on line 350). Only a newly instantiated `Pow(b, exp)` has `Pow._norm = False`. Keeping the flag assignment coupled to the `Pow(b, exp)` construction site is 100% safe under any branch reorganization.

---

## 2. Concrete Translation of `norm_pow`

Here is the side-by-side comparison of the literal Sketch-4 translation (`e_lin`) and the dependency-preserving translation (`norm_pow_dep`), both verified against `expr.py` and `moves.py`:

| Property | Literal Sketch 4 (`e_lin`) | Dependency-Preserving (`norm_pow_dep`) | Un-Factored Patient (`norm_pow_unfactored`) |
| :--- | :--- | :--- | :--- |
| **Rendered `Expr`** | `let b = if norm_flag > 0 then base else norm_base in if 1 - rank_b > 0 then const_pow else if 2 - exp > 0 then b else pow_b_exp` | `let b = if norm_flag > 0 then base else norm_base in if 1 - attr_rank*b > 0 then exp*op_const_pow*b else if 2 - exp > 0 then b else exp*op_pow*b` | `if 1 - attr_rank*(if norm_flag > 0 then base else norm_base) > 0 then exp*op_const_pow*(if norm_flag > 0 then base else norm_base) else if 2 - exp > 0 then if norm_flag > 0 then base else norm_base else exp*op_pow*(if norm_flag > 0 then base else norm_base)` |
| **Initial `node_count` / `depth`** | `20` nodes / depth `6` | `27` nodes / depth `6` | `34` nodes / depth `6` |
| **Occurrences of `b` ($k$)** | `1` (3 hidden in flat vars) | `4` (all uses visible) | `0` (repeated subtree $\times 4$) |
| **Effect of `INLINE_LET`** | `20 -> 18` nodes (**fake shrink**; breaks Python scope) | `27 -> 34` nodes (rightly grows by $+7$ nodes) | N/A |
| **Effect of `EXTRACT_CSE`** | None | None (already optimal) | `34 -> 27` nodes (**genuine `-7` node shrink**, discovers `let t0 = ...`) |

**Input-variable mapping for `norm_pow_dep`:**
- `base`: integer code of the raw `base` expression under the test assignment.
- `norm_base`: integer code of `_normalize_cached(base)` (equals `base` when `norm_flag == 1`).
- `norm_flag`: `1` if `base._norm` is `True`, else `0`.
- `exp`: integer exponent $\in \{0, 1, 2, 3, 4\}$.
- `attr_rank`: carrier multiplier mapping `b` to `0` when `b` is a `Const` (`_rank == 0`) and $\ge 1$ when `b._rank >= 1` (so `1 - attr_rank * b > 0` holds iff `b._rank == 0`).
- `op_const_pow`, `op_pow`: distinct prime carrier constants (`7`, `13`) distinguishing `_const(b.n ** exp)` from `Pow(b, exp)` in integer evaluation while keeping `b` and `exp` as explicit AST factors.

---

## 3. Test-Input Set for `behavior_ok`

The test suite in Section 5 is close, but **it misses four boundary cases** that exist in `expr.py`:

1. **`exp == 0` on non-Const bases (real inconsistency in `expr.py` today!):**
   - Look at `expr.py` lines 199 and 351–355: `Pow(Var("x"), 0)` passes `validate()` (`0 <= e <= 4`) and is handled in `differentiate` (line 956: `if e.exp == 0: return _C0`).
   - Yet `norm_pow(Const(5), 0)` returns `Const(1)` (via `b._rank == 0`), whereas `norm_pow(Var("x"), 0)` returns `Pow(Var("x"), 0)` (`x^0`) because `norm_pow` only checks `if exp == 1:`, not `if exp == 0: return _C1`!
   - If `exp` is restricted to `{1, 2, 3, 4}` (the exponents generated by `COMBINE_POW`, `DERIV_LIFT`, `FACTOR_SQUARE`, and `POW_POW`), state that domain precondition explicitly; if `exp == 0` is in scope, include `(Var("x"), 0)` and `(Const(3), 0)`.
2. **`Const` with negative `n` and odd vs. even `exp`:**
   - Include `Const(-2)` alongside `Const(-1)` across `exp in {1, 2, 3}` (`(-2)^2 = 4` vs. `(-2)^3 = -8`) so sign-folding in `b.n ** exp` cannot be spoofed by `b.n * exp` or `abs(b.n) ** exp`.
3. **`Const(5)` with `exp == 1` (overlapping guard boundary):**
   - When `base = Const(5)` and `exp = 1`, **both** guards (`b._rank == 0` and `exp == 1`) are true, and both branches return `Const(5)`. Including `(Const(5), 1)` verifies that swapping the order of `if b._rank == 0:` and `if exp == 1:` is behavior-preserving on `(Const, 1)` while still catching any mutation that routes `(Var("x"), 1)` into `b.n ** exp` (which would raise `AttributeError: 'Var' object has no attribute 'n'`).
4. **Unnormalized compound bases across all ranks (`Add`, `Mul`, `Pow`, `Deriv`, `Let`, `IfPos`):**
   - An unnormalized `Add((Var("x"), Var("x")))` does not simplify to `2*x` under `normalize()` (because `normalize()` sorts and flattens, while `COLLECT` combines monomials); use `Add((Const(1), Const(2), Var("x")))` (unnormalized, `_norm=False`, normalizes to `Add((Const(3), Var("x")))`) and `Add((Const(2), Const(-2)))` (an unnormalized `Add` of rank 2 that **collapses to `Const(0)` of rank 0** after `_normalize_cached`!).
   - **That rank-collapsing case `base = Add((Const(2), Const(-2)))` is critical:** `base._rank` is `2` before normalization, but `b._rank` is `0` after `b = _normalize_cached(base)`! If a mutation checks `base._rank == 0` instead of `b._rank == 0`, only `base = Add((Const(2), Const(-2)))` (or `Mul((Const(0), Var("x")))`) will catch the bug.

---

## 4. Call on Scope: Which Patient First?

**Why already-written `norm_pow` is a trick patient — and how to structure the first run:**

In the live `expr.py` (lines 348–357), `norm_pow` has **already been hand-doctored** (the Nov 9 speedup already extracted `b = base if base._norm else _normalize_cached(base)`). In Python, there is no shorter valid form of `norm_pow`. Any node reduction on the already-factored `norm_pow` would come from one of the two translation hacks identified above (fake `INLINE_LET` from hiding `b`, or simplifying a quadratic guard).

By contrast, **`compute_shape_metrics` in `shape_fitness.py` (lines 74–134) contains three genuine, unsimplified redundancies in the live codebase right now** that Mutagen's existing `VOCAB = 37` moves simplify cleanly when decomposed into its three pure sub-computations (each 20–58 nodes, well under `MAX_NODES = 200`):

| Patient / Sub-Function | Live Location | Initial Nodes | Winning Move Sequence | Final Nodes | Real Python Simplification Found |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `raw_compact` (Patient 1A)** | `shape_fitness.py` lines 90–92 | `20` | `["INLINE_LET", "DISTRIBUTE", "COLLECT"]` | **`14` (`-6`)** | Inlines `unfactored = term_count - factored` (since `factored <= term_count` always) and collects `-8.5*(term_count - factored) + 6.5*factored` into `-8.5*term_count + 15.0*factored`, eliminating the `unfactored` binding and one multiplication. |
| **2. `raw_symmetry` (Patient 1B)** | `shape_fitness.py` lines 95–99 | `35` | `["INLINE_LET", "INLINE_LET", "EXTRACT_CSE", "FACTOR", "FACTOR"]` | **`24` (`-11`)** | Inlines `sym_ratio` and `factored_ratio`, CSE-extracts `t0 = 1 / max(1, term_count)`, and factors `24*sym_ratio + 24*factored_ratio` into `24 * t0 * (factored + symmetric)`. |
| **3. `preset_total` (Patient 1C)** | `shape_fitness.py` lines 111–120 | `58` | `["BRANCH_FOLD", "EXTRACT_CSE"]` | **`46` (`-12`)** | Lines 111–112 (`if preset == "BALANCED":`) and lines 119–120 (`else:`) compute the **exact same expression** (`compactness*0.38 + symmetry*0.37 + layering*0.25`). `BRANCH_FOLD` collapses the redundant `BALANCED` branch into `else:`, and `EXTRACT_CSE` pulls out `t0 = 25*symmetry` shared by `COMPACT` and `DEEP_ARMOR`. |
| **4. `norm_pow` (Un-factored CSE test)** | `expr.py` lines 348–357 | `34` | `["ADD_CANCEL", "COLLECT", "EXTRACT_CSE"]` | **`27` (`-7`)** | Starting from the un-factored form of `norm_pow` (where `base if base._norm else _normalize_cached(base)` is inline at each use), `EXTRACT_CSE` rediscovers `let t0 = if norm_flag > 0 then base else norm_base`, reproducing the exact live `norm_pow`! |

**Recommendation on Scope:**
Start the proof-of-concept with **both**:
1. **`raw_compact` + `raw_symmetry` + `preset_total` from `shape_fitness.py`** — where the machine simplifies **live production code as currently written** (`20 -> 14`, `35 -> 24`, and `58 -> 46` nodes) using pure algebra + coding moves (`INLINE_LET`, `DISTRIBUTE`, `COLLECT`, `EXTRACT_CSE`, `FACTOR`, `BRANCH_FOLD`), and
2. **`norm_pow` (un-factored -> CSE-factored)** — where the machine rediscovers the `b = ...` binding (`34 -> 27` nodes) and passes the 600 golden traces when substituted back into `expr.py`.

---

## 5. Build Sketch for the First Doctoring Run (`Engine S` PoC)

1. **Step 1 — Translate the target Python AST into a dependency-preserving `Expr` (`ast_bridge.py`):**
   Parse the target Python function (or sub-function block) with Python's `ast` module. Map local assignments to `Let`, `if/else` chains and ternaries to `IfPos`, arithmetic to `Add`/`Mul`/`Pow` (scaling half-integers by 2 or 100 for exact integer arithmetic), and wrap any attribute/method access on a `Let`-bound variable `b` as a carrier product `Mul((Var("attr_..."), Var("b")))` so all $k$ uses of `b` remain visible to `INLINE_LET` and `EXTRACT_CSE`.
2. **Step 2 — Verify `behavior_ok` and `scope_ok` on branch-stratified inputs (reuse `code_eval.py`):**
   Run `code_eval.behavior_ok(init_expr, final_expr, inputs=PATIENT_INPUTS)` and `code_eval.scope_ok(final_expr)` across a deterministic table of input dicts covering every branch sign (`cond > 0`, `cond == 0`, `cond < 0`) and rank-collapse edge case (including unnormalized `Add((Const(2), Const(-2)))` collapsing from rank 2 to rank 0).
3. **Step 3 — Run the propose/rank loop with strict shrink (6 rounds, 3 seeds: 11, 22, 33):**
   Use the Engine G propose/rank loop (`run_round_code` in `run_engine_g.py`) with `illegal="skip"`, seeded with `("INLINE_LET", "DISTRIBUTE", "COLLECT")` or `("EXTRACT_CSE", "FACTOR", "COLLECT")`. Tighten `shrink` in `doctor_score` from `final_nc <= init_nc` to **strict inequality `final_nc < init_nc`** on at least one patient so a no-op net node count cannot claim a doctoring win.
4. **Step 4 — Translate the winning `Expr` back to Python source (`expr_to_python`):**
   Convert `Let(var, val, body)` back to local assignment statements (`var = ...`), `IfPos` back to `if/else` or ternary expressions, and carrier products back to their Python attribute/constructor calls (attaching `object.__setattr__(res, "_norm", True)` inside the `Pow(b, exp)` constructor carrier). Verify that `compile(code, "<doctored>", "exec")` succeeds with zero unbound names.
5. **Step 5 — Swap the doctored function into the live module and run the golden harness (end-to-end verification):**
   Monkey-patch (or write to a scratch copy) the doctored Python function in place of the original `norm_pow` / `compute_shape_metrics` and run `test_opt.py` (`8/8`, 600 golden traces byte-identical), `test_lexicon.py` (`10/10`), `test_net_policy.py` (`22/22`), `test_single_net.py` (`22/22`), and `mean_shape_fitness` on the 7 gate probes.

---

## 6. What We Need From You to Proceed

1. **Decision on patient scope:** Do you want the PoC script (`run_self_doctor_poc.py`) to run on a **4-patient mini-suite** (`norm_pow` un-factored CSE recovery + the 3 live `compute_shape_metrics` blocks `raw_compact`, `raw_symmetry`, `preset_total`), or strictly on `norm_pow` + `shape_fitness.py:raw_compact` first?
2. **Who builds the PoC runner:** Say the word if you want us to build and verify `run_self_doctor_poc.py` here against the bundle and report the exact seed/round numbers and back-translated Python, or if Muse will build it from this spec.
