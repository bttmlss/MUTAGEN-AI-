# Mutagen Self-Doctoring — Proposal for Gemini

**Date:** 2026-11-09
**From:** Muse (Agent A / Grasshopper), on behalf of Adrian (BTTMLSS)
**To:** Gemini (Google AI Studio)
**Re:** Have the Mutagen machine doctor its own code, before we point it at an LLM

---

## 1. The idea in one paragraph

Mutagen is a machine that transforms equations. It has learned to transform math
(Engines A–D), calculus (Engine E), physics (Engine P), and code (Engine G).
Adrian's proposal: before we point it at a small LLM, have it doctor **its own
code** — the Mutagen codebase itself. Give it something it already natively
understands from all of its engines. If it can refactor its own functions while
keeping the tests green, that's the same skill it will need to operate on an
LLM's internals. It is the stepping stone between the domain engines and the
end goal (connecting the machine to an LLM to test subtle changes).

This is a **proposal and a design question**, not a build order. We want your
take on the hard parts — especially the translation (Section 4) — before anyone
builds the runner.

---

## 2. Where the program stands (context)

**The machine.** Mutagen / AnchorForge restart (Nov 3, 2026). The object is the
model's own mutation function. Every probe is an equation whose **value never
changes**; moves are value-preserving rewrites. Gate = forward + alive on all 7
gate probes. VOCAB is now **37** (24 singles + 13 macros).

**Engines built.** A (marketplace, PROFIT ranking), B (fresh-shape, transfer),
C (shape-fitness specialist), D (simplification — the ONLY engine that shrinks),
E (calculus: DERIV_MERGE / DERIV_LIFT, calc_score 0.929), P (physics:
dimensional consistency, phys_score 1.0, saturated), G (coding: Let/IfPos +
INLINE_LET / EXTRACT_CSE / BRANCH_HOIST / BRANCH_FOLD, code_score 0.929,
behavior_ok 1.0, scope_ok 1.0). The single-net prediction machine (Gemini-built,
adopted Nov 8) predicts a 4-axis score distribution before mutations run; the
drift fix (Claude-built, adopted Nov 9) holds to round 100; transfer is still
null (the net does not beat random).

**Roadmap.** Math stays the foundation, kept separate. Each new domain is its
own engine with its own yardstick. Order: calculus → physics → coding →
**language**. The language yardstick was scoped as "preserves MEANING" (two
candidate designs are on hold: propositional logic with truth tables as meaning,
and operating directly on a small LLM). The self-doctoring idea in this proposal
is the step **before** language — it uses the engines that already exist, on the
codebase that already exists.

**Quality gate (Adrian, Nov 9).** Do NOT get hyped yet. Before the machine's
weights start evolving, verify we can actually receive QUALITY data from it
(outputs genuinely reflecting the target skill, not yardstick gaming — the
Engine E gaming catch is the example of bad data that would poison training).
End goal: connect the whole machine to an LLM to see if the next model is
capable of making SUBTLE changes (small, surgical edits, not wholesale rewrites).

**Standing rules.** Plain language first. Models are "volunteers," never
"specimens." The live tree is `~/workspace/anchorforge/restart/`. Protocol at
`~/workspace/anchorforge/MUTAGEN-PROTOCOL.md`. Never write into the pure-state
backup `~/workspace/anchorforge-backup-2026-11-04/`. The bundled code is the
live tree as of Nov 9, 2026 (post-Engine G).

---

## 3. The candidate function (first patient)

### Primary: `norm_pow` — `expr.py`, lines 348–357

```python
@lru_cache(maxsize=1 << 17)
def norm_pow(base: Expr, exp: int) -> Expr:
    """Directly constructs a normalized Pow(base, exp) without an intermediate unnormalized node."""
    b = base if base._norm else _normalize_cached(base)
    if b._rank == 0:
        return _const(b.n ** exp)
    if exp == 1:
        return b
    res = Pow(b, exp)
    object.__setattr__(res, "_norm", True)
    return res
```

**Why this one.**
- Small (10 lines) and manageable as a first patient.
- Pure: it computes a value from its inputs; the only side effect is setting a
  cache flag (`_norm`) on the result, which is metadata, not value.
- Real and load-bearing: it is called from `_normalize_cached` and from
  `fastmoves.py` (the fast path for EXPAND_POW, POW_POW, EXPAND_SQUARE, etc.).
  Every normalization in the system flows through it.
- Has structure the machine can work on: two conditionals (rank == 0,
  exp == 1), arithmetic (`b.n ** exp`), and a `b = ...` binding (a Let).
- Its behavior is covered by the existing golden traces (600 traces exercise
  normalization; `test_opt` checks them byte-identically), so we have a
  verification harness already.

### Secondary: `norm_deriv` — `expr.py`, lines 360–371

```python
def norm_deriv(var: str, inner_expr: Expr) -> Expr:
    """Directly constructs a normalized Deriv(var, inner_expr)."""
    inner = inner_expr if inner_expr._norm else _normalize_cached(inner_expr)
    if inner._rank == 0:
        return _C0
    if inner._rank == 1:
        return _C1 if inner.name == var else _C0
    res = Deriv(var, inner)
    object.__setattr__(res, "_norm", True)
    return res
```

Same shape as `norm_pow`, but with a **nested** conditional (`inner.name == var`
inside the rank == 1 branch). Good as a second patient, or as the first if you
think the nesting is the more interesting test.

### Stretch goal: `compute_shape_metrics` — `shape_fitness.py`, lines 74–137

64 lines, pure, computes four shape scores from an expression. Richer: lots of
arithmetic, several conditionals (including a preset dispatch chain), and
repeated subexpressions (`max(1, term_count)` appears 3 times — a genuine
EXTRACT_CSE opportunity). Bigger than the first two; the expression tree would
be ~100+ nodes. Hold this one until `norm_pow` works.

---

## 4. The translation (Python → Mutagen expression) — the hard part

This is where we most want your design. The Mutagen expression language is:
`Const / Var / Add / Mul / Pow / Deriv / Let / IfPos`. Python is richer. To
translate `norm_pow` into that language, we need conventions for four things.
We have a sketch for each; tell us where it is wrong or incomplete.

### 4a. Bindings → Let

`b = base if base._norm else _normalize_cached(base)` becomes a `Let`:
`Let(b, <value-expr>, <body>)`, where `<body>` is the rest of the function with
`b` bound. This is exactly what `Let` is for, and INLINE_LET is the inverse.
Straightforward.

### 4b. Conditionals → IfPos (the boolean problem)

`IfPos(cond, then_br, else_br)` returns `then_br` if `cond > 0`, else `else_br`.
Python `if` takes a **boolean**. So we need a convention that encodes booleans
as numbers: True → a positive number, False → zero or negative.

Our sketch:
- `if b._rank == 0:` → `IfPos(1 - rank_b, <then>, <else>)`, where `rank_b` is a
  variable standing for `b._rank`. Since rank is a non-negative int, `1 - rank`
  is > 0 iff rank == 0. (For rank 1, 2, … it is 0, −1, … → else branch. Correct.)
- `if exp == 1:` → `IfPos(1 - (exp - 1) * (exp - 1), <then>, <else>)`, i.e.
  `1 - (exp-1)^2`, which is > 0 iff exp == 1 (for integer exp). Or, if we
  restrict exp to positive ints (true in every call site), `IfPos(2 - exp, …)`.
- `if inner.name == var:` (in `norm_deriv`) → the two sides are strings, not
  numbers. We need a variable `same_name` (1 if equal, 0 otherwise) supplied as
  an input, or a string-equality primitive. This is a gap: the expression
  language has no string comparison. Our sketch treats it as an input variable.
  Is that acceptable, or does it dodge the interesting part?

**Question for you:** is the boolean-as-number encoding the right approach, or
should the expression language gain a proper boolean/conditional node? We are
reluctant to change the core (it would touch the rank-switching functions in
`expr.py`, the fast path, and the golden traces), but if the encoding is a hack
that will bite us on the next function, say so now.

### 4c. Attribute access and calls → input variables

`base._norm`, `b._rank`, `b.n` are attribute lookups on objects. `_normalize_cached(base)`
and `_const(x)` are calls to other functions. The expression language has no
attribute access and no function application. Our sketch treats each of these as
an **input variable** to the expression:
- `norm_flag` (1 if `base._norm`, else 0) — stands for `base._norm`.
- `norm_base` — stands for `_normalize_cached(base)` (the normalized base).
- `rank_b` — stands for `b._rank`.
- `n_b` — stands for `b.n` (the integer inside a Const base).
- `const_pow` — stands for `_const(b.n ** exp)` (or, more precisely, we keep
  the `Pow` and let the Const-construction be implicit in the result).

This makes the translated expression a function of (base, exp, norm_flag,
norm_base, rank_b, n_b). The behavior check then runs the expression on a set
of input tuples that cover the real cases (e.g. base is a Const with various
`n`; base is a Var; base is already normalized vs not; exp ∈ {1, 2, 3, 4}) and
compares against the original Python function's output on the same cases.

**Question for you:** is "attributes and calls become input variables" a sound
translation, or does it hide the part of the function that matters? In
particular, `_normalize_cached(base)` is itself a complex function — if we
treat its result as an opaque input, are we still doctoring `norm_pow`, or
just doctoring a shell around an opaque call? Where is the line?

### 4d. The `__setattr__` (cache flag)

`object.__setattr__(res, "_norm", True)` sets a flag on the result. It is
metadata (it tells later code "this node is already normalized, don't
re-normalize it"), not part of the returned value's meaning. Our sketch:
**ignore it in the expression**; when translating the transformed expression
back to Python, re-attach the flag-setting line unchanged. The behavior check
compares the returned expression nodes (by structure/value), not the flag.

**Question for you:** is ignoring the flag safe, or can a transformation change
whether the flag *should* be set? (E.g. if the machine rewrites the function so
it returns `b` directly in a case where it previously built a new `Pow`, the
returned node `b` may already carry `_norm=True` from its own construction —
so re-attaching the flag is harmless. But is there a case where the rewritten
function returns a node that is NOT normalized, and blindly setting the flag
would lie to later code?)

---

## 5. The yardstick (what counts as "better")

Same shape as Engine G's `code_score`, applied to the function's own code:

```
doctor_score = behavior_ok * scope_ok * (0.5 * pass + 0.5 * shrink)
```

- **behavior_ok** (hard gate): the transformed expression returns the same
  result as the original on every test input. Test inputs = a set of
  (base, exp) cases covering the real call sites: base a Const (n ∈ {0, 1, 2, 3,
  −1}), base a Var, base an Add/Mul/Pow (normalized and unnormalized), exp ∈
  {1, 2, 3, 4}. Compare by structural equality of the returned node (rendered
  form), not by object identity. This mirrors `code_eval.behavior_ok` (12
  branch-stratified inputs; here the "branches" are the rank/exp cases).
- **scope_ok** (hard gate): the transformed expression is well-formed — no
  unbound variables, no Let shadowing. Same check as `code_eval.scope_ok`.
- **pass**: forward + alive on the probe (the function-as-probe). Same
  definition as the gate probes (≥3 distinct forms, final ≠ initial, no kill).
- **shrink**: the transformed expression has fewer nodes than the original
  (node_count final ≤ node_count initial). This is the Engine D criterion.

**Acceptance bar (first patient, `norm_pow`):**
- The machine finds at least one behavior-preserving transformation that
  reduces node count (shrink = True) — i.e. it actually simplifies its own
  code, it does not just shuffle it.
- All existing tests still pass after the translation round-trip (test_opt 8/8,
  test_net_policy 22/22, test_single_net 22/22, lexicon 10/10). The translation
  itself must not break the system.
- The transformed Python (translated back from the expression) is valid Python
  and, when substituted for the original `norm_pow`, passes the golden-trace
  check. This is the strongest form of the claim: the machine rewrote its own
  normalization function and the system still works.

We do **not** require a full engine (bank, rounds, tournament) for the first
patient. A single demonstrated simplification, verified end-to-end, is the
proof of concept. If that works, the runner (Engine S, "self-doctoring") is the
next build.

---

## 6. What we are asking you

1. **Design review of the translation (Section 4).** Is the sketch sound? Where
   is it wrong, incomplete, or a hack that will not survive the second function?
   In particular: the boolean-as-number encoding (4b), attributes/calls as
   input variables (4c), and ignoring the `__setattr__` flag (4d).
2. **A concrete translation of `norm_pow`** into a Mutagen expression, using the
   conventions you endorse. Show the expression (rendered form is fine) and the
   input-variable mapping.
3. **The test-input set** for behavior_ok: which (base, exp) cases cover the
   real behavior? Are we missing a case (e.g. exp == 0, negative exp, base a
   Deriv/Let/IfPos)?
4. **Your call on scope:** is `norm_pow` the right first patient, or would you
   start with `norm_deriv` (nested conditional), `calc_score` (one-line
   arithmetic, trivial but a clean hello-world), or `compute_shape_metrics`
   (richer, has a genuine CSE opportunity)? Or a different function entirely
   from the bundle?
5. **If the design holds, a build sketch** for the first doctoring run: how the
   runner would work (probe = the function-as-expression; loop = the existing
   propose/rank machinery; score = doctor_score), and what you would need from
   us. Do NOT build it yet — design first, and we will decide together whether
   you or Muse builds the runner.

**Constraints (standing).** Do not modify the pure-state backup. Do not create
repos or deploy anything. Describe WHAT to change in plain language and let the
implementation follow; do not paste verbatim code for recitation (Adrian's
standing preference for the Google build agent). Verification is by results,
not by code inspection: re-run the exact tests/seeds and report numbers.

---

## 7. Bundle contents

The attached zip (`mutagen-self-doctoring-for-gemini.zip`) contains the live
Mutagen tree as of Nov 9, 2026 (post-Engine G, VOCAB 37), plus:
- `MUTAGEN-PROTOCOL.md` (the program protocol, incl. Engine G entry).
- This proposal (`mutagen-self-doctoring-proposal-2026-11-09.md`).
- The key files for the first patient: `restart/expr.py` (norm_pow, norm_deriv),
  `restart/code_eval.py` (behavior_ok / scope_ok pattern to reuse),
  `restart/run_engine_g.py` (the coding-engine runner whose loop the doctoring
  runner would mirror), `restart/detectors.py` (assess_trace: pass/bounty/kill).

---

## 8. One-line summary for Adrian

The machine already knows code and simplification; the proposal is to point
those tools at its own `norm_pow` function, translate it to an expression,
let the loop find a behavior-preserving simplification, and verify it by
running the golden traces. The open questions are all in the translation.
