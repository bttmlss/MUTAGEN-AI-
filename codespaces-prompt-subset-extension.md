# Codespaces prompt — extend the translator subset (DRAFT for Adrian)

Hand this to the Codespaces agent (Luna) when you are ready. It is a draft;
the decision to send it, and any edits to it, are yours.

---

## The goal

Make the codebase at large doctorable. Right now the self-doctoring
translator can only read a tiny slice of Python, so only 5 functions in
the whole codebase can be doctored and 6 of the 9 engines are blocked.
Your job is to extend what the translator can read, so the rest of the
codebase opens up as patients.

## Where things stand

The repo is `bttmlss/MUTAGEN-AI-`, branch `main`. The live code is in the
repo root (the `restart/` tree). The commit you are starting from is
`3be3a2f` ("Self-doctoring engines layer...").

The translator lives in `run_self_doctor_poc.py` (the `AstBridge` part).
It translates a Python function into an equation, the mutation engine
tries move sequences on that equation, the doctor score grades the result,
and the winner is translated back to Python. The yardstick is
**forward + alive** — the doctored code must run and not break. Shrink is
NOT scored (it is only reported). A generation is adopted only if
behavior holds, scope holds (no unbound names), and the trace is
forward+alive.

What the translator can read today (the subset):
- Names, int constants, unary minus
- BinOp with +, -, *, and Pow with a constant exponent
- IfExp (a if condition else b)
- Simple single-Name assignments
- Comparisons: ==, >, >=, <, <=

What it cannot read — and this is the blocker:
- isinstance dispatch, recursion, and tree-walking (the whole expression
  core, the move engine)
- dicts, lists, and string building (the bank, the marketplace, the
  scorers)
- numpy / matrices (the net)
- loop control and function calls in general

What is already doctorable (do not break these):
- `raw_compact`, `raw_symmetry`, `preset_total` (shape fitness functions)
- `norm_pow` (expression core), `norm_deriv` (expression core, new patient)

What is blocked (these are the prize — unlock at least one):
- Move engine (`moves.py`, `fastmoves.py`): all tree surgery
- Bank (`macro_bank.py`, `run_macro_bank.py`): combos, traces, banks
- Marketplace (`run_marketplace.py`): ranking is dict-based
- Net (`run_net_engine.py`, `net_policy.py`, `net_tokens.py`): numpy
- Orchestration (`run_two_engine_fresh_bank.py`, `run_four_engine.py`):
  loop control
- Scorers (`scorer_rubric.py`, `detectors.py`): the arithmetic cores
  exist but the functions use calls, dicts, and if-statements

The plan file `self-doctoring-engines-plan.md` has the full picture
(the 9 parts, the yardstick, the bounty scale, the strips grading).

## The task

Design and build an extension of the translator subset that unlocks
real patients in the blocked parts. How you extend it is your call —
you know the machinery better than we do. A few things to weigh:

- Extending the subset is the general blocker. A one-off hack that
  doctors a single function without widening what the translator can
  read does not count.
- The cleanest wins are probably the functions whose shape is already
  close to the subset (the scorers' arithmetic cores, the marketplace
  ranking) — but do not force it; if a different part opens up more
  cleanly, take that one.
- Keep the translation faithful: the equation must mean the same thing
  as the code, and the back-translation must be real Python that runs.
  A translation that silently changes what the function computes is a
  failure, not a shortcut.
- The mutation moves and the doctor score do not change. Only the
  translator's reach changes.

## What to deliver

1. The extended translator (in the repo, committed).
2. At least one NEW patient from a previously blocked part, doctored
   through the full loop (translate, mutate, score, translate back),
   with its generations reported the same way the existing patients are
   (nodes before/after, doctor score, bounty, seed, compile check).
3. Verification that nothing regressed:
   - The four existing patients (`raw_compact`, `raw_symmetry`,
     `preset_total`, `norm_pow`) still reproduce their numbers exactly
     (they are deterministic — same seeds, same sequences).
   - `norm_deriv` (expression core) still reproduces its number.
   - The regression suites still pass: `test_opt.py` 8/8,
     `test_lexicon.py` 10/10, `test_net_policy.py` 22/22,
     `test_single_net.py` 22/22.
4. A short write-up of what you extended, what it unlocks next, and
   what is still out of reach.

## Rules

- Do not change the doctor score, the bounty prices, or the mutation
  moves. The yardstick is settled: forward + alive, no shrink.
- Do not substitute any doctored function into a live file. The
  doctored code is reported and verified, never installed into the
  running machine, unless Adrian says so.
- Work in the repo on `main`. Commit your work when it is done.
- If a direction turns out to be a dead end, say so plainly and report
  what you tried — a clean null is a result.
