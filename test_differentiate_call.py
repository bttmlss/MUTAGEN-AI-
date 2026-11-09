#!/usr/bin/env python3
"""differentiate() on Call nodes: defined derivative, verified numerically,
plus Deriv-of-Call evaluation and a Deriv move over a Call expression."""
import random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expr import Var, Const, Call, Deriv, Mul, Add, Pow, differentiate, normalize
from code_eval import eval_prog

x, y = Var("x"), Var("y")
cases = {
 "float(x*x)": Call("float", (Mul((x, x)),)),
 "round(x)": Call("round", (x,)),
 "min(x*x, 3y)": Call("min", (Mul((x, x)), Mul((Const(3), y)))),
 "max(x, y*y)": Call("max", (x, Mul((y, y)))),
 "min(max(x,2), y)": Call("min", (Call("max", (x, Const(2))), y)),
 "x*min(x,y)+round(y)": Add((Mul((x, Call("min", (x, y)))), Call("round", (y,)))),
}
rng = random.Random(7)
fails = 0
for name, e in cases.items():
    d = differentiate(e, "x")                      # must not raise
    dv = Deriv("x", e)
    for _ in range(200):
        env = {"x": rng.uniform(-6, 6), "y": rng.uniform(-6, 6)}
        h = 1e-6
        f = lambda xx: eval_prog(e, {**env, "x": xx})
        # skip points within h of a kink / jump
        if abs(f(env["x"] + h) - f(env["x"] - h)) > 1e-3 and "round" in name:
            continue
        num = (f(env["x"] + h) - f(env["x"] - h)) / (2 * h)
        got = eval_prog(dv, env)                   # Deriv-of-Call must not raise
        if abs(num - got) > 1e-3 * max(1, abs(num)):
            if abs(env["x"] - env["y"]) < 1e-3 or abs(env["x"]-2) < 1e-3: continue
            # kink at x*x vs 3y or y*y vs x
            if abs(eval_prog(e.args[0], env) - eval_prog(e.args[1], env)) < 1e-3 if e.name in ("min","max") else False: continue
            print("MISMATCH", name, env, num, got); fails += 1; break
    print("ok" if not fails else "FAIL", name)
# normalize must also not raise on Deriv-of-Call
for e in cases.values():
    normalize(Deriv("x", e))

# Deriv moves over Call-containing expressions through both runners
from moves import apply_sequence
from fastmoves import apply_sequence_fast
from code_eval import behavior_ok
inputs = [{"x": rng.uniform(-5, 5), "y": rng.uniform(-5, 5)} for _ in range(30)]
progs = [Add((Deriv("x", cases["min(x*x, 3y)"]), y)),
         Add((Deriv("x", cases["x*min(x,y)+round(y)"]), Deriv("x", Mul((x, x))))),
         Mul((Const(2), Deriv("x", cases["float(x*x)"])))]
for pr in progs:
    for seq in (["DERIV_EXPAND"], ["DERIV_MERGE", "DERIV_EXPAND"], ["DERIV_LIFT", "DERIV_MERGE", "DERIV_EXPAND", "COLLECT"]):
        for runner in (lambda: apply_sequence(pr, seq, random.Random(1)),
                       lambda: apply_sequence_fast(pr, seq, random.Random(1), track_idx=True, illegal="skip", hard_stop=True, render_states=False)):
            tr = runner()                           # must not raise
            ok, why = behavior_ok(pr, tr["states"][-1], inputs)
            if not ok:
                print("BEHAVIOR FAIL", seq, why); fails += 1
print("moves over Call: no crash,", "behavior held" if not fails else "BEHAVIOR BROKE")
print("DIFF_CALL", "PASS" if not fails else "FAIL")
sys.exit(1 if fails else 0)
