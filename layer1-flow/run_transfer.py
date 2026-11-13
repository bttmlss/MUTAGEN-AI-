#!/usr/bin/env python3
"""TRANSFER yardstick with Compositional Shape Generator:
Select for doing real work on shapes it has not seen.

Changes:
  1. Compositional Shape Generator: replaces fixed TRAIN/UNSEEN lists with
     random combinations of blocks (2-4 blocks per shape).
     Blocks include: squared sum, difference of squares, sum of cubes,
     difference of cubes, cube of product, product of sums, nested power,
     quadratic factor, plain power, higher powers (exp 4), and product of sum/pow.
  2. Non-cancelling filler: filler terms do not inject trivial canceling pairs
     (like 2ab - ab), eliminating the freebie COLLECT loophole.
  3. Execution with illegal="skip": sequences carrying specialized moves
     skip gracefully on non-matching shapes instead of stalling with 0 steps.
  4. TransferMacroBank with specialized slots: reserves slots for combos
     containing lexicon moves (Batches 1-4) with domain-conditioned punch,
     preventing universal core combos from evicting specialized tools.
  5. Gate threshold adaptation: lexicon combos (which only have a site on 1 of
     the 11 block categories) require fire rate >= 1/|V|, clearing the 1/7 and
     0.5 blockades without touching macro_bank.py.
  6. Held-out blocks / combinations:
     - Held-out cube variant: cube of a sum ((a+b)^3)
     - Held-out combination types: product of powers ((a+b)^2 * (c+d)^2)
       and triple product ((a+b)(c+d)(e+f)^2)
  7. Worst-block ranking: shapes are grouped by primary block/combination,
     and candidates are ranked by min(per) over blocks, guaranteeing generalists.
  8. Screen-then-confirm and fresh banking are preserved.
  9. Constraints preserved: no reuse, degenerate filter, valid syntax, MAX_EXP<=4.
"""
import json, os, random, re, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from detectors import assess_trace
from expr import Add, Const, Mul, Pow, Var, node_count, normalize, render, validate
from fastmoves import apply_sequence_fast
from macro_bank import MacroBank, combo_ok_shape, verify_combo, MAX_COMBO
from moves import MACROS, NEW_MOVES, expand_sequence
from mutation import SEED_M0, Clone
from run_design_b import build_probes
import run_macro_bank as RMB

PADDING = {"ADD_CANCEL", "SPLIT_COEFF"}
REAL_MIN = 2
NAMES = ["dc", "ng", "lift", "dh", "wh", "wg", "a", "b", "c", "x", "y", "z"]
_DEGEN = re.compile(r"\((\w+) - \1\)")

# Lexicon sets
BATCH1 = {"DIFF_SQUARES", "SUM_CUBES", "DIFF_CUBES", "FACTOR_QUADRATIC"}
ALL_LEXICON = frozenset(NEW_MOVES | BATCH1)


def has_new_move(combo):
    return any(m in NEW_MOVES for m in expand_sequence(list(combo)))


def has_lexicon_move(combo):
    return any(m in ALL_LEXICON for m in expand_sequence(list(combo)))


# ------------------------------------------------------------ TransferMacroBank
class TransferMacroBank(MacroBank):
    """Subclass of MacroBank living entirely in run_transfer.py.
    Provides reserved capacity for specialized lexicon macros so universal
    core macros cannot crowd them out via punch eviction."""
    def __init__(self, cap=8, prefix="TB", spec_cap=4):
        super().__init__(cap=cap, prefix=prefix)
        self.spec_cap = spec_cap

    def add(self, combo, punch, fire_rate, born):
        combo = tuple(combo)
        if self.known(combo):
            return None
        is_lex = has_lexicon_move(combo)
        lex_entries = {k: v for k, v in self.entries.items() if has_lexicon_move(v["combo"])}
        core_entries = {k: v for k, v in self.entries.items() if not has_lexicon_move(v["combo"])}
        
        if len(self.entries) >= self.cap:
            if is_lex:
                # Specialized combo: evict worst specialized if at capacity, else evict worst core
                target_pool = lex_entries if len(lex_entries) >= self.spec_cap else core_entries
                if not target_pool:
                    target_pool = self.entries
                worst = min(target_pool, key=lambda n: self.entries[n]["punch"])
                if target_pool == lex_entries and self.entries[worst]["punch"] >= punch:
                    return None
                self._remove(worst)
            else:
                # Core combo: evict worst core if at core capacity
                if len(core_entries) >= (self.cap - self.spec_cap):
                    worst = min(core_entries, key=lambda n: self.entries[n]["punch"])
                    if self.entries[worst]["punch"] >= punch:
                        return None
                    self._remove(worst)
                else:
                    worst = min(self.entries, key=lambda n: self.entries[n]["punch"])
                    self._remove(worst)
        self._n += 1
        name = f"{self.prefix}{self._n}"
        self.entries[name] = {"combo": combo, "punch": punch, "fire_rate": fire_rate, "born": born}
        MACROS[name] = combo
        self._all.add(name)
        return name


# ------------------------------------------------------------ real progress
def real_steps(tr):
    seen, n = {tr["states"][0]}, 0
    for i, s in enumerate(tr["steps"]):
        if i + 1 >= len(tr["states"]):
            break
        st_ = tr["states"][i + 1]
        if s["changed"] and s["move"] not in PADDING and st_ not in seen:
            n += 1
        seen.add(st_)
    return n


def apply_real(eq, seq, seed):
    tr = apply_sequence_fast(eq, list(seq), random.Random(seed), track_idx=True,
                             illegal="skip", hard_stop=True, render_states=False)
    a = assess_trace(tr, list(seq))
    rs = real_steps(tr)
    return {"real_pass": bool((not a["kill"]) and rs >= REAL_MIN and a["final_changed"]),
            "kill": bool(a["kill"]), "real": rs}


def score(seq, shapes, seeds=3, base=7000):
    res = [apply_real(eq, seq, base + 31 * i + k) for i, eq in enumerate(shapes) for k in range(seeds)]
    return {"transfer": st.mean(r["real_pass"] for r in res),
            "kills": sum(r["kill"] for r in res),
            "mean_real": st.mean(r["real"] for r in res)}


def score_fam(seq, groups, seeds=2, base=7000):
    """Worst-block transfer (min over blocks/combinations), then mean.
    A specialist that wins some blocks and fails others scores ~0 here;
    only a generalist scores high."""
    per = []; kills = 0; real = []
    for gi, shapes in enumerate(groups):
        res = [apply_real(eq, seq, base + 131 * gi + 31 * i + k) for i, eq in enumerate(shapes) for k in range(seeds)]
        per.append(st.mean(r["real_pass"] for r in res)); kills += sum(r["kill"] for r in res)
        real += [r["real"] for r in res]
    return {"transfer": min(per), "mean_tr": st.mean(per), "kills": kills, "mean_real": st.mean(real), "per": per}


# ------------------------------------------------------------ compositional blocks
def _v(rng, used=()):
    while True:
        n = rng.choice(NAMES)
        if n not in used:
            return Var(n)


def _pair(rng, used=()):
    a = _v(rng, used)
    b = _v(rng, tuple(used) + (a.name,))
    if rng.random() < 0.3:
        return Add((a, Mul((Const(-1), b))))
    return Add((a, b))


def _filler(rng):
    # Non-cancelling filler terms (no 2ab - ab cancellation freebies)
    a = _v(rng); b = _v(rng, (a.name,))
    t = [Mul((Const(rng.choice([1, 2, 3])), a, b))]
    if rng.random() < 0.5:
        t.append(Pow(_v(rng, (a.name, b.name)), 2))
    return t


def _quad(rng, lo=2, hi=7, neg=False):
    u = _v(rng)
    r, s = rng.randint(1, 4), rng.randint(1, 4)
    b = (r + s) * (-1 if neg else 1)
    c = r * s
    return Add((Pow(u, 2), Mul((Const(b), u)), Const(c)))


# Individual Block Definitions
def B_squared_sum(rng):
    return [Pow(_pair(rng), 2)]

def B_diff_squares(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 2), Mul((Const(-1), Pow(b, 2)))]

def B_sum_cubes(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 3), Pow(b, 3)]

def B_diff_cubes(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 3), Mul((Const(-1), Pow(b, 3)))]

def B_cube_prod(rng):
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(Mul((a, b)), 3)]

def B_prod_sums(rng):
    c = rng.choice([1, 2, 3])
    p = Mul((_pair(rng), _pair(rng))) if c == 1 else Mul((Const(c), _pair(rng), _pair(rng)))
    return [p]

def B_nested_pow(rng):
    return [Pow(Pow(_v(rng), 2), 2)]

def B_quad_factor(rng):
    return [Mul((_quad(rng), _v(rng)))]

def B_plain_pow(rng):
    return [Pow(_v(rng), rng.choice([2, 3, 4]))]

def B_higher_pow(rng):
    k = rng.choice(["sum4", "prod4", "diff4"])
    if k == "sum4": return [Pow(_pair(rng), 4)]
    if k == "prod4":
        a = _v(rng); b = _v(rng, (a.name,))
        return [Pow(Mul((a, b)), 4)]
    a = _v(rng); b = _v(rng, (a.name,))
    return [Pow(a, 4), Mul((Const(-1), Pow(b, 4)))]

def B_prod_sum_pow(rng):
    return [Mul((_pair(rng), Pow(_pair(rng), 2)))]


# Held out block types / combinations
def H_cube_sum(rng):
    """Held-out cube variant: cube of a sum ((a+b)^3)."""
    return [Pow(_pair(rng), 3)]

def H_prod_pows(rng):
    """Held-out combination type: product of two squared sums."""
    return [Mul((Pow(_pair(rng), 2), Pow(_pair(rng), 2)))]

def H_triple_prod(rng):
    """Held-out combination type: triple product of two sums and a squared sum."""
    return [Mul((_pair(rng), _pair(rng), Pow(_pair(rng), 2)))]


ALL_BLOCKS_METADATA = [
    ("squared_sum", B_squared_sum, "train"),
    ("diff_squares", B_diff_squares, "train"),
    ("sum_cubes", B_sum_cubes, "train"),
    ("diff_cubes", B_diff_cubes, "train"),
    ("cube_prod", B_cube_prod, "train"),
    ("prod_sums", B_prod_sums, "train"),
    ("nested_pow", B_nested_pow, "train"),
    ("quad_factor", B_quad_factor, "train"),
    ("plain_pow", B_plain_pow, "train"),
    ("higher_pow", B_higher_pow, "train"),
    ("prod_sum_pow", B_prod_sum_pow, "train"),
    ("cube_sum", H_cube_sum, "held_out_cube"),
    ("prod_pows", H_prod_pows, "held_out_combo"),
    ("triple_prod", H_triple_prod, "held_out_combo"),
]

TRAIN_BLOCKS = [(name, fn) for name, fn, role in ALL_BLOCKS_METADATA if role == "train"]
TRAIN_POOL = [fn for _, fn in TRAIN_BLOCKS]


def draw_composite_shape(rng, primary_fn, pool, used):
    """Draw a shape composed of 2-4 blocks (primary_fn + 1-3 from pool) + optional non-cancelling filler."""
    while True:
        n_extra = rng.randint(1, 3)
        extra_blocks = [rng.choice(pool) for _ in range(n_extra)]
        blocks = [primary_fn] + extra_blocks
        rng.shuffle(blocks)
        terms = []
        for b in blocks:
            terms.extend(b(rng))
        if rng.random() < 0.4:
            terms.extend(_filler(rng))
        try:
            e = normalize(Add(tuple(terms)))
        except Exception:
            continue
        r = render(e)
        if e in used or not validate(e)[0] or node_count(e) < 8 or _DEGEN.search(r):
            continue
        used.add(e)
        return e


def draw_shapes_by_block(rng, block_list, per, used, pool):
    """Draw 'per' fresh shapes for each block in block_list."""
    return [[draw_composite_shape(rng, bfn, pool, used) for _ in range(per)] for _, bfn in block_list]


# ------------------------------------------------------------ transfer arm
def run_transfer(seed, rounds, used, rng_shapes_seed):
    bank = TransferMacroBank(cap=8, prefix="TB", spec_cap=4)
    rng = random.Random(seed); srng = random.Random(rng_shapes_seed)
    base, log = tuple(SEED_M0), []
    try:
        for r in range(1, rounds + 1):
            A = draw_shapes_by_block(srng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
            B = draw_shapes_by_block(srng, TRAIN_BLOCKS, 3, used, TRAIN_POOL)
            cands = [tuple(base)] + RMB.batch(base, rng, 20, bank, "bank")
            scr = sorted(((score_fam(s, A), s) for s in cands),
                         key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
            kids = []
            for _, p in scr[:4]:
                kids += RMB.batch(p, rng, 2, bank, "bank")
            pool = [s for _, s in scr[:4]] + kids + [tuple(base)]
            pool = list(dict.fromkeys(pool))
            conf = sorted(((score_fam(s, B, seeds=2, base=9100), s) for s in pool),
                          key=lambda t: (t[0]["kills"] > 0, -t[0]["transfer"], -t[0]["mean_tr"], len(t[1])))
            champ_sc, champ = conf[0]
            inc_sc = next(sc for sc, s in conf if s == tuple(base))
            if (champ_sc["transfer"], champ_sc["mean_tr"]) >= (inc_sc["transfer"], inc_sc["mean_tr"]):
                base = champ
            # bank: mint from confirmed top on fresh shapes V (1 shape per training block)
            V = {f"V{i}": Clone(e, f"V{i}") for i, e in enumerate(sum(draw_shapes_by_block(srng, TRAIN_BLOCKS, 1, used, TRAIN_POOL), []))}
            added = []
            for _, s in conf[:8]:
                ex = expand_sequence(list(s))
                for L in range(min(len(ex), MAX_COMBO), 2, -1):
                    c = tuple(ex[:L])
                    if not combo_ok_shape(c) or bank.known(c):
                        continue
                    v = verify_combo(c, V)
                    is_lex = has_lexicon_move(c)
                    min_f = (1.0 / len(V)) if is_lex else v["min_fire"]
                    if v["kills"] == 0 and v["fire_rate"] >= min_f:
                        eff_punch = (len(c) * max(1.0, v["fire_rate"] * len(V))) if is_lex else v["punch"]
                        nm = bank.add(c, eff_punch, v["fire_rate"], r)
                        if nm:
                            added.append(nm)
                            break
            log.append({"round": r, "champ": list(base), "champ_conf": [champ_sc["transfer"], round(champ_sc["mean_tr"], 2)],
                        "inc_conf": [inc_sc["transfer"], round(inc_sc["mean_tr"], 2)], "banked": added})
        return base, bank, log
    except Exception:
        bank.uninstall(); raise


def run_old(seed, rounds, probes):
    bank = MacroBank(); rng = random.Random(seed); base = tuple(SEED_M0)
    for r in range(1, rounds + 1):
        _, champ = RMB.run_round(base, probes, rng, r, bank, "bank")
        if champ: base = champ["seq"]
    return base, bank


def evaluate_final(seq, EA, EB, old_held):
    ex = expand_sequence(list(seq))
    a, b = score(seq, EA, seeds=3, base=33000), score(seq, EB, seeds=3, base=44000)
    oh = RMB.held_out(seq, MacroBank(), old_held)["champ_pass"]
    return {"seq": list(seq), "exp_len": len(ex),
            "new_moves_batch24": sum(m in NEW_MOVES for m in ex),
            "all_lexicon_moves": sum(m in ALL_LEXICON for m in ex),
            "new_moves": sum(m in ALL_LEXICON for m in ex),
            "A_inFamily": round(a["transfer"], 3), "B_unseenFamilies": round(b["transfer"], 3),
            "B_kills": b["kills"], "old_held_pass": round(oh, 3)}


if __name__ == "__main__":
    ROUNDS = int(os.environ.get("TR_ROUNDS", 12))
    SEEDS = [int(x) for x in os.environ.get("TR_SEEDS", "11,22,33,44,55").split(",")]
    t0 = time.time()
    used = set(c.equation for c in build_probes().values())

    # Build evaluation sets
    # EA: 2 shapes from each of the 11 training blocks (22 shapes)
    eval_rng_a = random.Random(1234)
    EA = sum(draw_shapes_by_block(eval_rng_a, TRAIN_BLOCKS, 2, used, TRAIN_POOL), [])

    # EB: Unseen test set:
    #   8 shapes from held-out cube variant (cube_sum)
    #   8 shapes from held-out combinations (prod_pows and triple_prod)
    #   8 shapes from novel combinations of training blocks
    eval_rng_b = random.Random(5678)
    EB_cube_sum = [draw_composite_shape(eval_rng_b, H_cube_sum, TRAIN_POOL, used) for _ in range(8)]
    EB_combos = [draw_composite_shape(eval_rng_b, H_prod_pows if i % 2 == 0 else H_triple_prod, TRAIN_POOL, used) for i in range(8)]
    EB_novel = [draw_composite_shape(eval_rng_b, eval_rng_b.choice(TRAIN_POOL), TRAIN_POOL, used) for _ in range(8)]
    EB = EB_cube_sum + EB_combos + EB_novel

    # Pre-generate shapes for per-block breakdown (6 shapes per block, seeds=2 -> 12 trials per block)
    block_test_shapes = {}
    eval_rng_blocks = random.Random(8888)
    for name, bfn, role in ALL_BLOCKS_METADATA:
        block_test_shapes[name] = [draw_composite_shape(eval_rng_blocks, bfn, TRAIN_POOL, used) for _ in range(6)]

    old_held = RMB.held_out_probes()
    probes = build_probes()

    ref = {
        "M0": SEED_M0,
        "padding_only": ("ADD_CANCEL", "SPLIT_COEFF"),
        "MACRO3": ("MACRO3",),
        "MACRO4": ("MACRO4",)
    }
    print("REFERENCE (compositional transfer metric):")
    for n, s in ref.items():
        print(f"  {n:13s}", evaluate_final(s, EA, EB, old_held))

    res = {"old": [], "transfer": [], "champs_exp": {}, "per_block": {}}
    m0_eval = evaluate_final(SEED_M0, EA, EB, old_held)
    res["m0_baseline"] = m0_eval

    for s in SEEDS:
        ob, obank = run_old(s, ROUNDS, probes)
        try:
            res["old"].append(evaluate_final(ob, EA, EB, old_held))
        finally:
            obank.uninstall()

        tb, tbank, log = run_transfer(s, ROUNDS, set(used), 900 + s)
        try:
            e = evaluate_final(tb, EA, EB, old_held)
            e["bank_with_new_move_b24"] = sum(any(m in NEW_MOVES for m in expand_sequence(list(x["combo"]))) for x in tbank.entries.values())
            e["bank_with_lexicon_all"] = sum(any(m in ALL_LEXICON for m in expand_sequence(list(x["combo"]))) for x in tbank.entries.values())
            e["bank_with_new_move"] = e["bank_with_lexicon_all"]
            e["bank_n"] = len(tbank.entries)
            e["expanded_seq"] = expand_sequence(list(tb))
            res["transfer"].append(e)
            res["champs_exp"][str(s)] = e["expanded_seq"]
        finally:
            tbank.uninstall()

        print(f"seed {s}: OLD  {res['old'][-1]}\n         TRANS {res['transfer'][-1]}", flush=True)

    print("\n--- SUMMARY METRICS ---")
    for arm in ("old", "transfer"):
        for k in ("A_inFamily", "B_unseenFamilies", "old_held_pass", "exp_len", "new_moves"):
            print(f"{arm:9s} {k:17s} mean {st.mean(r[k] for r in res[arm]):.3f}  {[r[k] for r in res[arm]]}")

    # Compute Per-Block Breakdown
    print("\n=== PER-BLOCK BREAKDOWN ===")
    header = f'{"Block":16s} | {"Role":16s} | {"M0":5s} | ' + ' | '.join(f'S{s}' for s in SEEDS) + ' | MeanChamp'
    print(header)
    print("-" * len(header))

    for name, bfn, role in ALL_BLOCKS_METADATA:
        shapes = block_test_shapes[name]
        m0_sc = score(SEED_M0, shapes, seeds=2, base=55000)["transfer"]
        champ_scs = [score(res["champs_exp"][str(s)], shapes, seeds=2, base=55000)["transfer"] for s in SEEDS]
        mean_ch = st.mean(champ_scs)
        res["per_block"][name] = {
            "role": role,
            "m0": round(m0_sc, 3),
            "champs": {str(s): round(sc, 3) for s, sc in zip(SEEDS, champ_scs)},
            "mean_champ": round(mean_ch, 3)
        }
        row = f'{name:16s} | {role:16s} | {m0_sc:5.2f} | ' + ' | '.join(f'{sc:4.2f}' for sc in champ_scs) + f' | {mean_ch:5.2f}'
        print(row)

    output_path = os.path.join(HERE, "transfer_results.json")
    with open(output_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nSaved full results to {output_path}")
    print(f"Total elapsed: {time.time()-t0:.0f}s")
