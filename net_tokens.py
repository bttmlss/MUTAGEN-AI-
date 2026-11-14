#!/usr/bin/env python3
"""net_tokens: token IDs, colours, tallies, the cross-examination grid, and rubric positions.

Updated (2026-11-08) for the single-net prediction machine:
  * ONE EDIT IS A UNIT. Each single edit the net proposes is one unit and gets one color ID.
  * WHATEVER GETS BANKED AS A UNIT IS A UNIT. A banked macro, when proposed as a unit,
    counts as ONE unit (unit_count = 1), not as its component edits.
  * Each unit's color ID carries its 4-axis rubric position (A, B, C, D grades 1..10
    and combined product 1..10,000).
  * Brightness tracks prediction accuracy (EMA of shape-prediction accuracy per token type),
    while hue = edit class and saturation = confidence.
"""
import colorsys
import json
import math

GATE_CELLS = ["SYNTH", "SYNTH2", "SYNTH3", "SYNTH4", "SYNTH5", "E0", "E1", "E2"]
FAMILY_CELLS = ["squared_sum", "diff_squares", "sum_cubes", "diff_cubes", "cube_prod",
                "prod_sums", "nested_pow", "quad_factor", "plain_pow", "higher_pow",
                "prod_sum_pow"]
UNSEEN_CELLS = ["cube_sum", "prod_pows", "triple_prod"]
N_LEARN = len(GATE_CELLS) + len(FAMILY_CELLS)       # 19 cells that may carry reward/credit
N_GRID = N_LEARN + len(UNSEEN_CELLS)                # 22
RUBRIC_AXES = ("A", "B", "C", "D")

CLASSES = ["EXPAND", "FACTOR", "COLLECT", "PAD", "MACRO", "BANK"]
_SINGLE_CLASS = {
    "DISTRIBUTE": "EXPAND", "EXPAND_POW": "EXPAND", "EXPAND_SQUARE": "EXPAND",
    "EXPAND_PRODUCT": "EXPAND", "EXPAND_SQUARE_PROD": "EXPAND", "POW_PRODUCT": "EXPAND",
    "POW_POW": "EXPAND",
    "FACTOR": "FACTOR", "FACTOR_QUADRATIC": "FACTOR", "FACTOR_SQUARE": "FACTOR",
    "DIFF_SQUARES": "FACTOR", "SUM_CUBES": "FACTOR", "DIFF_CUBES": "FACTOR",
    "COLLECT": "COLLECT", "COMBINE_POW": "COLLECT",
    "ADD_CANCEL": "PAD", "SPLIT_COEFF": "PAD",
    "DERIV_EXPAND": "EXPAND",
    # Batch 5 (2026-11-13): reorder/regroup moves change nothing
    # (PAD); COMPLETE_SQUARE factors a quadratic into a square form;
    # POW_ONE / CANCEL_COMMON / DIV_ONE / MERGE_DIV simplify or
    # combine (COLLECT); SPLIT_DIV expands one fraction into a sum.
    "COMMUTE_ADD": "PAD", "COMMUTE_MUL": "PAD",
    "ASSOCIATE_ADD": "PAD", "ASSOCIATE_MUL": "PAD",
    "COMPLETE_SQUARE": "FACTOR",
    "POW_ONE": "COLLECT",
    "SPLIT_DIV": "EXPAND", "CANCEL_COMMON": "COLLECT",
    "DIV_ONE": "COLLECT", "MERGE_DIV": "COLLECT",
    # Batch 6 (2026-11-13): FACTOR_COMMON pulls a factor out
    # (FACTOR); DIV_POW_EXPAND / SPLIT_DENOM expand a fraction
    # (EXPAND); the rest simplify or combine fractions (COLLECT).
    "FACTOR_COMMON": "FACTOR",
    "DIV_POW_EXPAND": "EXPAND", "SPLIT_DENOM": "EXPAND",
    "REDUCE_FRAC": "COLLECT", "CANCEL_POW": "COLLECT",
    "MUL_FRAC": "COLLECT", "FLIP_DIV": "COLLECT",
    "ADD_FRAC": "COLLECT", "ZERO_DIV": "COLLECT",
}
CLASS_HUE = {"EXPAND": 0.07, "FACTOR": 0.58, "COLLECT": 0.33, "PAD": 0.0,
             "MACRO": 0.80, "BANK": 0.13}          # orange, blue, green, grey, violet, gold
STOCK_MACRO_PREFIX = "MACRO"
CONF_K = 5.0
CREDIT_EMA = 0.15


def token_class(name):
    if name is None:
        return "PAD"
    if name in _SINGLE_CLASS:
        return _SINGLE_CLASS[name]
    if name.startswith(STOCK_MACRO_PREFIX):
        return "MACRO"
    if name.startswith("OP:"):
        return "PAD"
    return "BANK"


def unit_token_name(edit):
    """Returns the unit token identifier for a single edit (op, i, j, tok).
    One edit is always one unit; a banked macro is kept as its single macro name."""
    if isinstance(edit, (tuple, list)) and len(edit) == 4:
        op, _i, _j, tok = edit
        return tok if tok is not None else f"OP:{op.upper()}"
    return str(edit)


def count_units(edits_or_tokens):
    """Every proposed edit or banked macro token counts as exactly ONE unit,
    never expanded into its component moves."""
    return len(list(edits_or_tokens))


def grid_vector(gate_pass, fam_rates, unseen_rates=None):
    """22-vector (lists in, list out). Missing unseen cells are None."""
    out = [float(x) for x in gate_pass] + [float(x) for x in fam_rates]
    out += ([float(x) for x in unseen_rates] if unseen_rates is not None
            else [None] * len(UNSEEN_CELLS))
    return out


def grid_kind(child, parent, tol=1e-9):
    """Label what an edit did on the 19 learnable cells, relative to its parent."""
    ng = len(GATE_CELLS)
    dg = [child[i] - parent[i] for i in range(ng)]
    df = [child[i] - parent[i] for i in range(ng, N_LEARN)]
    gg, lg = sum(d > tol for d in dg), sum(d < -tol for d in dg)
    gf, lf = sum(d > tol for d in df), sum(d < -tol for d in df)
    if not (gg or lg or gf or lf):
        return "NEUTRAL"
    if (gg or gf) and not (lg or lf):
        return "UNIVERSAL" if (gg and gf) else ("GATE_ONLY" if gg else "FAMILY_ONLY")
    if (lg or lf) and not (gg or gf):
        return "BREAKS"
    return "MIXED"


class TokenBook:
    """Per-line book of what every type token and unit instance ID has done.
    Brightness tracks prediction accuracy (stored in self.credit for compatibility)."""
    def __init__(self):
        self.n = {}            # token -> number of edits that introduced it
        self.credit = {}       # token -> EMA of prediction accuracy (brightness input)
        self.cell_sum = {}     # token -> 19-vector, sum of cell values of variants containing it
        self.cell_n = {}       # token -> count of those variants
        self.kinds = {}        # token -> {kind: count} for edits that introduced it
        self.edit_counter = 0
        self.all_cell_sum = [0.0] * N_LEARN
        self.all_cell_n = 0
        # 4-axis rubric tracking per token type and per unit instance ID
        self.rubric_sum = {}           # token -> [sum_A, sum_B, sum_C, sum_D]
        self.rubric_combined_sum = {}  # token -> sum of combined product grade
        self.rubric_n = {}             # token -> count of graded units
        self.units = {}                # eid -> unit color ID record with rubric position

    # ---- instance ids (one edit = one unit = one color ID)
    def next_id(self, tag, rno):
        self.edit_counter += 1
        return f"{tag}:r{rno}:e{self.edit_counter}"

    def register_unit(self, eid, edit, child_seq=None):
        """Registers a single proposed edit (or banked macro edit) as ONE unit
        with its color ID before it runs through the machine."""
        tname = unit_token_name(edit)
        hexc, info = self.colour(tname)
        op = edit[0] if isinstance(edit, (tuple, list)) and len(edit) == 4 else "edit"
        rec = {
            "eid": eid,
            "op": op,
            "token": tname,
            "class": info["class"],
            "hex": hexc,
            "unit_count": 1,
            "child": list(child_seq) if child_seq is not None else None,
            "rubric": None,
            "prediction_accuracy": None,
        }
        self.units[eid] = rec
        return rec

    # ---- updates
    def see_variant(self, seq_tokens, cells18):
        """Tally: every token present in a variant gets that variant's cells."""
        self.all_cell_n += 1
        for i in range(N_LEARN):
            self.all_cell_sum[i] += cells18[i]
        for t in set(seq_tokens):
            s = self.cell_sum.setdefault(t, [0.0] * N_LEARN)
            for i in range(N_LEARN):
                s[i] += cells18[i]
            self.cell_n[t] = self.cell_n.get(t, 0) + 1

    def see_edit(self, token, advantage, kind="NEUTRAL", rubric_grade=None, eid=None):
        """Updates token brightness credit (EMA of prediction accuracy) and rubric position."""
        if rubric_grade is not None:
            axes = rubric_grade.get("axes") if isinstance(rubric_grade, dict) else None
            if axes is None and isinstance(rubric_grade, dict):
                axes = {k: rubric_grade[k] for k in RUBRIC_AXES if k in rubric_grade}
            elif axes is None:
                axes = {k: float(rubric_grade[i]) for i, k in enumerate(RUBRIC_AXES)}
            vec = [float(axes[k]) for k in RUBRIC_AXES]
            comb = int(rubric_grade.get("combined", vec[0] * vec[1] * vec[2] * vec[3])) if isinstance(rubric_grade, dict) else int(vec[0] * vec[1] * vec[2] * vec[3])
            if token is not None:
                rs = self.rubric_sum.setdefault(token, [0.0, 0.0, 0.0, 0.0])
                for i in range(4):
                    rs[i] += vec[i]
                self.rubric_combined_sum[token] = self.rubric_combined_sum.get(token, 0.0) + comb
                self.rubric_n[token] = self.rubric_n.get(token, 0) + 1
            if eid is not None:
                u = self.units.setdefault(eid, {
                    "eid": eid,
                    "token": token,
                    "class": token_class(token),
                    "unit_count": 1,
                })
                u["rubric"] = {
                    "axes": {k: int(round(vec[i])) for i, k in enumerate(RUBRIC_AXES)},
                    "vector": [int(round(x)) for x in vec],
                    "combined": comb,
                }
                u["prediction_accuracy"] = float(advantage)

        if token is None:
            if eid is not None and eid in self.units:
                self.units[eid]["hex"] = self.colour(self.units[eid]["token"])[0]
            return
        self.n[token] = self.n.get(token, 0) + 1
        old = self.credit.get(token)
        self.credit[token] = advantage if old is None else (1 - CREDIT_EMA) * old + CREDIT_EMA * advantage
        k = self.kinds.setdefault(token, {})
        k[kind] = k.get(kind, 0) + 1
        if eid is not None and eid in self.units:
            self.units[eid]["hex"] = self.colour(token)[0]

    def record_unit_rubric(self, eid, edit_or_token, rubric_grade, pred_accuracy, kind="NEUTRAL"):
        """Records a proposed unit's 4-axis rubric grade and prediction accuracy."""
        tok = edit_or_token[3] if isinstance(edit_or_token, (tuple, list)) and len(edit_or_token) == 4 else edit_or_token
        tname = unit_token_name(edit_or_token)
        if eid not in self.units:
            self.register_unit(eid, edit_or_token)
        self.see_edit(tok if tok is not None else tname, pred_accuracy, kind=kind,
                      rubric_grade=rubric_grade, eid=eid)
        return self.units[eid]

    # ---- readouts
    def confidence(self, t):
        n = self.n.get(t, 0)
        return n / (n + CONF_K)

    def rubric_position(self, t):
        """Mean 4-axis rubric position (A, B, C, D in 1..10 + combined product) for token t."""
        rn = self.rubric_n.get(t, 0)
        if not rn:
            return None
        rs = self.rubric_sum[t]
        axes = {k: round(rs[i] / rn, 3) for i, k in enumerate(RUBRIC_AXES)}
        return {
            "axes": axes,
            "vector": [axes[k] for k in RUBRIC_AXES],
            "combined": round(self.rubric_combined_sum.get(t, 0.0) / rn, 2),
        }

    def tally_summary(self, t):
        """(gate_mean, family_mean) of variants containing t, centred on the all-variant mean."""
        n = self.cell_n.get(t, 0)
        if not n or not self.all_cell_n:
            return 0.0, 0.0
        s, a = self.cell_sum[t], self.all_cell_sum
        ng = len(GATE_CELLS)
        g = sum(s[i] for i in range(ng)) / (n * ng) - sum(a[i] for i in range(ng)) / (self.all_cell_n * ng)
        f = (sum(s[i] for i in range(ng, N_LEARN)) / (n * len(FAMILY_CELLS))
             - sum(a[i] for i in range(ng, N_LEARN)) / (self.all_cell_n * len(FAMILY_CELLS)))
        return g, f

    def features(self, t):
        """Numbers the net sees for token t (10 dims): class one-hot (6), credit (prediction accuracy),
        confidence, gate-tally, family-tally."""
        cls = token_class(t)
        oh = [1.0 if c == cls else 0.0 for c in CLASSES]
        cr = self.credit.get(t, 0.0)
        cr = max(-1.0, min(1.0, cr))
        g, f = self.tally_summary(t)
        return oh + [cr, self.confidence(t), g, f]

    def colour(self, t):
        """(hex colour, dict of what it encodes, including rubric_position and prediction_accuracy)."""
        cls = token_class(t)
        conf = self.confidence(t)
        cr = self.credit.get(t, 0.0)
        val = 0.30 + 0.70 / (1.0 + math.exp(-4.0 * cr))
        sat = 0.15 + 0.85 * conf if cls != "PAD" else 0.0
        r, g, b = colorsys.hsv_to_rgb(CLASS_HUE[cls], sat, val)
        return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)), {
            "class": cls,
            "credit": round(cr, 4),
            "prediction_accuracy": round(cr, 4),
            "brightness": round(val, 4),
            "saturation": round(sat, 4),
            "confidence": round(conf, 3),
            "n_edits": self.n.get(t, 0),
            "rubric_position": self.rubric_position(t),
        }

    def table(self):
        out = {}
        for t in sorted(set(self.n) | set(self.cell_n) | set(self.rubric_n)):
            hexc, info = self.colour(t)
            g, f = self.tally_summary(t)
            info = dict(info, hex=hexc, gate_tally=round(g, 4), family_tally=round(f, 4),
                        variants=self.cell_n.get(t, 0), kinds=self.kinds.get(t, {}))
            out[t] = info
        return out


class Provenance:
    """child sequence -> tuple of instance ids, one per item (first derivation wins)."""
    def __init__(self):
        self.tags = {}

    def root(self, seq, tag="root"):
        self.tags.setdefault(tuple(seq), tuple(f"{tag}#{i}" for i in range(len(seq))))

    def derive(self, parent, child, edit, eid):
        parent, child = tuple(parent), tuple(child)
        pt = list(self.tags.get(parent, ("?",) * len(parent)))
        op, i, j, _tok = edit
        if op == "replace":
            pt[i] = eid
        elif op == "insert":
            pt.insert(i, eid)
        elif op == "delete":
            del pt[i]
        elif op == "swap":
            pt[i], pt[j] = pt[j], pt[i]
        if len(pt) == len(child):
            self.tags.setdefault(child, tuple(pt))

    def of(self, seq):
        return self.tags.get(tuple(seq))


def html_report(book, champion_seqs, path, title="Mutagen net: token colours"):
    """Small standalone HTML: the colour legend + token table + champion sequences with
    each item coloured by its token. Pure view; nothing here feeds back into the run."""
    rows = []
    tab = book.table()
    for t, info in sorted(tab.items(), key=lambda kv: -kv[1]["credit"]):
        rpos = info.get("rubric_position")
        rpos_str = json.dumps(rpos["axes"]) if rpos else "-"
        rows.append(f"<tr><td><span style='background:{info['hex']};padding:2px 8px;border-radius:4px;"
                    f"color:#000'>{t}</span></td><td>{info['class']}</td><td>{info['n_edits']}</td>"
                    f"<td>{info['credit']:+.3f}</td><td>{info['confidence']:.2f}</td>"
                    f"<td>{info['gate_tally']:+.3f}</td><td>{info['family_tally']:+.3f}</td>"
                    f"<td>{rpos_str}</td><td>{json.dumps(info['kinds'])}</td></tr>")
    champs = []
    for name, seq in champion_seqs.items():
        chips = " ".join(f"<span style='background:{book.colour(t)[0]};padding:2px 8px;border-radius:4px;"
                         f"color:#000'>{t}</span>" for t in seq)
        champs.append(f"<p><b>{name}</b>: {chips}</p>")
    html = (f"<html><head><meta charset='utf-8'><title>{title}</title></head><body style='font-family:sans-serif'>"
            f"<h2>{title}</h2><p>hue = class (EXPAND orange, FACTOR blue, COLLECT green, PAD grey, MACRO violet, "
            f"BANK gold); saturation = confidence; brightness = prediction accuracy.</p>"
            f"<table border=1 cellpadding=4><tr><th>token</th><th>class</th><th>edits</th><th>pred acc</th>"
            f"<th>conf</th><th>gate tally</th><th>family tally</th><th>rubric pos</th><th>edit kinds</th></tr>{''.join(rows)}</table>"
            f"<h3>Champions</h3>{''.join(champs)}</body></html>")
    with open(path, "w") as fh:
        fh.write(html)
