#!/usr/bin/env python3
"""cross_domain_strips: the multiplication-table / strips analysis
(Adrian's directive, 2026-11-10).

The table is DOMAIN x DOMAIN, like a multiplication table where
both axes are the same kind of thing. Rows = source domain (the
domain the net trained on). Columns = target domain (the domain it
is tested on). The strips are the rows and columns (each domain's
strip). The nets are NOT on an axis — the transfer per net lives
INSIDE the cells (one table per net, plus one for the combined
prediction).

All numbers are read from cross_domain_net_results.json (the
2026-11-10 cross-domain test). NOTHING is invented or smoothed.
A cell with no data is left blank and labeled "no data".

The three tables:
  COMBINED   the combined prediction (average of both nets + synergy
             bonus). Cell = combined accuracy for source->target.
  NET_MICRO  Net_micro's accuracy on its OWN yardstick (fat/micro).
             Cell = Net_micro's fat accuracy for source->target.
  NET_MACRO  Net_macro's accuracy on its OWN yardstick (lean/macro).
             Cell = Net_macro's lean accuracy for source->target.

Source of each cell (from the results JSON):
  math->math  math_only["trained"]["math"]   (trained on math, tested on math)
  math->code  math_only["zero_shot"]["code"] (trained on math, tested on code)
  code->math  code_only["zero_shot"]["math"] (trained on code, tested on math)
  code->code  code_only["trained"]["code"]   (trained on code, tested on code)
The diagonal is in-domain accuracy (the baseline for comparison);
the off-diagonal is zero-shot transfer.

Chance is 1/3 (3 candidates per tournament). Cells are colored by
accuracy: below chance = dark red, at chance = gray, above chance =
gold (bright). The dissociation is visible at a glance: Net_micro's
fat strip is bright in every cell; Net_macro's lean strip is bright
in the code column and dark in the math column.
"""
import json
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

RESULTS_PATH = os.path.join(HERE, "cross_domain_net_results.json")
STRIPS_JSON = os.path.join(HERE, "cross_domain_strips.json")
GRAPHIC_PATH = os.path.expanduser(
    "~/workspace/your_files/cross-domain-strips-2026-11-10.html")

CHANCE = 1.0 / 3.0


def _cell(summary):
    """One cell's numbers from a per-domain summary dict (or None if
    there is no data). Returns {accuracy, synergy_rate, n, lean_gate}
    or None."""
    if summary is None:
        return None
    acc = summary.get("accuracy")
    if acc is None:
        return None
    return {
        "accuracy": acc,
        "synergy_rate": summary.get("synergy_rate"),
        "n": summary.get("n"),
        "lean_gate_pass": summary.get("lean_gate_pass"),
    }


def _per_net_cell(summary, key):
    """One per-net cell: the net's accuracy on its own yardstick.
    Returns {accuracy, n} or None."""
    if summary is None:
        return None
    acc = summary.get(key)
    if acc is None:
        return None
    n_key = "n_micro" if "micro" in key else "n_macro"
    return {"accuracy": acc, "n": summary.get(n_key)}


def build_strips(results_path=RESULTS_PATH):
    """Build the three domain x domain tables from the real results.
    Returns the strips dict."""
    with open(results_path) as f:
        r = json.load(f)
    math_only = r["math_only"]
    code_only = r["code_only"]
    # Source -> target summaries.
    src = {
        ("math", "math"): math_only["trained"]["math"],
        ("math", "code"): math_only["zero_shot"]["code"],
        ("code", "math"): code_only["zero_shot"]["math"],
        ("code", "code"): code_only["trained"]["code"],
    }
    tables = {}
    # Combined prediction table.
    tables["combined"] = {
        "title": "COMBINED prediction (average of both nets + synergy bonus)",
        "cells": {(s, t): _cell(src[(s, t)]) for s in ("math", "code")
                  for t in ("math", "code")},
    }
    # Net_micro on its own yardstick (fat/micro).
    tables["net_micro"] = {
        "title": "Net_micro — fat ranking (its own yardstick)",
        "cells": {(s, t): _per_net_cell(src[(s, t)], "net_micro_on_micro")
                  for s in ("math", "code") for t in ("math", "code")},
    }
    # Net_macro on its own yardstick (lean/macro).
    tables["net_macro"] = {
        "title": "Net_macro — lean ranking (its own yardstick)",
        "cells": {(s, t): _per_net_cell(src[(s, t)], "net_macro_on_macro")
                  for s in ("math", "code") for t in ("math", "code")},
    }
    return {
        "source": os.path.basename(results_path),
        "rounds": r["rounds"],
        "seeds": r["seeds"],
        "baselines": r["baselines"],
        "verdict": r["verdict"]["verdict"],
        "tables": tables,
    }


def _color_for(value):
    """Background color for an accuracy: below chance dark red, at
    chance gray, above chance gold. Returns (bg_rgb, text_color)."""
    if value is None:
        return (42, 42, 46), "#9a978f"
    # Dark red (0.0) -> gray (chance) -> gold (1.0).
    red = (90, 26, 26)
    gray = (42, 42, 46)
    gold = (201, 162, 39)
    if value <= CHANCE:
        t = value / CHANCE if CHANCE else 0.0
        bg = tuple(round(red[i] + (gray[i] - red[i]) * t) for i in range(3))
    else:
        t = (value - CHANCE) / (1.0 - CHANCE)
        bg = tuple(round(gray[i] + (gold[i] - gray[i]) * t) for i in range(3))
    # Text: dark on bright gold, light on dark.
    lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    text = "#0e0f12" if lum > 110 else "#e8e6e1"
    return bg, text


def _rgb(rgb):
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def render_html(strips):
    """Render the three domain x domain tables as an HTML graphic."""
    def cell_html(cell, extra=""):
        if cell is None:
            return ('<td style="background:#22242a;color:#9a978f;">'
                    '<b>no data</b></td>')
        bg, text = _color_for(cell["accuracy"])
        acc = f"{cell['accuracy']:.3f}"
        n = cell.get("n")
        n_txt = f"n={n}" if n is not None else ""
        syn = cell.get("synergy_rate")
        syn_txt = (f"synergy {syn:.3f}" if syn is not None else "")
        sub = " &middot; ".join(x for x in (n_txt, syn_txt) if x)
        sub_html = f'<div class="sub">{sub}</div>' if sub else ""
        return (f'<td style="background:{_rgb(bg)};color:{text};">'
                f'<b>{acc}</b>{sub_html}{extra}</td>')

    def table_html(key, title, note):
        t = strips["tables"][key]
        rows = []
        for s in ("math", "code"):
            cells = "".join(cell_html(t["cells"][(s, c)])
                            for c in ("math", "code"))
            rows.append(f"<tr><th>{s}</th>{cells}</tr>")
        return (f"<h2>{title}</h2><p class='note'>{note}</p>"
                f"<table><tr><th></th><th>target: math</th>"
                f"<th>target: code</th></tr>"
                + "".join(rows) + "</table>")

    b = strips["baselines"]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Cross-Domain Strips — domain x domain transfer (Nov 10, 2026)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0e0f12; color: #e8e6e1; font-family: Georgia, "Times New Roman", serif; }}
  .page {{ max-width: 880px; margin: 0 auto; padding: 28px 24px 40px; }}
  h1 {{ font-size: 28px; margin: 0 0 4px; }}
  .sub {{ color: #9a978f; font-size: 14px; margin-bottom: 6px; }}
  .verdict {{ font-size: 15px; margin: 10px 0 20px; }}
  .verdict b {{ color: #e8c95a; }}
  h2 {{ font-size: 19px; margin: 22px 0 2px; }}
  .note {{ color: #9a978f; font-size: 13px; margin: 0 0 8px; line-height: 1.5; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 6px; }}
  th, td {{ border: 1px solid #55524b; padding: 12px 14px; text-align: center; }}
  th {{ background: #17181c; font-family: Arial, sans-serif; font-size: 13px; }}
  td b {{ font-size: 22px; font-family: Arial, sans-serif; }}
  td .sub {{ font-size: 11px; margin-top: 4px; font-family: Arial, sans-serif; opacity: 0.85; }}
  .legend {{ display: flex; gap: 18px; font-size: 12px; color: #9a978f; margin: 4px 0 18px; font-family: Arial, sans-serif; flex-wrap: wrap; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .sw {{ width: 14px; height: 14px; border-radius: 3px; display: inline-block; border: 1px solid #55524b; }}
  .read {{ border: 1px solid #55524b; border-radius: 10px; padding: 14px 18px; background: #141519; margin-top: 10px; }}
  .read h3 {{ margin: 0 0 6px; font-size: 16px; }}
  .read p, .read li {{ font-size: 13px; line-height: 1.55; color: #cfccc4; }}
  .read ul {{ margin: 0; padding-left: 18px; }}
  .foot {{ margin-top: 22px; color: #9a978f; font-size: 12px; line-height: 1.6; }}
  .foot b {{ color: #cfccc4; }}
</style>
</head>
<body>
<div class="page">
  <h1>Cross-Domain Strips — domain &times; domain transfer</h1>
  <div class="sub">Nov 10, 2026 &middot; rows = source domain (trained on) &middot; columns = target domain (tested on) &middot; real numbers from cross_domain_net_results.json</div>
  <div class="verdict">Verdict: <b>{strips["verdict"]}</b> (combined). Chance = 1/3. Baselines: math multi-net {b["math_multi_net_acc"]}, code heuristic {b["code_heuristic_acc"]} (ceiling).</div>
  <div class="legend">
    <span><i class="sw" style="background:rgb(90,26,26)"></i> 0.0 — anti-correlated</span>
    <span><i class="sw" style="background:rgb(42,42,46)"></i> 0.333 — chance</span>
    <span><i class="sw" style="background:rgb(201,162,39)"></i> 1.0 — perfect transfer</span>
  </div>
  {table_html("combined", "Combined prediction", "Average of both nets + 0.10 synergy bonus on agreement. n=16 per cell (8 micro + 8 macro). The combined table is dragged down by the averaging: the off-diagonal math&rarr;code cell is 0.0625, far below chance.")}
  {table_html("net_micro", "Net_micro — fat ranking", "Net_micro's accuracy on its own yardstick (fat/micro). n=8 per cell. The fat strip is bright in every cell: fat transfers both ways, zero-shot, regardless of which domain it trained on.")}
  {table_html("net_macro", "Net_macro — lean ranking", "Net_macro's accuracy on its own yardstick (lean/macro). n=8 per cell. The lean strip is bright in the code column (0.875) and dark in the math column (0.0) — lean transfers TO code but not TO math, regardless of which domain it trained on.")}
  <div class="read">
    <h3>How to read the gradient</h3>
    <ul>
      <li><b>Net_micro's strip is all bright.</b> Fat (bigger wins) is learnable from the shared features in both domains, so the fat ranking transfers zero-shot both ways: math&rarr;code 1.0, code&rarr;math 0.875.</li>
      <li><b>Net_macro's strip splits by target, not by source.</b> Lean is bright when the target is code (0.875 from either source) and dark when the target is math (0.0 from either source). Code lean is Pareto — smaller is better, learnable from the features. Math lean is profit, which depends on marketplace prices that are NOT in the features, and is anti-correlated with size.</li>
      <li><b>The combined table is null because of the averaging.</b> On each yardstick the average pairs a competent head with an anti-correlated partner (each net is ~1.0 on its own yardstick and ~0.0 on the other, zero-shot), so the combined prediction lands at or below chance off-diagonal.</li>
      <li><b>The diagonal is in-domain accuracy</b> (trained and tested on the same domain), the baseline for comparison. The off-diagonal is zero-shot transfer.</li>
    </ul>
  </div>
  <div class="foot">
    <b>Source:</b> cross_domain_net_results.json — pooled + math-only + code-only runs, 4 rounds, seeds 11 + 22, clean C1, family mixed.<br>
    <b>Cells:</b> math&rarr;math = math-only trained on math; math&rarr;code = math-only zero-shot on code; code&rarr;math = code-only zero-shot on math; code&rarr;code = code-only trained on code.<br>
    <b>Next test:</b> the unified rank signal (cross_domain_unified.py) — the net predicts RANK (1st/2nd/3rd), not the yardstick value, so it never learns a domain-specific direction like "smaller = better."
  </div>
</div>
</body>
</html>"""
    return html


def main():
    strips = build_strips()
    # JSON cannot hold tuple keys; serialize cells with "src->tgt" keys.
    serializable = dict(strips)
    serializable["tables"] = {
        name: {"title": t["title"],
               "cells": {f"{s}->{c}": cell
                         for (s, c), cell in t["cells"].items()}}
        for name, t in strips["tables"].items()
    }
    with open(STRIPS_JSON, "w") as f:
        json.dump(serializable, f, indent=1, default=str)
    # The cells dict uses tuple keys; JSON converts them to strings.
    html = render_html(strips)
    os.makedirs(os.path.dirname(GRAPHIC_PATH), exist_ok=True)
    with open(GRAPHIC_PATH, "w") as f:
        f.write(html)
    print("wrote", STRIPS_JSON)
    print("wrote", GRAPHIC_PATH)
    for name, t in strips["tables"].items():
        print(f"== {name} ==")
        for s in ("math", "code"):
            row = []
            for c in ("math", "code"):
                cell = t["cells"][(s, c)]
                row.append("no data" if cell is None
                           else f"{cell['accuracy']:.3f}")
            print(f"  {s} -> {row[0]} (math), {row[1]} (code)")
    return strips


if __name__ == "__main__":
    main()
