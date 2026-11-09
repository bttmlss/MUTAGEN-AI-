import json, statistics as st, sys
r = json.load(open("macro_bank_results.json"))
print(f"{'arm':5s} n | champ exp_len | champ bounty | champ items | held pass | held macro-fires | bank max len | bank held-fire (mean) | bank wall-fire")
for arm in ("base", "gate", "bank"):
    rs = [x for x in r if x["arm"] == arm]
    f = lambda xs: f"{st.mean(xs):.2f}"
    bf = [v for x in rs for v in x["held_out"]["bank_held_fire"].values()]
    wf = [v for x in rs for v in x["held_out"]["bank_wall_fire"].values()]
    print(f"{arm:5s} {len(rs)} | {f([x['held_out']['champ_expanded_len'] for x in rs]):>13s} | "
          f"{f([x['rounds'][-1]['champ_bounty'] or 0 for x in rs]):>12s} | {f([len(x['final_champ']) for x in rs]):>11s} | "
          f"{f([x['held_out']['champ_pass'] for x in rs]):>9s} | {f([x['held_out']['champ_macro_fires'] for x in rs]):>16s} | "
          f"{f([x['rounds'][-1]['bank_max_len'] for x in rs]):>12s} | {(f(bf) if bf else '-'):>21s} | {(f(wf) if wf else '-')}")
