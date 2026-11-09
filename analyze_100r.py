"""Analyze the 100-round single-net run vs the 50-round drift-fix run.

Run when net_engine_results_single_net_100r.json is complete (20/20 lines):
    PYTHONHASHSEED=0 python3 analyze_100r.py

Checks:
  1. Determinism: first 50 rounds of each 100-round line == my 50-round
     drift-fix run (same code, same seeds) -- must be True.
  2. Drift durability: per-10-round-block pred_rew for rounds 51-100 vs
     rounds 41-50 (0.986). If the anchor holds, blocks 51-100 stay ~0.98
     with ~0 zero-band hits. If drift returns, late blocks fall.
  3. Task at round 100: final-round means vs round-50 means
     (gate 6.90 / fresh 1.00 / unseen 1.00 / shape 51.63).
  4. Paired net-random bootstrap at round 100 (repo's own paired_boot).
"""
import json, sys, statistics as st
from collections import Counter

sys.path.insert(0, '.')
from run_net_engine import paired_boot

def load(p):
    return json.load(open(p))

def strip_secs(d):
    import copy
    d = copy.deepcopy(d)
    for r in d['runs']:
        for rnd in r['rounds']:
            rnd.pop('secs', None)
    return d

r100 = load('net_engine_results_single_net_100r.json')
r50f = load('/home/hatch/workspace/anchorforge/drift-verify/restart/my_drift_fix_50r.json')
base = load('net_engine_results_single_net_50r.json')
print(f"100-round lines: {len(r100['runs'])}/20 (expect 20)")

# 1. determinism
ref = {(r['arm'], r['line'], r['seed']): r for r in strip_secs(r50f)['runs']}
cur = strip_secs(r100)
bad = []
for r in cur['runs']:
    k = (r['arm'], r['line'], r['seed'])
    if r['rounds'][:50] != ref[k]['rounds']:
        bad.append(k)
print("determinism (first 50 rounds == 50-round run):",
      "PASS" if not bad else f"FAIL {bad}")

net = [r for r in r100['runs'] if r['arm'] == 'net']
# 2. per-block pred_rew, 10 blocks of 10 rounds
print("--- net per-10-round-block pred_rew (100 rounds) ---")
for lo in range(1, 101, 10):
    vals, bands = [], []
    for r in net:
        vals.extend(x['reward'] for x in r['rounds'][lo-1:lo+9])
        bands.extend(x['band_hit'] for x in r['rounds'][lo-1:lo+9])
    c = Counter(bands)
    print(f"  rounds {lo:3d}-{lo+9:3d}: mean={st.mean(vals):.3f}  "
          f"0-band={c.get(0,0)}  bands={dict(sorted(c.items()))}")
print(f"  overall mean={st.mean(x['reward'] for r in net for x in r['rounds']):.3f}  "
      f"total 0-band={sum(1 for r in net for x in r['rounds'] if x['band_hit']==0)}")
print("  (50-round run: blocks 0.964/0.997/0.984/0.989/0.986, total 0-band 1)")

# 3. task at round 100 vs round 50
def finals(runs, idx):
    out = {}
    for k in ('gate_bounty', 'fresh', 'unseen', 'shape'):
        out[k] = st.mean(r['rounds'][idx]['cross'][k] for r in runs)
    return out
f100 = finals(net, -1)
f50 = finals(net, 49)
print("--- net task means: round 100 vs round 50 ---")
for k in f100:
    print(f"  {k:12s} round100={f100[k]:.3f}  round50={f50[k]:.3f}")

# 4. paired bootstrap at round 100
net_s = sorted(net, key=lambda r: (r['line'], r['seed']))
rnd = sorted([r for r in r100['runs'] if r['arm'] == 'random'],
             key=lambda r: (r['line'], r['seed']))
print("--- paired net-random at round 100 (bootstrap) ---")
for k in ('gate_bounty', 'fresh', 'unseen', 'shape'):
    a = [r['rounds'][-1]['cross'][k] for r in rnd]
    b = [r['rounds'][-1]['cross'][k] for r in net_s]
    m, ci = paired_boot(a, b)
    print(f"  {k:12s} {m:+.2f} ({ci[0]}, {ci[1]})")
print("  (50-round run paired: gate +0.70 (0.3, 1.15), fresh +0.10,"
      " unseen +0.12, shape -2.21)")
