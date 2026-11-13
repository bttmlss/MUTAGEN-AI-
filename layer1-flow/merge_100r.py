"""Merge the 9 new net lines from the 100-round resume into the main 100r file.

Original: net_engine_results_single_net_100r.json (11 runs: 10 random + net m0 s11)
Resume:   net_engine_results_single_net_100r_net_resume.json (10 net runs,
          incl. a deterministic repeat of net m0 s11 as a check)
Result:   20/20 runs. The repeat is verified against the original line
          (ignoring per-round 'secs') and NOT duplicated.
"""
import json, copy, shutil

ORIG = 'net_engine_results_single_net_100r.json'
RESUME = 'net_engine_results_single_net_100r_net_resume.json'

orig = json.load(open(ORIG))
resume = json.load(open(RESUME))

def key(r):
    return (r['arm'], r['line'], r['seed'])

def strip_secs(run):
    d = copy.deepcopy(run)
    for rnd in d['rounds']:
        rnd.pop('secs', None)
    return d

orig_keys = {key(r) for r in orig['runs']}
print(f"original: {len(orig['runs'])} runs "
      f"({sum(1 for r in orig['runs'] if r['arm']=='random')} random, "
      f"{sum(1 for r in orig['runs'] if r['arm']=='net')} net)")
print(f"resume:   {len(resume['runs'])} runs "
      f"({sum(1 for r in resume['runs'] if r['arm']=='random')} random, "
      f"{sum(1 for r in resume['runs'] if r['arm']=='net')} net)")

assert len(resume['runs']) == 10, "resume should hold 10 net runs"
assert all(r['arm'] == 'net' for r in resume['runs']), "resume must be net-only"

# determinism check on the repeated line
dup_key = ('net', 'm0', 11)
orig_repeat = next(r for r in orig['runs'] if key(r) == dup_key)
res_repeat = next(r for r in resume['runs'] if key(r) == dup_key)
assert strip_secs(orig_repeat) == strip_secs(res_repeat), \
    "deterministic repeat of net m0 s11 DOES NOT match the original line"
print("deterministic repeat net m0 s11: MATCHES original line")

new_runs = [r for r in resume['runs'] if key(r) not in orig_keys]
assert len(new_runs) == 9, f"expected 9 new runs, got {len(new_runs)}"
assert all(len(r['rounds']) == 100 for r in new_runs), "every new run must be 100 rounds"

shutil.copy(ORIG, ORIG + '.before-merge')
merged = copy.deepcopy(orig)
merged['runs'] = orig['runs'] + new_runs
assert len(merged['runs']) == 20, "merged file must hold 20 runs"
json.dump(merged, open(ORIG, 'w'))
print(f"merged: {len(merged['runs'])} runs "
      f"({sum(1 for r in merged['runs'] if r['arm']=='random')} random, "
      f"{sum(1 for r in merged['runs'] if r['arm']=='net')} net) -> {ORIG}")
print("backup of pre-merge file:", ORIG + '.before-merge')
