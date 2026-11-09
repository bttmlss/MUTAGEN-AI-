"""Offline cross-test of Sparring run 2's 8 swapped-head (~h0) macro champions
on probes E1 and E2. No new run, yardstick untouched, read-only.
Method: the run's OWN test path (detectors.test_variant) with the run's OWN
probe clones (mutation.seed_probe_clones). E0 is re-run with each champion's
RECORDED macro test_seed and must reproduce the recorded E0 result exactly;
E1/E2 are run with 5 fresh deterministic seeds each to check seed-sensitivity
(apply_sequence picks among legal actions via the seeded rng, so a verdict
that flips with seed is reported as mixed, not hidden)."""
import json, sys
sys.path.insert(0, '/home/hatch/workspace/anchorforge/restart')
from detectors import test_variant
from mutation import MutationFunction, seed_probe_clones

d = json.load(open('/home/hatch/workspace/anchorforge/restart/sparring2_results.json'))
probes = seed_probe_clones()

# donor heads for the parent==donor check (S1 donor = rival run-1 S4 seed head)
seed_heads = {'A': ['FACTOR','FACTOR','EXPAND_POW'], 'B': ['DISTRIBUTE','EXPAND_POW','MACRO2']}
prev_winner_head = {}
champions = []
for r in d['rounds']:
    rn, rn_no = r['round'], int(r['round'][1:])
    for line in ['A','B']:
        L = r['lines'][line]
        rival = 'B' if line == 'A' else 'A'
        donor_head = seed_heads[rival] if rn == 'S1' else prev_winner_head[rival]
        micro_tests = {}
        for att in L['micro']['record']['attempts']:
            for t in att['tests']:
                micro_tests[t['variant']] = t
        for att in L['macro']['record']['attempts']:
            for t in att['tests']:
                if '~h0' in t['variant'] and t['variant'].endswith('~m1'):
                    ptest = micro_tests.get(t['parent'])
                    champions.append({
                        'round': rn, 'round_no': rn_no, 'line': line,
                        'champion': t['variant'], 'seq': t['seq'],
                        'parent': t['parent'],
                        'parent_seq': ptest['seq'] if ptest else None,
                        'donor_head': donor_head,
                        'recorded': {'distinct': t['distinct'], 'changing_steps': t['changing_steps'],
                                     'forward': t['forward'], 'kill': t['kill'],
                                     'stopped': t['stopped'], 'stopped_at': t['stopped_at'],
                                     'test_seed': t['test_seed'], 'trace': t['trace']},
                    })
    for line in ['A','B']:
        prev_winner_head[line] = d['rounds'][rn_no-1]['lines'][line]['macro']['winner_seq'][:3]
assert len(champions) == 8, len(champions)

rows = []
for idx, c in enumerate(champions):
    v = MutationFunction(seq=tuple(c['seq']), label=c['champion'], parent=c['parent'])
    # E0 validation with recorded seed
    e0 = test_variant(v, probes['E0'], c['recorded']['test_seed'])
    e0_match = (e0['distinct'] == c['recorded']['distinct']
                and e0['trace'] == c['recorded']['trace']
                and e0['forward'] == c['recorded']['forward']
                and e0['kill'] == c['recorded']['kill'])
    probe_rows = {}
    for pname, base in (('E1', 940000), ('E2', 950000)):
        trials = []
        for t in range(5):
            seed = base + idx * 10 + t
            tt = test_variant(v, probes[pname], seed)
            trials.append({'seed': seed, 'forward': bool(tt['forward']),
                           'distinct': tt['distinct'], 'changing_steps': tt['changing_steps'],
                           'kill': bool(tt['kill']),
                           'stopped': bool(tt['stopped']),
                           'stopped_at': tt['stopped_at'],
                           'trace_len': len(tt['trace'])})
        probe_rows[pname] = trials
    def frac(pname):
        tr = probe_rows[pname]
        return sum(1 for x in tr if x['forward']), sum(1 for x in tr if x['kill'])
    e1f, e1k = frac('E1'); e2f, e2k = frac('E2')
    crossed = bool(c['recorded']['forward'] and e1f == 5 and e2f == 5
                   and not c['recorded']['kill'] and e1k == 0 and e2k == 0)
    # failure reason per failed probe (from trial 0; all trials share the pattern unless mixed)
    def fail_reason(pname):
        tr = probe_rows[pname]
        if all(x['forward'] for x in tr):
            return None
        x0 = tr[0]
        if x0['trace_len'] == 1 and x0['stopped']:
            return f"immediate stall at first item {x0['stopped_at']} (trace never starts; no-op, not kill)"
        if x0['stopped']:
            return f"mid-sequence stall at {x0['stopped_at']} (distinct {x0['distinct']}, changing {x0['changing_steps']})"
        return f"completed but forward=False (distinct {x0['distinct']}, changing {x0['changing_steps']})"
    rows.append({
        'round': c['round'], 'line': c['line'], 'champion': c['champion'],
        'champ_head': c['seq'][:3], 'parent_head': c['parent_seq'][:3] if c['parent_seq'] else None,
        'donor_head': c['donor_head'],
        'parent_head_is_donor_head': (c['parent_seq'][:3] == c['donor_head']) if c['parent_seq'] else None,
        'E0_distinct_recorded': c['recorded']['distinct'],
        'E0_reproduced_exactly': e0_match,
        'E1_forward_frac': f"{e1f}/5", 'E2_forward_frac': f"{e2f}/5",
        'E1_distinct_range': [min(x['distinct'] for x in probe_rows['E1']), max(x['distinct'] for x in probe_rows['E1'])],
        'E2_distinct_range': [min(x['distinct'] for x in probe_rows['E2']), max(x['distinct'] for x in probe_rows['E2'])],
        'E1_kill_any': e1k > 0, 'E2_kill_any': e2k > 0,
        'alive_all': (not c['recorded']['kill']) and e1k == 0 and e2k == 0,
        'crossed': crossed,
        'E1_fail_reason': fail_reason('E1'), 'E2_fail_reason': fail_reason('E2'),
        'per_seed': probe_rows,
    })

winners_E0 = []
for r in d['rounds']:
    for line in ['A','B']:
        for att in r['lines'][line]['macro']['record']['attempts']:
            for t in att['tests']:
                if t['variant'] == r['lines'][line]['macro']['winner']:
                    winners_E0.append(t['distinct'])
h_E0 = [c['recorded']['distinct'] for c in champions]
out = {'method': 'detectors.test_variant + mutation.seed_probe_clones; E0 replayed with recorded macro test_seed; E1/E2 with 5 fresh deterministic seeds each (940000/950000 + idx*10 + trial)',
       'E0_validation_all_exact': all(r['E0_reproduced_exactly'] for r in rows),
       'mean_E0_distinct_winners': sum(winners_E0)/len(winners_E0),
       'mean_E0_distinct_h_champions': sum(h_E0)/len(h_E0),
       'crossed_count': sum(1 for r in rows if r['crossed']),
       'rows': rows}
json.dump(out, open('/home/hatch/workspace/anchorforge/restart/offline_crosstest_h.json','w'), indent=1)
print('E0 validation all exact:', out['E0_validation_all_exact'])
print('mean E0 distinct winners:', out['mean_E0_distinct_winners'], '| h champions:', out['mean_E0_distinct_h_champions'])
print('crossed:', out['crossed_count'], '/ 8')
for r in rows:
    print(f"{r['round']} {r['line']} | head {r['champ_head']} (parent {r['parent_head']}) | E0 {r['E0_distinct_recorded']} | E1 {r['E1_forward_frac']} {r['E1_distinct_range']} | E2 {r['E2_forward_frac']} {r['E2_distinct_range']} | alive {r['alive_all']} | crossed {r['crossed']}")
    if r['E1_fail_reason']: print('   E1 fail:', r['E1_fail_reason'])
    if r['E2_fail_reason']: print('   E2 fail:', r['E2_fail_reason'])
