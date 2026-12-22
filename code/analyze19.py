# FINAL round-6 integration: all three experts in. Expectations for schema/base/LLM-direct
# are exact if every cutoff-tie member is now judged; report judged/tie coverage per cell.
import csv
import os
import numpy as np

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def P(*parts):
    return os.path.join(ROOT, *parts)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analyze16.py')).read().split("print('=== TIE EXPECTATIONS")[0])

def load6(path, delim, conv):
    return {(r['pattern'], r['incident_id']): conv(r['relevant']) for r in csv.DictReader(open(path, encoding='utf-8'), delimiter=delim)}
r6 = {'expert1': load6(P('judgments', 'judgments_expert1_round6.csv'), ',', lambda v: 1 if v.strip() == 'relevant' else 0),
      'expert2': load6(P('judgments', 'judgments_expert2_round6.tsv'), '\t', lambda v: 1 if v.strip() == 'relevant' else 0),
      'expert3': load6(P('judgments', 'judgments_expert3_round6.csv'), ',', lambda v: int(v))}
for k in r6['expert1']:
    votes[k] = {'expert1': r6['expert1'][k], 'expert2': r6['expert2'][k], 'expert3': r6['expert3'][k]}
maj = {k: 1 if sum(v.values()) >= 2 else 0 for k, v in votes.items()}
print('total judged pairs:', len(maj))

# Fleiss kappa round 6
rows = [[votes[k][j] for j in JUDGES] for k in r6['expert1']]
N = len(rows); counts = np.zeros((N, 2))
for i, v in enumerate(rows):
    for x in v: counts[i, x] += 1
unan = int(sum(1 for v in rows if v[0] == v[1] == v[2]))
pj = counts.sum(0) / (N * 3); Pe = float((pj ** 2).sum())
Pi = ((counts ** 2).sum(1) - 3) / 6
print(f'round 6: unanimous {unan}/141, Fleiss kappa = {(Pi.mean()-Pe)/(1-Pe):.2f}')

def expectations3(pid, sfn):
    order = sorted(pool_ids, key=lambda i: (-sfn(i, pid), int(i)))
    det = sum(maj.get((pid, i), 0) for i in order[:15]) / 15
    cutoff = sfn(order[14], pid)
    above = [i for i in pool_ids if sfn(i, pid) > cutoff]
    tied = [i for i in pool_ids if sfn(i, pid) == cutoff]
    slots = 15 - len(above)
    base_rel = sum(maj.get((pid, i), 0) for i in above)
    jt = [i for i in tied if (pid, i) in maj]
    rel_jt = sum(maj[(pid, i)] for i in jt)
    exp = (base_rel + slots * (rel_jt / len(tied))) / 15 if tied else det
    return det, exp, len(tied), len(jt)

print('\n=== FINAL expected P@15 (det / expected; tie judged coverage) ===')
final = {}
for name, sfn in METHODS.items():
    es = []
    for p in PIDS:
        det, exp, nt, nj = expectations3(p, sfn)
        es.append(exp)
        print(f'{name:9s} {p}: det {det:.2f} exp {exp:.2f} (tie {nt}, judged {nj})')
    final[name] = es
    print(f'{name:9s} MEANS focal {np.mean(es[:3]):.3f} | five {np.mean(es):.3f}\n')

CLUSTER = {'541','615','623','709','852','1074','1099','1138','1145','1196','1447','1499','1577','1603','1682','1724','1727','1813'}
print('=== FINAL cluster-capped expected P@15 ===')
def capped(pid, sfn):
    order = sorted(pool_ids, key=lambda i: (-sfn(i, pid), int(i)))
    cutoff = sfn(order[14], pid)
    above = [i for i in pool_ids if sfn(i, pid) > cutoff]
    tied = [i for i in pool_ids if sfn(i, pid) == cutoff]
    slots = 15 - len(above); w = slots / len(tied) if tied else 0
    wt = lambda i: 1.0 if i in above else w
    tot = sum(maj.get((pid, i), 0) * wt(i) for i in above + tied)
    cl = sum(maj.get((pid, i), 0) * wt(i) for i in above + tied if i in CLUSTER)
    return tot / 15, (tot - max(0.0, cl - 1)) / 15
for name, sfn in METHODS.items():
    cells = []
    for p in PIDS:
        raw, cap = capped(p, sfn)
        cells.append(f'{p} {raw:.2f}/{cap:.2f}')
    print(name.ljust(9), ' | '.join(cells))
