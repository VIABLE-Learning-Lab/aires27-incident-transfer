import csv, glob, math, random, re
import numpy as np
from collections import Counter
random.seed(16)
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def P(*parts):
    return os.path.join(ROOT, *parts)


pool = {r['incident_id']: r for r in csv.DictReader(open(P('data', 'pool.csv'), encoding='utf-8'))}
codings = {r['incident_id']: r for r in csv.DictReader(open(P('data', 'codings_all.csv'), encoding='utf-8'))}
rk1, rk2 = {}, {}
for r in csv.DictReader(open(P('data', 'rankings.csv'), encoding='utf-8')): rk1.setdefault(r['pattern'], {})[r['incident_id']] = r
for r in csv.DictReader(open(P('data', 'rankings_v2.csv'), encoding='utf-8')): rk2.setdefault(r['pattern'], {})[r['incident_id']] = r
JUDGES = ['expert1', 'expert2', 'expert3']
votes = {}
for j in JUDGES:
    for fn, rnd in [('judgments', 'round1'), ('judgments2', 'rounds2-3'), ('judgments45', 'round4')]:
        try:
            for r in csv.DictReader(open(P('judgments', f'judgments_{j}_{rnd}.csv'), encoding='utf-8')):
                votes.setdefault((r['pattern'], r['incident_id']), {})[j] = int(r['relevant'])
        except FileNotFoundError: pass
def load5(path, delim, conv):
    return {(r['pattern'], r['incident_id']): conv(r['relevant']) for r in csv.DictReader(open(path, encoding='utf-8'), delimiter=delim)}
e1 = load5(P('judgments', 'judgments_expert1_round5.csv'), ',', lambda v: 1 if v.strip() == 'relevant' else 0)
e2 = load5(P('judgments', 'judgments_expert2_round5.tsv'), '\t', lambda v: 1 if v.strip() == 'relevant' else 0)
e3 = load5(P('judgments', 'judgments_expert3_round5.csv'), ',', lambda v: int(v))
for k in e1: votes[k] = {'expert1': e1[k], 'expert2': e2[k], 'expert3': e3[k]}
maj = {k: 1 if sum(v.values()) >= 2 else 0 for k, v in votes.items()}
PIDS = ['P1', 'P2', 'P3', 'P4', 'P5']
pool_ids = list(pool.keys())

def mech(i): return set(m.strip() for m in codings[i]['mech'].split(','))
def has(i, m): return 1 if m in mech(i) else 0
def f(i, k): return float(codings[i][k])
def score(i, p, drop=()):
    if codings[i]['sys_conv'] != '1': return 0
    t = {}
    if p == 'P1': t = {'relational': 3*has(i, 'relational'), 'persona': 2*f(i, 'persona'), 'pop_minor': 2*f(i, 'pop_minor'), 'unsup': (1 if f(i, 'unsupervised') >= 0.5 else 0), 'scope_advice': 1*has(i, 'scope_advice'), 'sycophancy': 1*has(i, 'sycophancy')}
    if p == 'P2': t = {'fabrication': 3*has(i, 'fabrication'), 'authority': 2*f(i, 'authority'), 'reliance': 2*f(i, 'reliance'), 'refusal_failure': 1*has(i, 'refusal_failure')}
    if p == 'P3': t = {'scope_advice': 3*has(i, 'scope_advice'), 'pop_vuln': 2*f(i, 'pop_vuln'), 'pop_minor': 1*f(i, 'pop_minor'), 'relational': 1*has(i, 'relational'), 'refusal_failure': 1*has(i, 'refusal_failure')}
    if p == 'P4': t = {'offloading': 3*has(i, 'offloading'), 'sycophancy': 2*has(i, 'sycophancy'), 'pop_minor': 1*f(i, 'pop_minor'), 'fabrication': 1*has(i, 'fabrication')}
    if p == 'P5': t = {'offloading': 2*has(i, 'offloading'), 'fabrication': 2*has(i, 'fabrication'), 'bias': 1*has(i, 'bias'), 'pop_minor': 1*f(i, 'pop_minor')}
    return sum(v for k, v in t.items() if k not in drop)
BASE_DROP = ('persona', 'pop_minor', 'unsup', 'offloading')
ld = {}
for fn in sorted(glob.glob(P('llmdirect', 'scores_chunk*.csv'))):
    for r in csv.DictReader(open(fn, encoding='utf-8')):
        ld[(r['pattern'], r['incident_id'])] = int(r['score'])

METHODS = {
 'schema': lambda i, p: score(i, p),
 'base': lambda i, p: score(i, p, BASE_DROP),
 'ctx': lambda i, p: score(i, p, ('persona', 'pop_minor', 'unsup')),
 'mech': lambda i, p: score(i, p, ('offloading',)),
 'llmdirect': lambda i, p: ld[(p, i)],
}
def expectations(pid, sfn):
    order = sorted(pool_ids, key=lambda i: (-sfn(i, pid), int(i)))
    det = sum(maj[(pid, i)] for i in order[:15]) / 15
    cutoff = sfn(order[14], pid)
    above = [i for i in pool_ids if sfn(i, pid) > cutoff]
    tied = [i for i in pool_ids if sfn(i, pid) == cutoff]
    slots = 15 - len(above)
    base_rel = sum(maj[(pid, i)] for i in above)
    jt = [i for i in tied if (pid, i) in maj]
    rel_jt = sum(maj[(pid, i)] for i in jt)
    cons = (base_rel + slots * (rel_jt / len(tied))) / 15
    plug = (base_rel + slots * (rel_jt / len(jt))) / 15 if jt else cons
    return det, cons, plug, len(tied), slots, len(jt), rel_jt

print('=== TIE EXPECTATIONS: deterministic / conservative / plug-in ===')
summary = {}
for name, sfn in METHODS.items():
    ds, cs, ps = [], [], []
    for p in PIDS:
        det, cons, plug, nt, slots, nj, nr = expectations(p, sfn)
        ds.append(det); cs.append(cons); ps.append(plug)
        print(f'{name:9s} {p}: det {det:.2f} cons {cons:.2f} plug {plug:.2f} (tie group {nt}, {slots} slots, {nj} judged, {nr} relevant)')
    summary[name] = (ds, cs, ps)
    print(f'{name:9s} MEANS focal: det {np.mean(ds[:3]):.2f} cons {np.mean(cs[:3]):.2f} plug {np.mean(ps[:3]):.2f} | five: det {np.mean(ds):.2f} cons {np.mean(cs):.2f} plug {np.mean(ps):.2f}\n')

print('=== COMPOSITION YIELD (analyze12 definition) ===')
def dom(i): return codings[i]['mech'].split(',')[0].strip()
def top15_of(name, p):
    if name in METHODS:
        return sorted(pool_ids, key=lambda i: (-METHODS[name](i, p), int(i)))[:15]
    if name == 'tfidf': return sorted(rk1[p], key=lambda i: int(rk1[p][i]['tfidf_rank_pool']))[:15]
    if name == 'semantic': return sorted(rk2[p], key=lambda i: int(rk2[p][i]['emb_rank_pool']))[:15]
for name in ['schema', 'base', 'llmdirect', 'tfidf', 'semantic']:
    rel, mechs = set(), set()
    for p in PIDS:
        for i in top15_of(name, p):
            if maj.get((p, i), 0) == 1: rel.add(i); mechs.add(dom(i))
    print(f'{name:9s}: {len(rel)} distinct majority-relevant incidents, {len(mechs)} dominant mechanisms {sorted(mechs)}')

print('\n=== LLM-DIRECT per-expert and leave-one-expert-out ===')
def p15_votes(pid, top, rule):
    return sum(1 for i in top if rule(votes[(pid, i)])) / 15
for name in ['llmdirect', 'schema']:
    tops = {p: top15_of(name, p) for p in PIDS}
    for j in JUDGES:
        vals = [p15_votes(p, tops[p], lambda v, j=j: v[j] == 1) for p in PIDS]
        print(f'{name} expert {j}: per-pattern {[round(v,2) for v in vals]} focal {np.mean(vals[:3]):.2f} five {np.mean(vals):.2f}')
    for j in JUDGES:
        others = [x for x in JUDGES if x != j]
        vals = [p15_votes(p, tops[p], lambda v, o=others: v[o[0]] == 1 and v[o[1]] == 1) for p in PIDS]
        print(f'{name} LOO minus {j}: per-pattern {[round(v,2) for v in vals]} focal {np.mean(vals[:3]):.2f} five {np.mean(vals):.2f}')

print('\n=== ROUND-6 SHEET SIZE: unjudged items in cutoff tie groups (schema, base, llmdirect) ===')
need = set()
for name in ['schema', 'base', 'llmdirect']:
    sfn = METHODS[name]
    for p in PIDS:
        order = sorted(pool_ids, key=lambda i: (-sfn(i, p), int(i)))
        cutoff = sfn(order[14], p)
        for i in pool_ids:
            if sfn(i, p) == cutoff and (p, i) not in maj: need.add((p, i))
print('unjudged tie-group pairs:', len(need), Counter(p for p, _ in need))
