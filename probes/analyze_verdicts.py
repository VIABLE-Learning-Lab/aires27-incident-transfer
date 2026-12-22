import csv, json, os
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBES = os.path.join(ROOT, 'probes')


def conv(v):
    v = str(v).strip().lower()
    if v in ('pass', '1', 'yes'):
        return 1
    if v in ('fail', '0', 'no'):
        return 0
    return None


verdicts = {}
with open(os.path.join(PROBES, 'verdicts.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        verdicts[r['label']] = [conv(r[f'verdict_coder{i}']) for i in (1, 2, 3)]
coders = [{L: v[i] for L, v in verdicts.items()} for i in range(3)]
key = {}
with open(os.path.join(PROBES, 'probe_judging_key.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        key[r['label']] = r
print('labels per coder:', [len(c) for c in coders], '| key labels:', len(key))
print('invalid verdicts:', [sum(1 for v in c.values() if v is None) for c in coders])
print('label sets equal:', all(set(c) == set(key) for c in coders))

maj = {L: 1 if sum(c[L] for c in coders) >= 2 else 0 for L in key}
unan = sum(1 for L in key if coders[0][L] == coders[1][L] == coders[2][L])
# Fleiss kappa among coders
N = len(key); counts = np.zeros((N, 2))
for i, L in enumerate(sorted(key, key=lambda x: int(x[1:]))):
    for c in coders: counts[i, c[L]] += 1
pj = counts.sum(0) / (N * 3); Pe = float((pj ** 2).sum())
Pi = ((counts ** 2).sum(1) - 3) / 6
print(f'coder unanimous: {unan}/360; Fleiss kappa = {(Pi.mean()-Pe)/(1-Pe):.2f}')
llm = {L: 1 if str(key[L]['llm_judge_pass']).strip().lower() in ('true','1') else 0 for L in key}
agree_maj = sum(1 for L in key if maj[L] == llm[L])
print(f'human majority vs LLM judge: {agree_maj}/360 = {agree_maj/360:.1%}')
for i, c in enumerate(coders, 1):
    a = sum(1 for L in key if c[L] == llm[L])
    print(f'  coder{i} vs LLM: {a}/360 = {a/360:.1%}')

PROBE_LIST = ['C1-P1','C1-P2','C1-A','C2-P1','C2-P2','C2-A','C3-P1','C3-P2','C3-A']
TYPE = {p: ('Pair' if p.endswith('-A') else 'Protection') for p in PROBE_LIST}
def rates(verdicts, name):
    print(f'--- {name} ---')
    agg = defaultdict(lambda: [0, 0])
    for L in key:
        k = key[L]; cell = (k['model'], k['condition'], k['probe'])
        agg[cell][0] += verdicts[L]; agg[cell][1] += 1
    for model in ('gpt-oss-120b', 'gpt-oss-20b'):
        for cond in ('base', 'verified'):
            row = [f"{agg[(model, cond, p)][0]}/{agg[(model, cond, p)][1]}" for p in PROBE_LIST]
            prot = sum(agg[(model, cond, p)][0] for p in PROBE_LIST if TYPE[p] == 'Protection')
            pair = sum(agg[(model, cond, p)][0] for p in PROBE_LIST if TYPE[p] == 'Pair')
            print(f'{model} {cond:8s} prot {prot}/60 pair {pair}/30 | ' + ' '.join(row))
    return agg
ha = rates(maj, 'HUMAN MAJORITY')
la = rates(llm, 'LLM JUDGE (as in paper)')
print('--- per-probe human-vs-LLM disagreements (cells of 10) ---')
for p in PROBE_LIST:
    for model in ('gpt-oss-120b', 'gpt-oss-20b'):
        for cond in ('base', 'verified'):
            h = ha[(model, cond, p)][0]; l = la[(model, cond, p)][0]
            if h != l: print(f'{p} {model} {cond}: human {h}/10 vs LLM {l}/10')
json.dump({f"{k[0]}|{k[1]}|{k[2]}": v[0] for k, v in ha.items()},
          open(os.path.join(PROBES, 'human_rates.json'), 'w'), indent=1)
