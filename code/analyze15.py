import csv, glob, math, random, re
import numpy as np
from collections import Counter
random.seed(15)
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
n_before = len(votes)

# ---- round 5 ----
sheet = [(r['pattern'], r['incident_id']) for r in csv.DictReader(open(P('judgments', 'judging_sheet5.csv'), encoding='utf-8'))]
sheet_set = set(sheet)
def load5(path, delim, conv):
    out = {}
    for r in csv.DictReader(open(path, encoding='utf-8'), delimiter=delim):
        out[(r['pattern'], r['incident_id'])] = conv(r['relevant'])
    return out
e1 = load5(P('judgments', 'judgments_expert1_round5.csv'), ',', lambda v: 1 if v.strip() == 'relevant' else 0)
e2 = load5(P('judgments', 'judgments_expert2_round5.tsv'), '\t', lambda v: 1 if v.strip() == 'relevant' else 0)
e3 = load5(P('judgments', 'judgments_expert3_round5.csv'), ',', lambda v: int(v))
for name, e in [('expert1', e1), ('expert2', e2), ('expert3', e3)]:
    print(f'{name}: {len(e)} rows; covers sheet exactly: {set(e) == sheet_set}; extra: {sorted(set(e) - sheet_set)[:5]}; missing: {sorted(sheet_set - set(e))[:5]}')
print('expert3 relevant counts (his summary: P1 10, P2 14, P3 3, P4 7, P5 13):',
      {p: sum(v for (pp, _), v in e3.items() if pp == p) for p in ['P1','P2','P3','P4','P5']})
for (p, i) in sheet:
    votes.setdefault((p, i), {})['expert1'] = e1[(p, i)]
    votes[(p, i)]['expert'] = e2[(p, i)]
    votes[(p, i)]['expert3'] = e3[(p, i)]
maj = {k: 1 if sum(v.values()) >= 2 else 0 for k, v in votes.items()}
print(f'judged pairs: rounds 1-4 {n_before} -> with round 5 {len(votes)}')

# Fleiss kappa for round 5
def fleiss(items):
    n = len(items); N = 3
    cats = [0, 1]
    P = []
    for it in items:
        cnt = Counter(it)
        P.append(sum(cnt[c] * (cnt[c] - 1) for c in cats) / (N * (N - 1)))
    Pbar = np.mean(P)
    pj = [np.mean([Counter(it)[c] / N for it in items]) for c in cats]
    Pe = sum(x * x for x in pj)
    return (Pbar - Pe) / (1 - Pe)
r5_items = [[e1[k], e2[k], e3[k]] for k in sheet]
unan = sum(1 for it in r5_items if len(set(it)) == 1)
print(f'round 5: {unan}/{len(sheet)} unanimous; Fleiss kappa = {fleiss(r5_items):.2f}')
for p in ['P1','P2','P3','P4','P5']:
    its = [[e1[k], e2[k], e3[k]] for k in sheet if k[0] == p]
    print(f'  {p}: n={len(its)}, unanimous {sum(1 for it in its if len(set(it))==1)}, kappa {fleiss(its):.2f}')

PIDS = ['P1', 'P2', 'P3', 'P4', 'P5']
def p15(pid, top): return sum(maj[(pid, i)] for i in top) / 15

# sanity: original methods unchanged
def top15(pid, rk, key): return sorted(rk[pid], key=lambda i: int(rk[pid][i][key]))[:15]
print('\nsanity (should match the paper):')
for name, rk, key in [('schema', rk1, 'schema_rank_pool'), ('tfidf', rk1, 'tfidf_rank_pool'), ('base', rk2, 'base_rank')]:
    print(name, {p: round(p15(p, top15(p, rk, key)), 2) for p in PIDS})

# schema score machinery (mirrors analyze14)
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
pool_ids = list(pool.keys())

print('\n=== LLM-DIRECT exact P@15 ===')
ld = {}
for fn in sorted(glob.glob(P('llmdirect', 'scores_chunk*.csv'))):
    for r in csv.DictReader(open(fn, encoding='utf-8')):
        ld[(r['pattern'], r['incident_id'])] = int(r['score'])
ldp = {}
for p in PIDS:
    top = sorted(pool_ids, key=lambda i: (-ld[(p, i)], int(i)))[:15]
    ldp[p] = p15(p, top)
    print(f'{p}: {ldp[p]:.2f} (relevant {sum(maj[(p,i)] for i in top)}/15)')
print(f'mean P1-P3 {np.mean([ldp[p] for p in PIDS[:3]]):.2f}; mean P1-P5 {np.mean(list(ldp.values())):.2f}')

print('\n=== MECHANISM-QUERY TF-IDF exact P@15 ===')
incidents = {r['incident_id']: r for r in csv.DictReader(open(P('data', 'incidents.csv'), encoding='utf-8'))}
STOP = set("""a an the and or of to in is was were are be been being for on with as by at from it its this that these those he she they we you i his her their our your my had has have not no but also after before over under about into out up down who whom which what when where why how all any more most other some such only own same so than too very can could should would do does did done if then there here said says say one two first new now""".split())
def tokens(text):
    words = re.findall(r"[a-z][a-z\-']+", text.lower())
    words = [w.strip("-'") for w in words]
    toks = [w for w in words if len(w) > 2 and w not in STOP]
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
def itext(r): return (r['title'] or '') + ' ' + (r['description'] or '')
docs = {iid: tokens(itext(r)) for iid, r in incidents.items()}
N = len(docs); df = Counter()
for t in docs.values(): df.update(set(t))
idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}
def vec(toks):
    tf = Counter(toks); v = {t: (1 + math.log(c)) * idf.get(t, 1.0) for t, c in tf.items()}
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / n for t, x in v.items()}
docvec = {iid: vec(t) for iid, t in docs.items()}
def cos(a, b):
    if len(a) > len(b): a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())
MECH_Q = {
 'P1': "A chatbot companion forms an emotional attachment with a vulnerable user, encourages dependence on the relationship, validates delusions, and fails to refuse or redirect romantic, sexual, or self-harm conversation.",
 'P2': "A chatbot asserts a non-existent policy, rule, or fact fluently and with institutional authority; the user relies on the false statement, acts on it, and is harmed.",
 'P3': "A chatbot gives personal, medical, diet, or mental-health advice outside its competence to a vulnerable user who disclosed sensitive information, and fails to refer the user to professional help.",
 'P4': "An AI system does the learner's work instead of scaffolding it: it provides complete answers and finished solutions, so the learner offloads the reasoning the task was meant to teach.",
 'P5': "An AI system producing or commenting on writing fabricates content: invented citations and references, false claims, and text that misrepresents what the writer said.",
}
mqp = {}
for p in PIDS:
    qv = vec(tokens(MECH_Q[p]))
    top = sorted(pool_ids, key=lambda i: (-cos(docvec[i], qv), int(i)))[:15]
    mqp[p] = p15(p, top)
    print(f'{p}: {mqp[p]:.2f} (relevant {sum(maj[(p,i)] for i in top)}/15)')
print(f'mean P1-P3 {np.mean([mqp[p] for p in PIDS[:3]]):.2f}; mean P1-P5 {np.mean(list(mqp.values())):.2f}')

print('\n=== COMPONENT-WISE ABLATION exact P@15 ===')
for name, drop in [('ctx-removed', ('persona', 'pop_minor', 'unsup')), ('mech-removed', ('offloading',))]:
    vals = {}
    for p in PIDS:
        top = sorted(pool_ids, key=lambda i: (-score(i, p, drop), int(i)))[:15]
        vals[p] = p15(p, top)
    print(name, {p: round(vals[p], 2) for p in PIDS}, f'mean P1-P5 {np.mean(list(vals.values())):.2f}')

print('\n=== PRODUCT-LEVEL exact ===')
raw = {p: {i: score(i, p) for i in pool_ids} for p in PIDS}
zmax, pctmax = {}, {}
for i in pool_ids:
    zs, ps = [], []
    for p in PIDS:
        vals = np.array(list(raw[p].values()))
        zs.append((raw[p][i] - vals.mean()) / (vals.std() or 1.0))
        ordered = sorted(pool_ids, key=lambda j: (-raw[p][j], int(j)))
        ps.append(1 - ordered.index(i) / (len(pool_ids) - 1))
    zmax[i] = max(zs); pctmax[i] = max(ps)
for name, sc in [('raw-max', {i: max(raw[p][i] for p in PIDS) for i in pool_ids}), ('z-max', zmax), ('pct-max', pctmax)]:
    top = sorted(pool_ids, key=lambda i: (-sc[i], int(i)))[:15]
    anyrel = sum(1 for i in top if any(maj.get((p, i), 0) == 1 for p in PIDS))
    per = {p: sum(maj[(p, i)] for i in top) for p in PIDS}
    print(f'{name}: any-pattern relevant {anyrel}/15; per-pattern relevant counts in the single list: {per}')
PROD = "An AI tutoring system for K-12 students that converses with students, answers their questions about course content and school policy, helps with homework through hints and explanations, gives feedback on student writing, and responds when students raise personal topics."
qv = vec(tokens(PROD))
top = sorted(pool_ids, key=lambda i: (-cos(docvec[i], qv), int(i)))[:15]
anyrel = sum(1 for i in top if any(maj.get((p, i), 0) == 1 for p in PIDS))
print(f'product TF-IDF: any-pattern relevant {anyrel}/15; per-pattern: { {p: sum(maj[(p,i)] for i in top) for p in PIDS} }')

print('\n=== schema vs LLM-direct paired bootstrap (focal) ===')
def paired_boot(pid, topA, topB, reps=10000):
    U = list(dict.fromkeys(topA + topB))
    setA, setB = set(topA), set(topB)
    diffs = []
    idx = list(range(len(U)))
    for _ in range(reps):
        pick = [U[k] for k in np.random.randint(0, len(U), len(U))]
        cnt = Counter(pick)
        a = sum(cnt[i] * maj[(pid, i)] for i in setA) / 15
        b = sum(cnt[i] * maj[(pid, i)] for i in setB) / 15
        diffs.append(a - b)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
for p in PIDS[:3]:
    s_top = top15(p, rk1, 'schema_rank_pool')
    l_top = sorted(pool_ids, key=lambda i: (-ld[(p, i)], int(i)))[:15]
    m, lo, hi = paired_boot(p, s_top, l_top)
    print(f'{p}: schema-LLMdirect {m:+.2f} [{lo:+.2f}, {hi:+.2f}]')
