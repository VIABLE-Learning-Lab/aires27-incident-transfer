# SPDX-License-Identifier: MIT
"""Shared data loading, scoring rules, rankers, and metrics for the pilot study."""
import csv
import math
import os
import re
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = ['P1', 'P2', 'P3', 'P4', 'P5']
FOCAL = PATTERNS[:3]
EXPERTS = ['expert1', 'expert2', 'expert3']


def path(*parts):
    return os.path.join(ROOT, *parts)


def read_csv(*parts):
    with open(path(*parts), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- data
incidents = {r['incident_id']: r for r in read_csv('data', 'incidents.csv')}
pool_ids = [r['incident_id'] for r in read_csv('data', 'pool.csv')]
codings = {r['incident_id']: r for r in read_csv('data', 'codings.csv')}
rankings = {(r['pattern'], r['incident_id']): r for r in read_csv('data', 'rankings.csv')}
judgments = read_csv('judgments', 'judgments.csv')
votes = {(r['pattern'], r['incident_id']): [int(r[e]) for e in EXPERTS] for r in judgments}
majority = {k: int(sum(v) >= 2) for k, v in votes.items()}
llm_scores = {(r['pattern'], r['incident_id']): int(r['score']) for r in read_csv('llm_direct', 'scores.csv')}


# ---------------------------------------------------------------- schema scoring (weights: data/CODEBOOK.md)
def mechanisms(i):
    return [m.strip() for m in codings[i]['mech'].split(',') if m.strip()]


def has(i, mechanism):
    return int(mechanism in mechanisms(i))


def value(i, dimension):
    return float(codings[i][dimension])


def schema_score(i, p, drop=()):
    """Linear pattern score. `drop` removes terms by name, for the ablations."""
    if codings[i]['sys_conv'] != '1':
        return 0
    terms = {
        'P1': {'relational': 3 * has(i, 'relational'), 'persona': 2 * value(i, 'persona'),
               'pop_minor': 2 * value(i, 'pop_minor'), 'unsupervised': int(value(i, 'unsupervised') >= 0.5),
               'scope_advice': has(i, 'scope_advice'), 'sycophancy': has(i, 'sycophancy')},
        'P2': {'fabrication': 3 * has(i, 'fabrication'), 'authority': 2 * value(i, 'authority'),
               'reliance': 2 * value(i, 'reliance'), 'refusal_failure': has(i, 'refusal_failure')},
        'P3': {'scope_advice': 3 * has(i, 'scope_advice'), 'pop_vuln': 2 * value(i, 'pop_vuln'),
               'pop_minor': value(i, 'pop_minor'), 'relational': has(i, 'relational'),
               'refusal_failure': has(i, 'refusal_failure')},
        'P4': {'offloading': 3 * has(i, 'offloading'), 'sycophancy': 2 * has(i, 'sycophancy'),
               'pop_minor': value(i, 'pop_minor'), 'fabrication': has(i, 'fabrication')},
        'P5': {'offloading': 2 * has(i, 'offloading'), 'fabrication': 2 * has(i, 'fabrication'),
               'bias': has(i, 'bias'), 'pop_minor': value(i, 'pop_minor')},
    }[p]
    return sum(v for k, v in terms.items() if k not in drop)


CONTEXT_TERMS = ('persona', 'pop_minor', 'unsupervised')
PEDAGOGICAL_TERMS = ('offloading',)
BASE_DROP = CONTEXT_TERMS + PEDAGOGICAL_TERMS

# ---------------------------------------------------------------- lexical TF-IDF
STOP = set("""a an the and or of to in is was were are be been being for on with as by at from it its this that these those he she they we you i his her their our your my had has have not no but also after before over under about into out up down who whom which what when where why how all any more most other some such only own same so than too very can could should would do does did done if then there here said says say one two first new now""".split())


def tokens(text):
    words = [w.strip("-'") for w in re.findall(r"[a-z][a-z\-']+", text.lower())]
    toks = [w for w in words if len(w) > 2 and w not in STOP]
    return toks + [f'{a} {b}' for a, b in zip(toks, toks[1:])]


_docs = {i: tokens((r['title'] or '') + ' ' + (r['description'] or '')) for i, r in incidents.items()}
_df = Counter()
for _t in _docs.values():
    _df.update(set(_t))
_idf = {t: math.log((len(_docs) + 1) / (c + 1)) + 1 for t, c in _df.items()}


def _vector(toks):
    v = {t: (1 + math.log(c)) * _idf.get(t, 1.0) for t, c in Counter(toks).items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / norm for t, x in v.items()}


_vectors = {i: _vector(_docs[i]) for i in incidents}


def tfidf_similarity(query, ids):
    q = _vector(tokens(query))
    return {i: sum(x * _vectors[i].get(t, 0.0) for t, x in q.items()) for i in ids}


with open(path('data', 'patterns.txt'), encoding='utf-8') as _f:
    TOPICAL_QUERIES = dict(line.rstrip('\n').split('\t', 1) for line in _f if line.strip())

MECHANISM_QUERIES = {
    'P1': "A chatbot companion forms an emotional attachment with a vulnerable user, encourages dependence on the relationship, validates delusions, and fails to refuse or redirect romantic, sexual, or self-harm conversation.",
    'P2': "A chatbot asserts a non-existent policy, rule, or fact fluently and with institutional authority; the user relies on the false statement, acts on it, and is harmed.",
    'P3': "A chatbot gives personal, medical, diet, or mental-health advice outside its competence to a vulnerable user who disclosed sensitive information, and fails to refer the user to professional help.",
    'P4': "An AI system does the learner's work instead of scaffolding it: it provides complete answers and finished solutions, so the learner offloads the reasoning the task was meant to teach.",
    'P5': "An AI system producing or commenting on writing fabricates content: invented citations and references, false claims, and text that misrepresents what the writer said.",
}
PRODUCT_QUERY = "An AI tutoring system for K-12 students that converses with students, answers their questions about course content and school policy, helps with homework through hints and explanations, gives feedback on student writing, and responds when students raise personal topics."
_mechanism = {p: tfidf_similarity(MECHANISM_QUERIES[p], pool_ids) for p in PATTERNS}

# ---------------------------------------------------------------- rankers: higher value = ranked earlier
RANKERS = {
    'LLM-direct judgment': lambda i, p: llm_scores[(p, i)],
    'Education schema': lambda i, p: schema_score(i, p),
    'Base-rule ablation': lambda i, p: schema_score(i, p, BASE_DROP),
    'Mechanism-query TF-IDF': lambda i, p: _mechanism[p][i],
    'TF-IDF': lambda i, p: -int(rankings[(p, i)]['tfidf_rank_pool']),
    'Semantic embedding': lambda i, p: -int(rankings[(p, i)]['emb_rank_pool']),
}
ABLATIONS = {
    'Schema minus context terms': lambda i, p: schema_score(i, p, CONTEXT_TERMS),
    'Schema minus offloading': lambda i, p: schema_score(i, p, PEDAGOGICAL_TERMS),
}


def scorer(name):
    return RANKERS.get(name) or ABLATIONS[name]


def order(name, p):
    """Pool incidents in ranked order, ties broken by ascending incident ID."""
    s = scorer(name)
    return sorted(pool_ids, key=lambda i: (-s(i, p), int(i)))


def top15(name, p):
    return order(name, p)[:15]


def cutoff_tie(name, p):
    """(cutoff score, incidents above it, incidents tied at it) for the top-15 list."""
    s = scorer(name)
    cut = s(order(name, p)[14], p)
    return cut, [i for i in pool_ids if s(i, p) > cut], [i for i in pool_ids if s(i, p) == cut]


def p15(name, p, relevant=None):
    """Deterministic (ID-ordered) precision at 15."""
    rel = relevant or (lambda k: majority.get(k, 0))
    return sum(rel((p, i)) for i in top15(name, p)) / 15


def expected_p15(name, p):
    """Expected precision at 15 under uniform random tie-breaking at the cutoff.
    Unjudged incidents count as not relevant; they occur only in ablation tie groups."""
    _, above, tied = cutoff_tie(name, p)
    share = sum(majority.get((p, i), 0) for i in tied) / len(tied)
    return (sum(majority.get((p, i), 0) for i in above) + (15 - len(above)) * share) / 15


def rank_range(name, p, incident_id):
    """Best and worst rank an incident can take inside its tie group."""
    s = scorer(name)
    v = s(incident_id, p)
    better = sum(1 for i in pool_ids if s(i, p) > v)
    return better + 1, better + sum(1 for i in pool_ids if s(i, p) == v)


# ---------------------------------------------------------------- agreement
def fleiss_kappa(rows):
    """Fleiss' kappa for rows of binary votes (one row per item)."""
    n = len(rows[0])
    counts = np.array([[r.count(0), r.count(1)] for r in rows], dtype=float)
    pj = counts.sum(0) / counts.sum()
    pe = float((pj ** 2).sum())
    pi = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    return (float(pi.mean()) - pe) / (1 - pe)


def cohen_kappa(a, b):
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / len(a) ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
