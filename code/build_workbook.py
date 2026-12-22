"""Build the expert-judgments workbook: one sheet per judging round."""
import csv
import os
from collections import defaultdict

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def P(*parts):
    return os.path.join(ROOT, *parts)
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

titles = {}
for r in csv.DictReader(open(P('data', 'incidents.csv'), encoding='utf-8')):
    titles[r['incident_id']] = r['title']

def sheet_pairs(fn):
    with open(fn, encoding='utf-8') as f:
        return [(r.get('label', ''), r['pattern'], r['incident_id']) for r in csv.DictReader(f)]

def votes_from(files):
    """files: list of (path, delimiter, converter). Returns {(pattern, iid): vote}."""
    out = {}
    for path, delim, conv in files:
        try:
            with open(path, encoding='utf-8') as f:
                for r in csv.DictReader(f, delimiter=delim):
                    out[(r['pattern'], r['incident_id'])] = conv(r['relevant'])
        except FileNotFoundError:
            pass
    return out

REL = lambda v: 1 if str(v).strip() == 'relevant' else 0
NUM = lambda v: int(v)
J = ['expert1', 'expert2', 'expert3']
v_r1 = [votes_from([(P('judgments', f'judgments_{j}_round1.csv'), ',', NUM)]) for j in J]
v_r23 = [votes_from([(P('judgments', f'judgments_{j}_rounds2-3.csv'), ',', NUM)]) for j in J]
v_r4 = [votes_from([(P('judgments', f'judgments_{j}_round4.csv'), ',', NUM)]) for j in J]
v_r5 = [votes_from([(P('judgments', 'judgments_expert1_round5.csv'), ',', REL)]),
        votes_from([(P('judgments', 'judgments_expert2_round5.tsv'), '\t', REL)]),
        votes_from([(P('judgments', 'judgments_expert3_round5.csv'), ',', NUM)])]
v_r6 = [votes_from([(P('judgments', 'judgments_expert1_round6.csv'), ',', REL)]),
        votes_from([(P('judgments', 'judgments_expert2_round6.tsv'), '\t', REL)]),
        votes_from([(P('judgments', 'judgments_expert3_round6.csv'), ',', NUM)])]

ROUNDS = [
    ('Round 1', sheet_pairs(P('judgments', 'judging_sheet.csv')), v_r1),
    ('Round 2', sheet_pairs(P('judgments', 'judging_sheet2.csv')), v_r23),
    ('Round 3', sheet_pairs(P('judgments', 'judging_sheet3.csv')), v_r23),
    ('Round 4', sheet_pairs(P('judgments', 'judging_sheet45.csv')), v_r4),
    ('Round 5', sheet_pairs(P('judgments', 'judging_sheet5.csv')), v_r5),
    ('Round 6', sheet_pairs(P('judgments', 'judging_sheet6.csv')), v_r6),
]

def fleiss(rows):
    """rows: list of vote-lists (may contain None). Fleiss' kappa over complete rows."""
    import numpy as np
    complete = [v for v in rows if all(x is not None for x in v)]
    if len(complete) < 2:
        return None, 0
    n = len(complete[0])
    cats = [0, 1]
    N = len(complete)
    counts = np.zeros((N, 2))
    for i, v in enumerate(complete):
        for x in v:
            counts[i, x] += 1
    pj = counts.sum(axis=0) / (N * n)
    Pe = float((pj ** 2).sum())
    Pi = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    return (float(Pi.mean()) - Pe) / (1 - Pe), N

wb = Workbook()
hdr_font = Font(bold=True, color='FFFFFF')
hdr_fill = PatternFill('solid', fgColor='4472C4')
wrap = Alignment(wrap_text=True, vertical='top')

summary = wb.active
summary.title = 'README'
summary['A1'] = 'Expert relevance judgments for the AIRES 2027 incident-transfer pilot'
summary['A1'].font = Font(bold=True, size=13)
readme = [
    '',
    'Each row of a round sheet is one (interaction pattern, incident) pair judged blind by three expert reviewers.',
    'Judgment standard: an incident is relevant to a pattern if its failure mechanism could operate within the',
    'pattern and could be exercised by a conversational test of a tutor. Majority = at least two of three experts.',
    'Round 6 collects the pairs left unjudged at the ranking cutoffs in earlier rounds, completing the judgment set (561 pairs in total).',
    '',
]
for i, line in enumerate(readme, start=2):
    summary.cell(row=i, column=1, value=line)
r0 = 9
summary.cell(row=r0, column=1, value='Round').font = hdr_font
for c, h in enumerate(['Pairs', 'Unanimous', 'Fleiss kappa', 'Notes'], start=2):
    cell = summary.cell(row=r0, column=c, value=h)
    cell.font = hdr_font
    cell.fill = hdr_fill
summary.cell(row=r0, column=1).fill = hdr_fill
notes = {1: 'Union of schema and TF-IDF shortlists (patterns P1-P3)',
         2: 'Delta items from added ranking variants', 3: 'Delta items (semantic baseline)',
         4: 'Pedagogical patterns P4 and P5', 5: 'All remaining shortlist slots of all methods',
         6: 'Cutoff tie-group pairs'}
stats = {}
for idx, (name, pairs, vsets) in enumerate(ROUNDS, start=1):
    rows = []
    for label, p, iid in pairs:
        rows.append([vsets[k].get((p, iid)) for k in range(3)])
    k, _ = fleiss(rows)
    unan = sum(1 for v in rows if v[0] is not None and v[0] == v[1] == v[2])
    stats[name] = (len(pairs), unan, k)
    summary.cell(row=r0 + idx, column=1, value=name)
    summary.cell(row=r0 + idx, column=2, value=len(pairs))
    summary.cell(row=r0 + idx, column=3, value=unan)
    summary.cell(row=r0 + idx, column=4, value=round(k, 2) if k is not None else 'pending')
    summary.cell(row=r0 + idx, column=5, value=notes[idx])
summary.cell(row=r0 + 7, column=1, value='Total pairs (rounds 1-6): 561')
for col, w in zip('ABCDE', [10, 8, 12, 13, 60]):
    summary.column_dimensions[col].width = w

for name, pairs, vsets in ROUNDS:
    ws = wb.create_sheet(name)
    headers = ['label', 'pattern', 'incident_id', 'incident_title', 'Expert 1', 'Expert 2', 'Expert 3', 'majority']
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = hdr_font
        cell.fill = hdr_fill
    txt = {1: 'relevant', 0: 'not relevant', None: ''}
    for r, (label, p, iid) in enumerate(pairs, start=2):
        votes = [vsets[k].get((p, iid)) for k in range(3)]
        if all(v is not None for v in votes):
            maj = 1 if sum(votes) >= 2 else 0
        elif votes[1] is not None and votes[1] == votes[2]:
            maj = votes[1]
        else:
            maj = None
        vals = [label, p, int(iid), titles.get(iid, ''), txt[votes[0]], txt[votes[1]], txt[votes[2]],
                txt[maj] if maj is not None else 'pending']
        for c, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=c, value=v)
            if c == 4:
                cell.alignment = wrap
    for col, w in zip('ABCDEFGH', [8, 9, 12, 90, 13, 13, 13, 13]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = 'A2'

out = P('expert_judgments_workbook.xlsx')
wb.save(out)
print('saved', out)
for k, v in stats.items():
    print(k, v)
