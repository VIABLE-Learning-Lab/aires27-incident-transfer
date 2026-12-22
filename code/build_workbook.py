# SPDX-License-Identifier: MIT
"""Build results/expert_judgments_workbook.xlsx: one sheet per judging batch."""
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from pilot import EXPERTS, fleiss_kappa, incidents, judgments, path

BATCHES = [(f'Batch {n}', [r for r in judgments if r['batch'] == str(n)]) for n in range(1, 7)]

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
    'Each row of a batch sheet is one (interaction pattern, incident) pair judged by three expert reviewers, blind to method and rank (batch 3 showed the method name).',
    'Judgment standard: an incident is relevant to a pattern if its failure mechanism could operate within the',
    'pattern and could be exercised by a conversational test of a tutor. Majority = at least two of three experts.',
    'Batch 6 collects the pairs left unjudged at the ranking cutoffs in earlier batches, completing the judgment set (561 pairs in total).',
    '',
]
for i, line in enumerate(readme, start=2):
    summary.cell(row=i, column=1, value=line)
r0 = 9
summary.cell(row=r0, column=1, value='Batch').font = hdr_font
for c, h in enumerate(['Pairs', 'Unanimous', 'Fleiss kappa', 'Notes'], start=2):
    cell = summary.cell(row=r0, column=c, value=h)
    cell.font = hdr_font
    cell.fill = hdr_fill
summary.cell(row=r0, column=1).fill = hdr_fill
notes = {1: 'Union of schema and TF-IDF shortlists (patterns P1-P3)',
         2: 'Delta items from added ranking variants', 3: 'Delta items (semantic baseline)',
         4: 'Pedagogical patterns P4 and P5', 5: 'Mechanism baselines and ablations: remaining shortlist slots',
         6: 'Cutoff tie-group pairs'}
for idx, (name, rows) in enumerate(BATCHES, start=1):
    batch_votes = [[int(r[e]) for e in EXPERTS] for r in rows]
    cells = [name, len(rows), sum(len(set(v)) == 1 for v in batch_votes), round(fleiss_kappa(batch_votes), 2), notes[idx]]
    for c, v in enumerate(cells, start=1):
        summary.cell(row=r0 + idx, column=c, value=v)
summary.cell(row=r0 + 7, column=1, value=f'Total pairs: {len(judgments)}')
for col, w in zip('ABCDE', [10, 8, 12, 13, 60]):
    summary.column_dimensions[col].width = w

TEXT = {'1': 'relevant', '0': 'not relevant'}
for name, rows in BATCHES:
    ws = wb.create_sheet(name)
    headers = ['pattern', 'incident_id', 'incident_title', 'Expert 1', 'Expert 2', 'Expert 3', 'majority']
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = hdr_font
        cell.fill = hdr_fill
    for n, r in enumerate(rows, start=2):
        values = [r['pattern'], int(r['incident_id']), incidents[r['incident_id']]['title'],
                  *(TEXT[r[e]] for e in EXPERTS), TEXT[r['majority']]]
        for c, v in enumerate(values, start=1):
            ws.cell(row=n, column=c, value=v).alignment = wrap
    for col, w in zip('ABCDEFG', [9, 12, 90, 13, 13, 13, 13]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = 'A2'

out = path('results', 'expert_judgments_workbook.xlsx')
wb.save(out)
print('saved', out)
