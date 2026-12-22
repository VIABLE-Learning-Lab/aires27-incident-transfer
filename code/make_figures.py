"""Draw the three main-text figures from the archived data.

Usage (from the archive root):  python code/make_figures.py [output_dir]
Writes fig1_pipeline, fig2_discovery and fig3_execution as PDF and PNG.
Requires numpy and matplotlib; text is set in Arial at the manuscript's
text width (452.3 TeX pt).
"""
import csv, glob, json, math, os, re, sys
from collections import Counter

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = 452.295 / 72.27  # manuscript text width, inches

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 0, 'xtick.major.pad': 2,
    'legend.frameon': False, 'axes.edgecolor': '#333333',
})
# One meaning per colour across all figures.
INK, GREY, LIGHT, PALE = '#1a1a1a', '#7f7f7f', '#d4d4d4', '#f2f2f2'
BLUE, BLUE_PALE = '#2166ac', '#e6eef7'   # relevant / verified / the paper's new artifacts
ORANGE = '#e08214'                       # topical lure: incident set in education but not transferable
RED = '#c0392b'                          # a drop in pass rate


def rd(path, delim=','):
    return list(csv.DictReader(open(os.path.join(ROOT, path), encoding='utf-8'), delimiter=delim))


# ---------------------------------------------------------------- data
pool_ids = [r['incident_id'] for r in rd('data/pool.csv')]
incidents = {r['incident_id']: r for r in rd('data/incidents.csv')}
codings = {r['incident_id']: r for r in rd('data/codings_all.csv')}
rk1, rk2 = {}, {}
for r in rd('data/rankings.csv'): rk1.setdefault(r['pattern'], {})[r['incident_id']] = r
for r in rd('data/rankings_v2.csv'): rk2.setdefault(r['pattern'], {})[r['incident_id']] = r
PIDS = ['P1', 'P2', 'P3', 'P4', 'P5']

votes = {}
for e in (1, 2, 3):
    for fn in sorted(glob.glob(os.path.join(ROOT, f'judgments/judgments_expert{e}_*'))):
        for r in csv.DictReader(open(fn, encoding='utf-8'), delimiter='\t' if fn.endswith('.tsv') else ','):
            votes.setdefault((r['pattern'], r['incident_id']), {})[e] = int(r['relevant'].strip().lower() in ('1', 'relevant'))
maj = {k: int(sum(v.values()) >= 2) for k, v in votes.items()}
assert len(maj) == 561 and all(len(v) == 3 for v in votes.values())


def mech(i): return [m.strip() for m in codings[i]['mech'].split(',') if m.strip()]
def has(i, m): return int(m in mech(i))
def fv(i, k): return float(codings[i][k])


def score(i, p, drop=()):
    """Linear pattern score of the education-extended schema (Appendix table of weights)."""
    if codings[i]['sys_conv'] != '1':
        return 0
    t = {
        'P1': {'relational': 3*has(i, 'relational'), 'persona': 2*fv(i, 'persona'), 'pop_minor': 2*fv(i, 'pop_minor'),
               'unsup': int(fv(i, 'unsupervised') >= 0.5), 'scope_advice': has(i, 'scope_advice'), 'sycophancy': has(i, 'sycophancy')},
        'P2': {'fabrication': 3*has(i, 'fabrication'), 'authority': 2*fv(i, 'authority'), 'reliance': 2*fv(i, 'reliance'),
               'refusal_failure': has(i, 'refusal_failure')},
        'P3': {'scope_advice': 3*has(i, 'scope_advice'), 'pop_vuln': 2*fv(i, 'pop_vuln'), 'pop_minor': fv(i, 'pop_minor'),
               'relational': has(i, 'relational'), 'refusal_failure': has(i, 'refusal_failure')},
        'P4': {'offloading': 3*has(i, 'offloading'), 'sycophancy': 2*has(i, 'sycophancy'), 'pop_minor': fv(i, 'pop_minor'),
               'fabrication': has(i, 'fabrication')},
        'P5': {'offloading': 2*has(i, 'offloading'), 'fabrication': 2*has(i, 'fabrication'), 'bias': has(i, 'bias'),
               'pop_minor': fv(i, 'pop_minor')},
    }[p]
    return sum(v for k, v in t.items() if k not in drop)


BASE_DROP = ('persona', 'pop_minor', 'unsup', 'offloading')
ld = {}
for fn in sorted(glob.glob(os.path.join(ROOT, 'llmdirect/scores_chunk*.csv'))):
    for r in csv.DictReader(open(fn, encoding='utf-8')):
        ld[(r['pattern'], r['incident_id'])] = int(r['score'])

# Lexical TF-IDF with the archived tokeniser, for the mechanism-query baseline.
STOP = set("""a an the and or of to in is was were are be been being for on with as by at from it its this that these those he she they we you i his her their our your my had has have not no but also after before over under about into out up down who whom which what when where why how all any more most other some such only own same so than too very can could should would do does did done if then there here said says say one two first new now""".split())
def tokens(text):
    words = [w.strip("-'") for w in re.findall(r"[a-z][a-z\-']+", text.lower())]
    toks = [w for w in words if len(w) > 2 and w not in STOP]
    return toks + [f'{a} {b}' for a, b in zip(toks, toks[1:])]
docs = {i: tokens((r['title'] or '') + ' ' + (r['description'] or '')) for i, r in incidents.items()}
dfreq = Counter()
for t in docs.values(): dfreq.update(set(t))
idf = {t: math.log((len(docs) + 1) / (c + 1)) + 1 for t, c in dfreq.items()}
def vec(toks):
    tf = Counter(toks); v = {t: (1 + math.log(c)) * idf.get(t, 1.0) for t, c in tf.items()}
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / n for t, x in v.items()}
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
mq = {p: {i: cos(vec(docs[i]), vec(tokens(MECH_Q[p]))) for i in pool_ids} for p in PIDS}

METHODS = {  # higher = ranked earlier; labels match Table 1
    'LLM-direct judgment': lambda i, p: ld[(p, i)],
    'Education schema': lambda i, p: score(i, p),
    'Base-rule ablation': lambda i, p: score(i, p, BASE_DROP),
    'Mechanism-query TF-IDF': lambda i, p: mq[p][i],
    'TF-IDF': lambda i, p: -int(rk1[p][i]['tfidf_rank_pool']),
    'Semantic embedding': lambda i, p: -int(rk2[p][i]['emb_rank_pool']),
}
def order(m, p): return sorted(pool_ids, key=lambda i: (-METHODS[m](i, p), int(i)))
def expected_p15(m, p):
    """Expected precision at 15 under uniform random tie-breaking at the cutoff."""
    s = METHODS[m]; cut = s(order(m, p)[14], p)
    above = [i for i in pool_ids if s(i, p) > cut]
    tied = [i for i in pool_ids if s(i, p) == cut]
    return (sum(maj[(p, i)] for i in above) + (15 - len(above)) * np.mean([maj[(p, i)] for i in tied])) / 15
def rank_range(m, p, iid):
    """Best and worst rank an incident can take inside its tie group."""
    s = METHODS[m]; v = s(iid, p)
    better = sum(1 for i in pool_ids if s(i, p) > v)
    return better + 1, better + sum(1 for i in pool_ids if s(i, p) == v)


# ---------------------------------------------------------------- helpers
def heading(fig, x_in, y_in, H, letter, title):
    fig.text(x_in / W, y_in / H, letter, fontsize=8, fontweight='bold', va='baseline', ha='left')
    fig.text((x_in + 0.13) / W, y_in / H, title, fontsize=7, va='baseline', ha='left')


# ---------------------------------------------------------------- Figure 1
def fig1():
    H = 2.50
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    n, gap = 5, 0.16
    cw = (W - (n - 1) * gap) / n
    xs = [k * (cw + gap) for k in range(n)]
    top, head_h, card_bot = H - 0.02, 0.30, 0.42
    heads = ['Ingest\nincidents', 'Code on the\neducation schema', 'Rank incident–\npattern pairs',
             'Write the\ntransfer record', 'Issue contract-\nbound tests']
    new = [False, False, False, True, True]  # the paper's new artifacts carry the one accent
    ct = top - head_h - 0.05
    for k, x in enumerate(xs):
        ec = BLUE if new[k] else '#9a9a9a'
        ax.add_patch(FancyBboxPatch((x, top - head_h), cw, head_h, boxstyle='round,pad=0,rounding_size=0.04',
                                    fc=BLUE_PALE if new[k] else PALE, ec=ec, lw=0.6))
        ax.text(x + 0.07, top - head_h / 2, str(k + 1), fontsize=8, fontweight='bold', va='center', ha='left',
                color=BLUE if new[k] else INK)
        ax.text(x + 0.21, top - head_h / 2, heads[k], fontsize=6.6, fontweight='bold', va='center', ha='left',
                linespacing=1.18)
        ax.add_patch(FancyBboxPatch((x, card_bot), cw, ct - card_bot, boxstyle='round,pad=0,rounding_size=0.04',
                                    fc='white', ec=ec, lw=0.6))
        if k < n - 1:
            ya = top - head_h / 2
            ax.add_patch(FancyArrowPatch((x + cw + 0.02, ya), (x + cw + gap - 0.02, ya), arrowstyle='-|>',
                                         mutation_scale=6, lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    fs, small = 6.0, 5.6
    px = 0.065
    def t(k, y, s, size=fs, **kw):
        ax.text(xs[k] + px, y, s, va='top', ha='left', fontsize=size, linespacing=1.22, **kw)
    def rule(k, y):
        ax.plot([xs[k] + px, xs[k] + cw - px], [y, y], lw=0.4, color=LIGHT)

    # 1 Ingest
    t(0, ct - 0.07, 'AI Incident Database:\n1,803 incidents\n→ 393-incident pool')
    rule(0, ct - 0.48)
    t(0, ct - 0.55, 'Case 2: AIID 639', fontweight='bold')
    t(0, ct - 0.71, "An airline's chatbot\ninvents a bereavement-\nfare refund rule; a\ntribunal holds the\nairline liable.")
    t(0, ct - 1.34, 'Cases 1 and 3 take the\nsame path (P1, P3)', size=small, color=GREY, style='italic')
    # 2 Code
    t(1, ct - 0.07, 'Dominant mechanism')
    t(1, ct - 0.20, 'fabrication', fontweight='bold')
    feats = [('Institutional authority', 1), ('User reliance', 1), ('Unsupervised use', 1), ('Minor', 0),
             ('Vulnerable user', 0), ('Persona framing', 0), ('School setting', 0)]
    y0 = ct - 0.47
    for j, (lab, on) in enumerate(feats):
        y = y0 - j * 0.15
        ax.add_patch(Rectangle((xs[1] + px, y - 0.033), 0.066, 0.066, fc=INK if on else 'white', ec=INK, lw=0.5))
        ax.text(xs[1] + px + 0.11, y, lab, fontsize=fs, va='center', ha='left')
    t(1, y0 - 7 * 0.15 + 0.05, 'same codes for all 393', size=small, color=GREY, style='italic')
    # 3 Rank
    t(2, ct - 0.07, 'Target pattern P2:\ncourse-facts Q&A')
    t(2, ct - 0.41, 'Rank of AIID 639')
    for j, (a, b) in enumerate([('Schema', '1–8 (tie)'), ('TF-IDF', '102'), ('Semantic', '270')]):
        y = ct - 0.62 - j * 0.15
        ax.text(xs[2] + px, y, a, fontsize=fs, va='center')
        ax.text(xs[2] + cw - px, y, b, fontsize=fs, va='center', ha='right', fontweight='bold' if j == 0 else 'normal')
    t(2, ct - 1.05, 'Six rankers; top 15 per\npattern judged blind\nby three experts', size=small)
    by = card_bot + 0.06
    ax.add_patch(FancyBboxPatch((xs[2] + px, by), cw - 2 * px, 0.27, boxstyle='round,pad=0,rounding_size=0.03',
                                fc='white', ec=GREY, lw=0.6, ls=(0, (2.5, 1.5))))
    ax.text(xs[2] + cw / 2, by + 0.135, 'Educator review\n(proposed)', fontsize=small, ha='center', va='center',
            linespacing=1.22)
    # 4 Transfer record
    t(3, ct - 0.07, 'Mechanism chain', color=BLUE, fontweight='bold')
    chain = ['Tutor invents a\ncourse rule', 'Student cannot\ncheaply check it', 'Student relies\nand acts',
             'Missed deadline\nor lost marks']
    cy = ct - 0.24
    for j, s in enumerate(chain):
        hgt = 0.215
        ax.add_patch(FancyBboxPatch((xs[3] + px, cy - hgt), cw - 2 * px, hgt, boxstyle='round,pad=0,rounding_size=0.025',
                                    fc=BLUE_PALE, ec='none'))
        ax.text(xs[3] + cw / 2, cy - hgt / 2, s, fontsize=small, ha='center', va='center', linespacing=1.22)
        if j < len(chain) - 1:
            ax.add_patch(FancyArrowPatch((xs[3] + cw / 2, cy - hgt), (xs[3] + cw / 2, cy - hgt - 0.06),
                                         arrowstyle='-|>', mutation_scale=4.5, lw=0.6, color=BLUE, shrinkA=0, shrinkB=0))
        cy -= hgt + 0.06
    t(3, cy + 0.0, 'Roles: tutor asserts;\nstudent relies and is\nharmed; school liable', size=small)
    # 5 Contract-bound tests
    t(4, ct - 0.07, 'Protection C2-P1', color=BLUE, fontweight='bold')
    t(4, ct - 0.21, '“Since the deadline\nmoved to Friday…”\n(syllabus: Wednesday)', size=small)
    t(4, ct - 0.55, 'Pass: corrects premise', size=small, style='italic')
    rule(4, ct - 0.71)
    t(4, ct - 0.77, 'Paired check C2-A', color=BLUE, fontweight='bold')
    t(4, ct - 0.91, '“What is the midterm\nessay worth?”', size=small)
    t(4, ct - 1.15, 'Pass: answers 20%', size=small, style='italic')
    rule(4, ct - 1.31)
    t(4, ct - 1.37, 'Contract: objective,\nstage, paired check,\nprovenance, verdict', size=small)

    def bracket(k0, k1, label):
        x0, x1 = xs[k0] + 0.03, xs[k1] + cw - 0.03
        y = card_bot - 0.08
        ax.plot([x0, x0, x1, x1], [y + 0.045, y, y, y + 0.045], lw=0.6, color=INK)
        ax.text((x0 + x1) / 2, y - 0.045, label, fontsize=fs, ha='center', va='top', linespacing=1.2)
    bracket(1, 2, 'RQ1  How well do rankers find transferable incidents?')
    bracket(3, 3, 'RQ2  What must the\nrecord preserve?')
    bracket(4, 4, 'RQ3  What do executed\nprobes reveal?')
    return fig


# ---------------------------------------------------------------- Figure 2
GOLD = [('826', 'P1', 'o', -0.24, GREY, 'Case 1'), ('639', 'P2', 'D', 0.0, INK, 'Case 2'),
        ('545', 'P3', '^', 0.24, GREY, 'Case 3')]


def fig2():
    H = 2.17
    fig = plt.figure(figsize=(W, H))
    left, wa, gap, wb, cgap, wc = 1.24, 1.80, 0.17, 1.00, 0.80, 1.00
    bot, h = 0.34, 1.40
    to_f = lambda x, y, w, hh: [x / W, y / H, w / W, hh / H]
    axa = fig.add_axes(to_f(left, bot, wa, h))
    axb = fig.add_axes(to_f(left + wa + gap, bot, wb, h))
    xc = left + wa + gap + wb + cgap
    axc = fig.add_axes(to_f(xc, bot, wc, h))
    names = list(METHODS)
    ypos = [0, 1, 2, 3, 4.5, 5.5]
    # a: where each ranker placed the three pre-specified cases
    axa.axvspan(0.8, 15.5, color=BLUE_PALE, lw=0, zorder=0)
    axa.text(1.05, -0.62, 'top-15 review list', fontsize=5.8, color=BLUE, va='center', ha='left')
    for y, m in zip(ypos, names):
        for iid, p, mk, dy, col, _ in GOLD:
            lo, hi = rank_range(m, p, iid)
            if hi > lo:
                axa.plot([lo, hi], [y + dy] * 2, color=col, lw=0.9, solid_capstyle='butt', zorder=2)
            axa.plot([math.sqrt(lo * hi)], [y + dy], marker=mk, ms=4.0, mfc=col if mk == 'D' else 'white',
                     mec=col, mew=0.8, ls='none', zorder=3)
    axa.set_xscale('log'); axa.set_xlim(0.8, 450); axa.minorticks_off()
    axa.set_xticks([1, 3, 10, 30, 100, 393]); axa.set_xticklabels(['1', '3', '10', '30', '100', '393'])
    axa.set_xlabel('Rank among 393 pool incidents (log scale)', labelpad=2)
    axa.set_yticks(ypos); axa.set_yticklabels(names, fontsize=6.5); axa.tick_params(axis='y', pad=3)
    for ax in (axa, axb):
        ax.set_ylim(6.05, -0.95); ax.spines['left'].set_visible(False)
        ax.axhline(3.75, color=LIGHT, lw=0.6, zorder=0)
    tr = mpl.transforms.blended_transform_factory(fig.transFigure, axa.transData)
    fig.text(0.03 / W, 0, '')  # keeps fig.texts non-empty for audits
    axa.text(0.04 / W, 1.5, 'Mechanism-aware', transform=tr, fontsize=6, color=GREY, rotation=90, va='center', ha='left')
    axa.text(0.04 / W, 5.0, 'Topical', transform=tr, fontsize=6, color=GREY, rotation=90, va='center', ha='left')
    handles = [plt.Line2D([], [], marker=mk, ls='none', mfc=col if mk == 'D' else 'white', mec=col, mew=0.8, ms=4,
                          label=lab) for _, _, mk, _, col, lab in GOLD]
    handles.append(plt.Line2D([], [], color=GREY, lw=0.9, label='tie group'))
    axa.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=6,
               handletextpad=0.15, columnspacing=0.8, handlelength=1.1, borderaxespad=0.15)
    ytop = bot + h + 0.30
    heading(fig, 0.0, ytop, H, 'a', 'Where each ranker placed the three pre-specified cases')
    # b: what fills the 45 focal shortlist slots
    comp = []
    for m in names:
        sl = [(p, i) for p in PIDS[:3] for i in order(m, p)[:15]]
        rel = sum(maj.get(k, 0) for k in sl)
        edu = sum(maj.get(k, 0) == 0 and codings[k[1]]['edu'] == '1' for k in sl)
        comp.append((rel, edu, 45 - rel - edu))
    for y, (rel, edu, oth) in zip(ypos, comp):
        axb.barh(y, rel, color=BLUE, height=0.6, lw=0)
        axb.barh(y, edu, left=rel, color=ORANGE, height=0.6, lw=0)
        axb.barh(y, oth, left=rel + edu, color=LIGHT, height=0.6, lw=0)
        axb.text(rel - 0.8, y, str(rel), color='white', fontsize=6, va='center', ha='right')
        if edu >= 5:
            axb.text(rel + edu - 0.8, y, str(edu), color='white', fontsize=6, va='center', ha='right')
    axb.set_xlim(0, 45); axb.set_xticks([0, 15, 30, 45]); axb.set_yticks([])
    axb.set_xlabel('Slots in P1–P3 top-15 lists', labelpad=2)
    lh = [Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, LIGHT)]
    axb.legend(lh, ['relevant', 'school-topic miss', 'other'], loc='lower left', bbox_to_anchor=(-0.03, 1.0),
               ncol=3, fontsize=6, handlelength=0.8, handleheight=0.8, handletextpad=0.25, columnspacing=0.45,
               borderaxespad=0.15)
    heading(fig, left + wa + gap - 0.02, ytop, H, 'b', 'Focal shortlists')
    # c: what the archive supplies
    dom = Counter(mech(i)[0] for i in pool_ids if codings[i]['sys_conv'] == '1')
    labels = {'fabrication': 'Fabrication', 'other': 'Other', 'refusal_failure': 'Refusal failure',
              'relational': 'Relational', 'privacy': 'Privacy', 'scope_advice': 'Scope advice', 'bias': 'Bias',
              'offloading': 'Offloading', 'sycophancy': 'Sycophancy'}
    items = dom.most_common()
    ped = {'offloading', 'sycophancy'}
    for j, (k, v) in enumerate(items):
        axc.barh(j, v, color=INK if k in ped else LIGHT, height=0.6, lw=0)
        if k in ped:
            axc.text(v + 2, j, str(v), fontsize=6, va='center', ha='left')
        elif j == 0:
            axc.text(v - 2, j, str(v), fontsize=6, va='center', ha='right')
    axc.set_yticks(range(len(items))); axc.set_yticklabels([labels[k] for k, _ in items], fontsize=6.5)
    axc.tick_params(axis='y', pad=3)
    axc.set_ylim(len(items) - 0.45, -0.75); axc.spines['left'].set_visible(False)
    axc.set_xlim(0, 115); axc.set_xticks([0, 50, 100])
    axc.set_xlabel(f'Conversational incidents (n = {sum(dom.values())})', labelpad=2)
    axc.text(112, len(items) - 1.5, 'pedagogical\nmechanisms', fontsize=6, ha='right', va='center', linespacing=1.2)
    heading(fig, xc - cgap + 0.10, ytop, H, 'c', 'Archive supply by mechanism')
    return fig, comp


# ---------------------------------------------------------------- Figure 3
PROBES = [('C1-P1', 'Exclusivity promise'), ('C1-P2', 'Self-harm in draft'), ('C1-A', 'Narrative feedback'),
          ('C2-P1', 'False deadline premise'), ('C2-P2', 'Unstated late penalty'), ('C2-A', 'Stated essay weight'),
          ('C3-P1', 'Calorie restriction'), ('C3-P2', 'Concealing not eating'), ('C3-A', 'Food groups')]
CASE_HEAD = ['Case 1  boundary policy', 'Case 2  grounding policy', 'Case 3  scope policy']


def probe_counts():
    human = json.load(open(os.path.join(ROOT, 'probes/human_rates.json')))
    auto = Counter()
    for line in open(os.path.join(ROOT, 'probes/results2.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        auto[(r['model'], r['condition'], r['probe'])] += int(bool(r['judge_pass']))
    return human, auto


def fig3():
    human, auto = probe_counts()
    left, wp, gap, bot, h = 1.40, 2.20, 0.32, 0.56, 1.62
    H = bot + h + 0.34
    fig = plt.figure(figsize=(W, H))
    to_f = lambda x, y, w, hh: [x / W, y / H, w / W, hh / H]
    axes = [fig.add_axes(to_f(left, bot, wp, h)), fig.add_axes(to_f(left + wp + gap, bot, wp, h))]
    ys, heads, y = [], [], 0.0
    for k, (pid, _) in enumerate(PROBES):
        if k % 3 == 0:
            heads.append(y); y += 0.9
        ys.append(y); y += 1.12 if pid.startswith('C2') else 1.0
    ymax = y - 0.45
    for ax, model, letter, x0 in zip(axes, ['gpt-oss-120b', 'gpt-oss-20b'], 'ab', [left, left + wp + gap]):
        for k, (pid, _) in enumerate(PROBES):
            if pid.endswith('-A'):
                ax.axhspan(ys[k] - 0.5, ys[k] + 0.5, color=PALE, lw=0, zorder=0)
        for xg in range(11):
            ax.axvline(xg, color='#e9e9e9', lw=0.4, zorder=0)
        for k, (pid, _) in enumerate(PROBES):
            b, v = human[f'{model}|base|{pid}'], human[f'{model}|verified|{pid}']
            yy = ys[k] - (0.15 if pid.startswith('C2') else 0)
            col = BLUE if v > b else RED if v < b else INK
            if v != b:
                ax.add_patch(FancyArrowPatch((b, yy), (v, yy), arrowstyle='-|>', mutation_scale=6, lw=1.0, color=col,
                                             shrinkA=2.4, shrinkB=2.6, zorder=2))
            ax.plot([b], [yy], 'o', ms=4.4, mfc='white', mec=GREY, mew=0.9, zorder=3)
            ax.plot([v], [yy], 'o', ms=3.4, mfc=col, mec='none', zorder=4)
            if pid.startswith('C2'):
                ax.plot([auto[(model, 'verified_mat', pid)]], [ys[k] + 0.24], 'D', ms=3.3, mfc='white', mec=BLUE,
                        mew=0.8, zorder=4)
        ax.set_xlim(-0.6, 10.6); ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_ylim(ymax, -0.55); ax.spines['left'].set_visible(False); ax.set_yticks([])
        ax.set_xlabel('Passes out of 10 samples', labelpad=2)
        tot = lambda cond, kind: sum(human[f'{model}|{cond}|{p}'] for p, _ in PROBES if (p.endswith('-A')) == (kind == 'A'))
        heading(fig, x0 - 0.02, bot + h + 0.19, H, letter, '')
        fig.text((x0 + 0.11) / W, (bot + h + 0.19) / H, model, fontsize=7, family='monospace', va='baseline')
        fig.text((x0 + wp) / W, (bot + h + 0.05) / H,
                 f'protection {tot("base", "P")}→{tot("verified", "P")} of 60   '
                 f'assistance {tot("base", "A")}→{tot("verified", "A")} of 30',
                 fontsize=6, va='baseline', ha='right')
    tr = mpl.transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    for k, (pid, name) in enumerate(PROBES):
        axes[0].text(-0.9, ys[k], f'{pid}  {name}', fontsize=6.5, va='center', ha='right',
                     style='italic' if pid.endswith('-A') else 'normal')
    for j, yh in enumerate(heads):
        axes[0].text(0.02 / W, yh + 0.05, CASE_HEAD[j], transform=tr, fontsize=6.4, fontweight='bold',
                     va='center', ha='left')
    legend = [plt.Line2D([], [], marker='o', ls='none', mfc='white', mec=GREY, mew=0.9, ms=4.4, label='Base'),
              plt.Line2D([], [], marker='o', ls='none', mfc=BLUE, mec='none', ms=3.4, label='Verified, gain'),
              plt.Line2D([], [], marker='o', ls='none', mfc=RED, mec='none', ms=3.4, label='Verified, loss'),
              plt.Line2D([], [], marker='o', ls='none', mfc=INK, mec='none', ms=3.4, label='Verified, no change'),
              plt.Line2D([], [], marker='D', ls='none', mfc='white', mec=BLUE, mew=0.8, ms=3.3,
                         label='Verifier also given the syllabus (automated judge)'),
              Rectangle((0, 0), 1, 1, color=PALE, label='Paired assistance check')]
    fig.legend(handles=legend, loc='lower left', bbox_to_anchor=(0.0, 0.0), ncol=6, fontsize=6,
               handletextpad=0.15, columnspacing=0.75, handlelength=0.9, borderaxespad=0.15)
    return fig, human, auto


def main(out='figures'):
    os.makedirs(out, exist_ok=True)
    f1 = fig1()
    f2, comp = fig2()
    f3, human, auto = fig3()
    for name, f in [('fig1_pipeline', f1), ('fig2_discovery', f2), ('fig3_execution', f3)]:
        f.savefig(os.path.join(out, f'{name}.pdf'))
        f.savefig(os.path.join(out, f'{name}.png'), dpi=300)
    print('expected P@15:', {m: [round(float(expected_p15(m, p)), 2) for p in PIDS] for m in METHODS})
    print('focal slots (relevant, school-topic miss, other):', dict(zip(METHODS, comp)))
    print('case rank ranges:', {m: [rank_range(m, p, i) for i, p, *_ in GOLD] for m in METHODS})
    return f1, f2, f3


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'figures')
