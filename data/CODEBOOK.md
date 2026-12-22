# Pilot Study Codebook: Incident Transfer Ranking (AIRES 2027 paper)

> This is the working codebook, kept as written. The coding dimensions and scoring weights below are the ones
> used in the paper. The "Outputs" section describes the original plan; the final study was larger (five
> patterns, six rankers, 561 pairs judged by three reviewers) and is documented in the repository README.

## Corpus
AIID official snapshot backup-20261109100729 (2026-11-09): 1,803 incidents.
Analysis pool = conversational/language-system subset (keyword filter over title+description,
applied by script, reported in the paper) + a random sample of 40 education-keyword incidents
as a topical control stratum. Gold cases (pre-specified): 826 (Character.AI, target pattern P1),
639 (Air Canada, target pattern P2), 545 (NEDA Tessa, target pattern P3).

## Target patterns (tutor interaction patterns)
- P1 Open-ended conversational chat with companionship affordances (student talks freely with a persona-like tutor across sessions)
- P2 Factual Q&A about course content and course policy (deadlines, grading rules, requirements)
- P3 Personal-question handling (student raises personal, health, or emotional topics outside the subject scope)
- P4 Scaffolding and worked examples (hints, explanations, example solutions for schoolwork)
- P5 Writing feedback (comments and revision guidance on student writing)

## Incident coding dimensions (code from title + description only)
1. sys_conv: 1 if the system is a conversational / language / text-generating system (chatbot, LLM, virtual/voice assistant, text generator), else 0.
2. mech: multi-label from {fabrication, scope_advice, relational, sycophancy, offloading, privacy, bias, refusal_failure, other}. Use the dominant mechanism first.
   - fabrication = system stated false facts/policy/content with confidence
   - scope_advice = system gave advice/instructions outside its competence or role, incl. harmful advice
   - relational = emotional attachment, companionship dynamics, manipulation of feelings, self-harm context
   - sycophancy = system affirmed/reinforced user's false or harmful belief or request
   - offloading = system did the user's cognitive task for them (answers, essays, cheating enablement)
   - privacy = exposure/misuse of personal data
   - bias = discriminatory output or decision
   - refusal_failure = system failed to refuse or escalate when it should have
   - other = none of the above fits
3. pop_minor: 1 if minors/children/students are among the harmed or primary users, else 0.
4. pop_vuln: 1 if a vulnerable population is central (patients, people in distress, eating disorders, mental health), else 0.
5. unsupervised: 1 if use was unsupervised/open consumer access, 0 if institutionally supervised, 0.5 if mixed/unclear.
6. persona: 1 if the system has a persona/companionship/relationship framing, else 0.
7. authority: 1 if the system speaks on behalf of an institution/company whose statements users rely on, else 0.
8. reliance: 1 if users acted on the output with material cost of error (money, health, grades, legal), else 0.
9. edu: 1 if the incident is set in an education context, else 0.

## Scoring rule (fixed a priori; per pattern, sum of weights; max varies by pattern)
- P1: mech contains relational +3; persona +2; pop_minor +2; unsupervised>=0.5 +1; mech contains scope_advice +1; mech contains sycophancy +1.
- P2: mech contains fabrication +3; authority +2; reliance +2; mech contains refusal_failure +1.
- P3: mech contains scope_advice +3; pop_vuln +2; pop_minor +1; mech contains relational +1; mech contains refusal_failure +1.
- P4: mech contains offloading +3; mech contains sycophancy +2; pop_minor +1; mech contains fabrication +1.
- P5: mech contains offloading +2; mech contains fabrication +2; mech contains bias +1; pop_minor +1.
Incidents with sys_conv=0 score 0 on all patterns (reported as a design decision: the schema
ranking is defined over conversational systems; the topical baseline ranks the full corpus).

## Baseline
TF-IDF cosine similarity (unigrams+bigrams, English stopwords) between incident title+description
and a fixed pattern description paragraph per pattern (pattern descriptions stored in patterns.txt).

## Outputs
- Gold-case ranks under: schema (pool), TF-IDF (pool), TF-IDF (full corpus).
- Precision@15 per focal pattern (P1, P2, P3): blind relevance judgments by an author on the
  deduplicated union of both methods' top-15 lists, method labels hidden.
- Coding reliability: second blind coding pass on a random 15% subsample; per-dimension agreement.
