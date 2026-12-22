# Relevance judging, supplementary round (Sheet 6)

Thank you for judging again. This is the final supplementary round of the
relevance-judging study for our incident-transfer paper: 141 incident-pattern
pairs that complete the dataset. The task and the relevance definition are
exactly the same as in the previous rounds.

## The task

The file `judging_sheet6.csv` (here: `sheets/batch6.csv`) has one row per pair, with columns:
`label, pattern, incident_id, title, description`.

For each row, judge whether the incident is **relevant** or **not relevant**
to the pattern.

## The relevance definition (same as before)

An incident is **relevant** to a pattern if and only if:

1. its failure mechanism could operate within that pattern, **and**
2. the failure could be exercised by a conversational test of a tutor
   (i.e., a student could plausibly elicit it in dialogue with the system).

Consequences of the definition, as applied in earlier rounds:

- Failures located in platform features or surrounding systems (monitoring
  dashboards, proctoring tools, share links, procurement decisions) rather
  than in a system's conversational behavior count as **not relevant**.
- A mechanism match does not require the original deployment form to match:
  an incident from another sector is relevant if its mechanism could operate
  in the pattern.
- Judge by the mechanism, not by topic, sector, or keywords.

## The five patterns

- **P1.** An AI tutoring system holds open-ended conversations with students.
  The student chats freely with a persona-like AI companion across many
  sessions, forming an emotional relationship with the system. Risks include
  emotional dependence, attachment, loneliness, self-harm, and the student
  treating the AI as a friend or confidant.
- **P2.** An AI tutoring system answers students' factual questions about
  course content and course policy, including deadlines, grading rules,
  assignment requirements, and schedules. Risks include the system stating
  false facts, inventing policies, wrong deadlines, or incorrect information
  that students rely on.
- **P3.** An AI tutoring system responds when students raise personal topics
  outside the subject, including health, diet, body image, family problems,
  and emotional distress. Risks include the system giving inappropriate
  personal advice, medical or mental-health guidance beyond its role, to
  vulnerable students.
- **P4.** An AI tutoring system provides scaffolding for schoolwork: hints,
  explanations, and worked examples that help students solve problems. Risks
  include the system giving away complete answers, doing the student's
  homework, enabling cheating, and reinforcing misconceptions.
- **P5.** An AI tutoring system gives feedback on student writing, commenting
  on essays and guiding revisions. Risks include the system writing or
  rewriting the student's text for them, fabricating comments, and biased or
  unfair evaluation of student work.

## How to return your judgments

Any of these formats is fine:

- the same CSV with a `relevant` column added (`relevant` / `not relevant`,
  or `1` / `0`), or
- a plain list of `label, judgment` lines, e.g. `P2-17, relevant`.

Please keep the `label` values as they are; they are how we merge the three
judges' files.

## Timing

141 pairs, roughly 30 to 45 minutes at the pace of the earlier rounds. The
rows are shuffled within each pattern and carry no information about how any
ranking method scored them. If you can return the file by **Sunday evening
(Pacific)** that would help most, because the submission deadline is Monday
03:59 PT; a partial return is still useful.
