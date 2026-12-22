# Prompts

The instructions given to the LLM coder and the LLM-direct ranker. All three were run with Muse Spark 1.3 (Meta), by agents that read an input file and wrote an output file.

| Prompt | Used for | Date | Agents and input | Output in this repository |
|---|---|---|---|---|
| [`incident_coding.txt`](incident_coding.txt) | Schema coding of the pool | 2026-11-14 | seven, each on one batch of rows from `data/pool.csv` | `data/codings.csv` |
| [`incident_coding_second_pass.txt`](incident_coding_second_pass.txt) | Coding reliability | 2026-11-14 | one independent pass over 59 randomly chosen incidents | `data/codings_reliability.csv` |
| [`llm_direct_scoring.txt`](llm_direct_scoring.txt) | LLM-direct ranker | 2026-11-15 | ten, each on 40 consecutive rows of `data/pool.csv` (33 for the last) | `llm_direct/scores.csv` |

**What was changed for release.** `{INPUT_FILE}` and `{OUTPUT_FILE}` replace the original file paths. The rest of the wording is as sent. The scoring prompt is shown for a 40-incident file (200 rows); the last agent received the counts 33 and 165.

**What the coders could see.** Both coding prompts point to `data/CODEBOOK.md` and name its "Incident coding dimensions" section as the task. The same file also holds the pattern descriptions, the scoring weights, and the three pre-specified cases. The first pass describes the pattern and scoring sections as context.

The prompts for the probe study (tutor, verifier, rewrite, and automated judge) are in [`code/run_probes.py`](../code/run_probes.py) and [`code/run_probes_followup.py`](../code/run_probes_followup.py). The instructions for the human raters are in [`judgments/instructions_batch6.md`](../judgments/instructions_batch6.md) and [`probes/reviewer_instructions.md`](../probes/reviewer_instructions.md).
