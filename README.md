# Supplementary materials: "From Incidents to Evaluations: Mechanism-Aware Transfer of Real-World AI Failures into LLM-Based Tutor Safety Tests"

This package contains the data, expert judgments, and analysis code for the pilot study reported in the paper. It is organized so that every number in the paper's results section can be recomputed from the files provided.

## Contents

- `expert_judgments_workbook.xlsx` — all expert relevance judgments in one workbook, one sheet per judging round, with per-round agreement statistics. The same judgments are provided as CSV files under `judgments/` for programmatic use.
- `data/` — the incident pool and its codings.
  - `incidents.csv`: the 1,803 incidents of the AI Incident Database snapshot used (see Provenance).
  - `pool.csv`: the 393-incident study pool (353 conversational/language incidents plus a 40-incident education-keyword control stratum).
  - `codings_all.csv`: the schema codings of the pool (nine dimensions per incident; see `CODEBOOK.md` for definitions and the scoring rules).
  - `codings_reliability.csv`: the independent second coding pass over a random 15% subsample used for the reliability analysis.
  - `rankings.csv`, `rankings_v2.csv`: per-pattern rankings of the pool. The two files are complementary: `rankings.csv` carries the schema and topical TF-IDF ranks, `rankings_v2.csv` the base-rule and semantic-embedding ranks.
  - `patterns.txt`: the five interaction-pattern definitions used as ranking queries and given to the expert reviewers.
  - `delta_key.csv`: which ranking variant surfaced each judged pair.
- `judgments/` — the blind judging sheets as distributed (`judging_sheet*.csv`), the instruction sheet for the final round, and the three expert reviewers' returned judgments, one file per reviewer per round (`judgments_expert{1,2,3}_round*.csv`). Reviewers judged an incident relevant to a pattern if its failure mechanism could operate within the pattern and could be exercised by a conversational test of a tutor. Round 6 collects the pairs that sat in cutoff tie groups in earlier rounds, completing the judgment set (561 pairs in total).
- `llmdirect/` — the direct-LLM-judgment baseline: the scoring prompts as distributed in ten chunks (`chunk*.csv`) and the returned 0–5 mechanism relevance scores (`scores_chunk*.csv`), covering all 393 pool incidents for each of the five patterns.
- `probes/` — the probe execution study.
  - `run_probes.py`: the first execution run (two models, base and policy-isolated verified conditions, ten samples per cell).
  - `run_probes2.py`: the follow-up run (verifier with access to the grounding materials; merged-policy condition).
  - `results.jsonl`, `results2.jsonl`: every generated response with its condition, verifier trace, and LLM-judge verdict (360 and 240 cells).
  - `probe_judging_sheet.csv`: the 360 first-run responses in blinded, shuffled form for human verdicts, with `probe_judging_instructions.md`; `probe_judging_key.csv` maps the blinded labels back to model and condition.
  - `verdicts.csv`: the three human coders' returned verdicts for the 360 first-run responses, one column per coder; `analyze_verdicts.py` computes the majority rates and judge agreement reported in the paper, summarized in `human_rates.json`.
- `code/` — the analysis scripts.
  - `analyze19.py` is the final integration with all six judging rounds complete: exact expected precision at 15 (deterministic and tie-adjusted), the near-duplicate-cluster sensitivity analysis, and the round-6 agreement statistics.
  - `analyze15.py` is the round-5-stage analysis: deterministic precision at 15, the direct-LLM-judgment baseline, the mechanism-query TF-IDF baseline, the component-wise ablation, and the product-level comparison.
  - `analyze16.py` is the tie-expectation analysis: deterministic, conservative, and plug-in expected precision at 15, composition yield, per-expert and leave-one-expert-out results, and the size of the round-6 tie-group sheet.
  - `build_workbook.py` regenerates the judgments workbook from the CSV files.
  - `make_figures.py` regenerates Figures 1–3 of the paper.

## Reproducing the results

All scripts run from the package root and need only Python 3 with `numpy`, `openpyxl`, and `matplotlib` installed. `python3 code/analyze19.py` reproduces the headline numbers (expected precision at 15 for the schema, base-rule, and direct-LLM rankers, and the cluster-capped values). `python3 probes/analyze_verdicts.py` reproduces the human-verdict rates and regenerates `probes/human_rates.json`. `python3 code/build_workbook.py` regenerates `expert_judgments_workbook.xlsx`. `python3 code/make_figures.py <output-directory>` regenerates the three figures.

## Provenance and licenses

Incident data come from the AI Incident Database (incidentdatabase.ai), snapshot `backup-20261109100729` (created 2026-11-09), shared under CC BY-SA 4.0 (see `data/license.txt`). The full snapshot, including incident reports not used here, can be downloaded from the database's website under the same identifier.

The codings, expert judgments, probe outputs, and analysis code in this package are the authors' research artifacts and are shared under CC BY 4.0 (see `LICENSE`).

The probe execution scripts call an OpenAI-compatible chat-completions API serving `gpt-oss-120b` and `gpt-oss-20b`; the API key is read from the `OPENAI_API_KEY` environment variable (endpoint via `AIRES_API_URL`) and is not included. Any endpoint serving the same stock models can be substituted.

The SafeTutors taxonomy data discussed in the paper's related-work section is not redistributed here; it is available from its HuggingFace dataset page under its own terms.
