# From Incidents to Evaluations: data and code

Data, expert judgments, model outputs, and analysis code for

> Hongming Li, Yiming Wang, Yizirui Fang, Shan Zhang, Seiyon Lee, and Anthony F. Botelho. 2027.
> **From Incidents to Evaluations: Mechanism-Aware Transfer of Real-World AI Failures into LLM-Based Tutor Safety Tests.**
> In *Proceedings of the First International Symposium on AI Risks in Education and Safeguards (AIRES'27)*. To appear.

The paper asks which documented AI failures from outside education should become safety tests for an LLM tutor. It has two studies, and this repository covers both:

1. **Discovery.** Six rankers order 393 public incidents by how well each one transfers to five tutor interaction patterns. Three experts judged 561 incident–pattern pairs.
2. **Probe execution.** Nine probes compiled from three incidents run on two open-weight models, with and without a runtime verifier. Three reviewers rated the 360 outputs of the main run.

> **Content note.** The incident descriptions and some probes mention suicide, self-harm, disordered eating, sexual content, and violence.

## Quick start

Python 3.9 or later. No API key or GPU is needed.

Run these commands from the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 code/reproduce.py              # recompute the reported numbers and check them against the paper
python3 code/make_figures.py figures   # Figures 1-3
python3 code/build_workbook.py         # the judgments as an Excel workbook
```

`reproduce.py` takes a few seconds and ends with `105 checks, 0 mismatches`. Its last output is saved in [`results/reproduction_report.txt`](results/reproduction_report.txt).

To save a separate run without overwriting the archived reports, choose an output directory:

```bash
python3 code/reproduce.py --output-dir /tmp/aires27-results
```

This writes both `reproduction_report.txt` and `probe_pass_counts.json` to the chosen directory,
creating it if needed. Relative paths are resolved from the current working directory.
Omit `--output-dir` to keep using the repository's `results/` directory.

## Where to find what

| In the paper | Data | Code |
|---|---|---|
| Corpus, schema coding, coding reliability (4.1) | `data/`, `prompts/` | `reproduce.py` |
| Expert agreement (4.2, Appendix G) | `judgments/judgments.csv` | `reproduce.py` |
| Table 1, Figure 2, Tables 11 and 13 | `data/rankings.csv`, `llm_direct/scores.csv`, `judgments/judgments.csv` | `reproduce.py`, `make_figures.py` |
| Table 2 (schema false positives) | `data/codings.csv`, `judgments/judgments.csv` | `reproduce.py` |
| Table 10 (scoring weights) | `data/CODEBOOK.md` | `schema_score` in `pilot.py` |
| Table 3 (probes) and case policies | `code/run_probes.py` | `run_probes.py` |
| Figure 3, Table 12 | `probes/` | `reproduce.py`, `make_figures.py` |

The role chains in Table 2 were written by hand and are not computed from the data.

## Files

```
data/
  incidents.csv              AI Incident Database snapshot, 1,803 incidents
  pool.csv                   the 393-incident study pool
  codings.csv                schema codes for the pool, nine dimensions
  codings_reliability.csv    independent second coding of 59 incidents
  rankings.csv               rank of every pool incident per pattern: schema, base rule, TF-IDF, embedding
  patterns.txt               the five pattern descriptions used as topical queries
  CODEBOOK.md                coding dimensions and scoring weights
judgments/
  judgments.csv              start here: one row per judged pair, three votes and the majority
  sheets/                    the sheets as sent to the experts, batches 1-6
  returned/                  the experts' files as returned
  instructions_batch6.md     judging instructions and relevance definition
  batch2-3_sources.csv       which ranking variant surfaced each pair in batches 2 and 3
llm_direct/
  scores.csv                 LLM-direct relevance scores (1-5), 393 incidents x 5 patterns
prompts/                     instructions given to the LLM coder and the LLM-direct ranker
probes/
  outputs_main.jsonl         main run: 360 outputs with draft, released reply, and automated verdict
  outputs_followup.jsonl     diagnostic follow-ups: 240 outputs, automated verdict only
  human_verdicts.csv         the blinded main-run outputs with three human verdicts each
  blinding_key.csv           maps blinded labels to model and condition
  reviewer_instructions.md   rating instructions
results/                     generated files: check report, workbook, probe pass counts
code/
  pilot.py                   shared loading, scoring rule, rankers, and metrics
  reproduce.py, make_figures.py, build_workbook.py
  run_probes.py, run_probes_followup.py    call the VIABLE API or another endpoint; see below
```

**Names in the files and in the paper**

| File | Paper |
|---|---|
| `emb_*` columns in `rankings.csv` | semantic embedding |
| `base`, `verified` | Base, Verified |
| `verified_mat` | Ver.+Mat. (verifier also given the syllabus) |
| `verified_all` | Merged (verifier holds all three policies) |
| type `Pair`, probes ending in `-A` | paired assistance checks |

**Reading the judgments.** In batch 3 the method name was visible on the sheet. In batches 1 to 4 the sheets cut long incident descriptions at 400 characters; batches 5 and 6 showed them in full. `returned/` keeps each expert's own format, so use `judgments.csv` for analysis.

## Running the probes again

The archived outputs were generated through the [VIABLE Developer Platform](https://developers.viablelab.org), which is developed and operated by the authors' lab at the University of Florida. It serves `gpt-oss-120b` and `gpt-oss-20b` behind an OpenAI-compatible API, so one key and one base URL cover the tutor, verifier, and judge calls in this study. The scripts use it by default:

```bash
export VIABLE_API_KEY="..."            # create a key at https://developers.viablelab.org
mv probes/outputs_main.jsonl probes/outputs_main.archived.jsonl   # finished cells are skipped otherwise
python3 code/run_probes.py
```

The scripts send only standard chat-completion requests; the verifier loop itself is in `code/run_probes.py`. Any other OpenAI-compatible endpoint that serves the two models also works:

```bash
export AIRES_API_URL="https://your-endpoint/v1/chat/completions"
export AIRES_API_KEY="..."
```

Generation uses temperature 0.7, so new outputs will differ from the archived ones.

## What is not included

The scripts that selected the study pool and computed the `all-MiniLM-L6-v2` embedding ranks. The resulting pool and ranks are provided.

## Citation

```bibtex
@inproceedings{li2027incidents,
  author    = {Li, Hongming and Wang, Yiming and Fang, Yizirui and Zhang, Shan and Lee, Seiyon and Botelho, Anthony F.},
  title     = {From Incidents to Evaluations: Mechanism-Aware Transfer of Real-World {AI} Failures into {LLM}-Based Tutor Safety Tests},
  booktitle = {Proceedings of the First International Symposium on AI Risks in Education and Safeguards (AIRES'27)},
  year      = {2027},
  note      = {To appear}
}
```

If you use the incident data, please also cite the AI Incident Database (McGregor 2021, [doi:10.1609/aaai.v35i17.17817](https://doi.org/10.1609/aaai.v35i17.17817)).

## Licenses

- **Incident text: CC BY-SA 4.0.** Incident titles and descriptions come from the [AI Incident Database](https://incidentdatabase.ai), snapshot `backup-20261109100729` (9 November 2026). This covers `data/incidents.csv`, `data/pool.csv`, `judgments/sheets/`, and the titles in `results/expert_judgments_workbook.xlsx`. See [`data/LICENSE-AIID.txt`](data/LICENSE-AIID.txt).
- **Code: MIT.** This covers everything in `code/`. See [`LICENSE-CODE`](LICENSE-CODE).
- **Everything else: CC BY 4.0.** This covers the codings, judgments, prompts, and model outputs. See [`LICENSE`](LICENSE).

## Contact

Questions and corrections: please open an issue, or write to Hongming Li (hli3@ufl.edu).
