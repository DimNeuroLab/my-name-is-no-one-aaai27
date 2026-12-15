# My Name Is No One

Code and data for

> Jaron Schäfer, Sabrina Patania, Giovanni Pezzulo, Dimitri Ognibene.
> **My Name Is No One: How Information-Preserving Relabelings Break Chain-of-Thought Planning.**
> AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

We test language models on ThinkAhead, a graph-planning task with matched human data, and ask whether
chain-of-thought planning survives a change of node labels that keeps all task information (numbers
replaced by people's names). This repository holds the task, prompts, model outputs, analysis code and
the numbers reported in the paper and its supplement.

The supplementary material (task, model and prompt details, the full experiment inventory and
the additional analyses) is in [`supplement.pdf`](supplement.pdf).

## Quick check

```bash
./run_all.sh verify
```

Rebuilds the main tables from the stored outputs and checks the reported values against
`EXPECTED_RESULTS.tsv` and the file checksums in `CODE_MANIFEST.tsv`. It runs offline and makes no
model calls.

## Layout

| Folder | Contents |
|---|---|
| `core_benchmark/` | task, prompts, rendering, parser, scoring, model outputs, human reference data |
| `process/` | analyses of the generated reasoning (route recurrence, revisions, prefixes) |
| `geometry/` | task-conditioned embedding analyses |
| `trace_intervention/` | continuation experiment (432 stored continuations) |
| `controls/` | path validity, token log-probabilities, static label geometry, shared-order control (GPT-4.1, Luna) |
| `countermodels/` | symbolic countermodels M1-M7 and fixed-plan models |
| `gemma4/` | Numeric-Names comparison in five Gemma 4 models |
| `results/` | compact summary tables |

Other entry points:

```bash
./run_all.sh benchmark       # benchmark and representation analyses
./run_all.sh figures         # Figures 1-3
./run_all.sh process         # reasoning-trace analyses
./run_all.sh geometry-fast   # main geometry results
./run_all.sh intervention    # continuation experiment
./run_all.sh controls
./run_all.sh countermodels
./run_all.sh shared-order    # shared-order control: GPT-4.1 and Luna
./run_all.sh gemma4          # Gemma 4 replication
```

These modes install the Poetry environment and write their outputs to new `_reproduced_*` folders, so the
stored results stay unchanged. The `controls` mode reads OpenAI embeddings from the stored cache in
`controls/static_assignment_geometry/final_results/`.

## Setup

Python 3.12 with Poetry. `core_benchmark/poetry.lock` pins the main environment; the geometry analyses
declare their dependencies in `geometry/pyproject.toml`. The `verify` check needs only Python with
`pandas`, `numpy` and `scipy`. Collecting new model outputs needs your own API key (`OPENAI_API_KEY`); none of
the commands above calls a model.

## Data

- **ThinkAhead maps and human data.** The 90 task maps and the participant data come from
  Eluchans et al. (2025), *Adaptive planning depth in human problem-solving*, Royal Society Open Science,
  doi:10.1098/rsos.241161, published on Zenodo (doi:10.5281/zenodo.14536992) under CC BY 4.0. We
  extracted and reformatted them; see `NOTICE` for the affected files. No new participants were
  recruited.
- **Model outputs** are stored next to the code that reads them. The raw token log-probabilities (856 MB)
  are not included; their checksum is in `controls/token_logprobs/`.
- **Llama 3, prompt wording 1, Numeric.** This cell was rerun in July 2026 for the order controls, and
  the rerun is stored as `path_analysis_results.csv` in
  `core_benchmark/results/llama3/*/random_naming/sorted_nodes_sorted_edges/ids/1/`. The benchmark tables
  in `core_benchmark/data/` and Figure 2 use the original run, stored next to it as
  `benchmark_original_run.csv`. Rerunning `./run_all.sh benchmark` with the rerun gives Llama 3 rewards
  about one point higher (Predict 45.1 instead of 44.1, CoT 44.5 instead of 43.8). All other cells are
  unchanged.
- **Shared-order control and Gemma 4.** All raw outputs are included, in `controls/shared_order/`
  (GPT-4.1 and Luna) and `gemma4/`.
- **News contexts.** The geometry analyses use sentences from the BBC News corpus (Greene and
  Cunningham, 2006), loaded with `geometry/analysis/semantic_ambiguity/download_bbc_corpus.py`. The
  article text is not redistributed: sentence fields drawn from it are replaced by a placeholder, and
  only derived values (embeddings statistics, labels, scores) are included.

## License

Code is released under the MIT License, data and documentation under CC BY 4.0 (see `LICENSE`).
Third-party material keeps its own terms (see `NOTICE`).

## Citation

Please cite the paper; `CITATION.cff` has the entry.
