# Process analyses of the GPT-4.1 reasoning traces

These scripts analyse the stored GPT-4.1 outputs and symbolic simulations. None of them calls a model.
The stored results are in `process/mechanism_experiments/results/` (trace analyses) and
`countermodels/fixed_plan/results/` (fixed-plan countermodels). The same scripts are copied next to
those results.

| Script | Analysis |
|---|---|
| `run.py` | continuity between the first candidate route and the emitted path; fixed-plan symbolic controls; graph-held-out prediction |
| `audit.py` | independent re-scoring of every stored path and A* solution |
| `trace_dynamics.py` | route recurrence and revision size in every stored trace, with exact prompt tokenization |
| `temporal_loops.py` | onset of recurrence, fixed 512- and 1,024-token prefixes, immediate versus delayed returns |
| `unified_process_models.py` | graph-held-out comparison of independent, Markov and sticky-state models of the candidate sequence |
| `order_controls.py`, `order_trace_dynamics.py` | the 2 x 2 row-order and neighbour-order controls under Numeric and Names labels |
| `sequential_transition.py`, `sequential_symbolic.py` | error-matched transitions and the symbolic independent-versus-persistent comparison |
| `production_collapse.py`, `cross_model_sequential.py` | accounting of recorded, missing and length-limited attempts, including GPT-4o and Llama 3 |
| `paper_figure.py`, `sequential_mechanism_figure.py` | overview figures |

Run them from the repository root:

```bash
./run_all.sh process         # trace analyses
./run_all.sh countermodels   # fixed-plan countermodels and M7
```

Both modes write to new `_reproduced_*` folders and leave the stored results unchanged. The trace
analyses need the tokenizer in `resources/o200k_base.tiktoken`; its SHA-256 is checked before use.

Partial text of generations that hit the token limit was not stored in the original runs, so the 100
GPT-4.1 Names responses without a usable path have no trace. `experiment/agent/agent.py` keeps that
text for new runs.
