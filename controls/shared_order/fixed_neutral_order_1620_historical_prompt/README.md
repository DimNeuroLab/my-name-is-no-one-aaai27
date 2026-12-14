# Historical-prompt shared-neutral-order experiment: 1,620 scheduled requests

Prepared for local/server use. No model calls have been made by preparing or testing this package.
The original 90 graph pairs and Numeric/Names label assignments are exported from the submitted archive.
No solution paths or optimal-node mappings are provided to the new presentation generator.

## Server commands

Unzip this package into its own directory on the server, then enter that directory.
Python 3.10+ is sufficient for preparation and collection; analysis and tests additionally require numpy.
Use the server's existing environment, or install `requirements-analysis.txt` in a dedicated virtual environment.

```bash
python3 verify_files.py
bash run_server.sh validate
bash run_server.sh test
bash run_server.sh dry-run
# Set OPENAI_API_KEY securely in the server environment; do not put it in a file in this package.
bash run_server.sh run
bash run_server.sh status
bash run_server.sh analyze
```

`run` issues paid requests. The other commands are offline. The model is the explicit historical
snapshot `gpt-4.1-2025-04-14`; availability to the server's account has not been tested.
There is no automatic model substitution. Collection uses the standard-library HTTPS client,
not an installed OpenAI SDK. The protocol was checked against the official Chat Completions API reference:
https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create

Use `PYTHON_BIN` to select Python and `WORKERS` to select concurrency. Defaults are python3 and 4.
For a limited first invocation, `python3 experiment.py run --execute --max-calls 2 --workers 1`
executes the first scheduled matched pair. Those two calls count toward the 1,620, not as extra pilots.

## Frozen design

90 graphs x 3 presentation policies x 2 label types x 3 independent generations = 1,620 requests.

- Shared neutral A and B independently shuffle canonical node coordinates, each node's neighbors, and reward-list order.
  The permutations are the same across Numeric and Names within each graph/policy, including all-node listing order.
  They are generated independently of solution paths and reused across repetitions.
- Identifier-sorted presentation freshly estimates the combined vocabulary/induced-order contrast at the same budget.
- All calls use temperature 0.1 and max_tokens 5,000. No decoding seed is transmitted.
- Three repetitions vary generation only. All use task wording 1 and incident-sentence graph rendering.
- Numeric/Names pairs are adjacent in a frozen shuffled schedule; their within-pair order is randomized.
- The system/user prompt template is recovered verbatim from submitted DSPy 3.0.3 request logs for task wording 1.
  Six unique saved initial requests (three graphs x two label types) are reproduced byte-for-byte as Python strings
  under identifier sorting. All six comparisons are checked by validate. Only the graph serialization changes
  for the neutral policies. The saved continuation-prefix/intervention messages are not included.

`plan/manifest.jsonl` contains every exact request body; `metadata.json` freezes configuration and content hashes.
`order_audit.json` checks underlying order equality. Validation regenerates and compares the entire manifest.
`verify_files.py` checks frozen source, settings, maps, and plan bytes against package_manifest.json.
Do not edit the configuration, code, maps, or manifest after collection starts. A protocol change requires a new run.
The maximum output allowance is 8.1 million tokens across the scheduled requests; actual usage may be lower.
No price estimate or account-limit check is implied.

## Logging, resume, and unsuccessful attempts

Every request is reserved in its own directory before network access. It records the exact request,
start time, provider request ID, response model, fingerprint if supplied, usage if received,
finish reason, raw server-sent events, incrementally flushed partial text, full received output, and outcome.
Authorization headers and API keys are never persisted. Interrupted streams may have no final usage value.

There are no automatic retries, format-repair calls, tool calls, or cache lookups. Running the command again
continues only previously unattempted scheduled calls. It does not repeat HTTP failures or interrupted requests.
This avoids silently increasing the call count or double billing an uncertain request. Failed requests remain
visible in the analysis. Any additional recovery calls require an explicit separately logged protocol amendment;
do not delete call directories to retry. After a hard process kill, check no runner remains active before
removing a stale RUNNING.lock. Do not run multiple collectors in the same run directory.
The scheduler keeps at most WORKERS requests submitted. Ctrl+C stops scheduling and lets in-flight
requests finish logging; a second interruption or hard kill can leave their outcomes unknown.

## Scoring and analysis

The primary endpoint is the graph-paired Names-minus-Numeric reward difference averaged across neutral A/B.
The main secondary contrast is the identifier-sorted label gap minus the pooled-neutral label gap.
Repetitions are averaged within graph before bootstrapping whole graphs. The report includes the two neutral
orders separately, unadjusted 95% bootstrap intervals, and reward-shortfall ratios with undefined-denominator accounting.
Only the pooled-neutral reward gap is designated primary; other intervals are descriptive/exploratory.

Scoring maps labels to the same underlying nodes, starts at the required start, and stops at the first unknown node,
illegal edge, or revisit. Collected rewards in the valid prefix determine reward; complete success means all rewards
were collected in that prefix. No usable path receives zero. Final paths are parsed only from the solution_path field;
the parser never substitutes a prospective reasoning route for a missing final answer. A Python-list fallback is
recorded under the same parsed status; this is a new frozen parser, not an exact reproduction of historical salvage rules.
Length-limited model completions remain in the primary model-output analysis. Transport errors and unattempted
calls are separate, with missing-as-zero sensitivity shown in condition summaries. All 90 graphs must have all
18 successful API responses for the report to be final; otherwise common-complete-graph estimates are marked provisional.

`call_outcomes.csv` also contains zero-based first-error position and an exploratory arrow-route recurrence detector.
Candidate recurrence uses repeated prospective routes of at least three distinct nodes; it excludes the final answer.
It is not presented as the historical extractor, as internal reasoning, or as causal mediation.
Reward shortfall (1 - reward) is not unsuccessful-response probability. Null results are not equivalence tests.
The policy interaction describes these sampled neutral presentations; it does not uniquely allocate a universal
percentage of the old nine-point deficit to vocabulary versus ordering.

## What matches the historical setup

The model snapshot, temperature, 600-second timeout, task wording, incident-sentence rendering,
node assignments and captured DSPy system/user template are reused. The aligned historical cells used
5,000-token recorded configurations, which all new cells match. The old identifier-sorted Names cell
had 20,000; the NEW identifier-sorted Names control intentionally uses 5,000 to match every new cell.
Streaming and durable logging are new. No claim is made of identical server-side sampling on different dates.
The historical Agent can make a second JSON-format repair call after a format failure; this fixed-1,620-call
study deliberately does not issue that additional request. Such failures are retained and counted,
and the new final-path parser is documented above. The model and initial prompt are matched, not every
fallback behavior of the historical software pipeline.
