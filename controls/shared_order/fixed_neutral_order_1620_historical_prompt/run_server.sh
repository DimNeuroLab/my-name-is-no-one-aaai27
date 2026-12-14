#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
case "${1:-validate}" in
  validate) "$PYTHON_BIN" experiment.py validate ;;
  test) "$PYTHON_BIN" -m unittest -v test_experiment.py ;;
  dry-run) "$PYTHON_BIN" experiment.py run ;;
  run) "$PYTHON_BIN" experiment.py run --execute --workers "${WORKERS:-4}" ;;
  status) "$PYTHON_BIN" experiment.py status ;;
  analyze) "$PYTHON_BIN" analyze.py ;;
  *) echo 'Usage: bash run_server.sh {validate|test|dry-run|run|status|analyze}' >&2; exit 2 ;;
esac
