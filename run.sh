#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash run.sh {impute|correct|pipeline|all} [dataset] [run.py options]'
    echo 'Datasets: all (default), amide, bioheart'
    echo 'Default device: cuda:0 (first visible GPU). For CPU use --device cpu.'
    echo 'Example: bash run.sh all --five-seeds'
}

case "${1:-}" in
    impute|correct|pipeline|all) task=$1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
shift

if [[ $# -eq 0 || $1 == -* ]]; then
    set -- all "$@"
fi
exec python "$(dirname -- "$0")/run.py" "$task" "$@"
