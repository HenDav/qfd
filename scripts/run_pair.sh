#!/bin/bash
# Run the stages of one pair in order, or print their commands.
#
#   scripts/run_pair.sh <pair> [stage ...]          every stage when none is named
#   scripts/run_pair.sh <pair> <stage> --list       one command per independent unit, nothing run
#
# Stages, in dependency order:
#   data head_data head sft grpo steering record plain replay overcorrection judge measures figures
#
# Environment:
#   QFD_WORK   working directory of all generated files (default ./work; ./work-smoke under SMOKE=1)
#   PY_MAIN    python of the main environment  (default: python on PATH)
#   PY_TRAIN   python of the train environment (default: PY_MAIN); runs the stages pairs.yaml assigns to it
#   DRY=1      print every command instead of running it
#   SMOKE=1    tiny settings (configs/smoke.yaml) that run every code path in minutes; uses its own QFD_WORK
#
# Each printed line is `[step] env: command`. Lines of one stage with the same step are independent units
# (shards, learning rates, steering groups): to use a cluster, submit each as its own GPU job and wait for
# a step to finish before the next. Every command reads its settings from configs/pairs.yaml.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
pair=${1:?usage: run_pair.sh <pair> [stage ...] [--list]}
shift
all="data head_data head sft grpo steering record plain replay overcorrection judge measures figures"
list=0
stages=()
for x in "$@"; do
    if [ "$x" = --list ]; then list=1; else stages+=("$x"); fi
done
[ ${#stages[@]} -gt 0 ] || read -ra stages <<< "$all"

if [ "${SMOKE:-0}" != 0 ]; then
    export QFD_SMOKE=1
    export QFD_WORK=${QFD_WORK:-$here/work-smoke}
else
    export QFD_WORK=${QFD_WORK:-$here/work}
fi
export QFD_WORK PYTHONPATH=$here${PYTHONPATH:+:$PYTHONPATH}
PY_MAIN=${PY_MAIN:-python}
PY_TRAIN=${PY_TRAIN:-$PY_MAIN}

for stage in "${stages[@]}"; do
    plan=$("$PY_MAIN" scripts/plan.py "$pair" "$stage")
    if [ "$list" = 1 ] || [ "${DRY:-0}" != 0 ]; then
        echo "# $pair: $stage"
        while IFS=$'\t' read -r step env cmd; do
            [ -n "$cmd" ] && echo "[$step] $env: $cmd"
        done <<< "$plan"
        continue
    fi
    echo "=== $pair: $stage ($(date -u +%H:%M:%S))"
    start=$SECONDS
    while IFS=$'\t' read -r step env cmd; do
        [ -n "$cmd" ] || continue
        py=$PY_MAIN
        [ "$env" = train ] && py=$PY_TRAIN
        # `python -m` and `python scripts/...` run under the environment's interpreter
        cmd=${cmd//python -m /$py -m }
        cmd=${cmd//python scripts\//$py scripts\/}
        echo "+ $cmd"
        bash -c "$cmd"
    done <<< "$plan"
    echo "=== $pair: $stage done in $((SECONDS - start)) s"
done
