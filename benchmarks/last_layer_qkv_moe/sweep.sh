#!/usr/bin/env bash
set -euo pipefail
mode=$1
group=$2
shift 2
for round in 0 1 2; do
    case "$round" in
        0) variants=(baseline moe joint);;
        1) variants=(moe joint baseline);;
        2) variants=(joint baseline moe);;
    esac
    for variant in "${variants[@]}"; do
        if [[ $mode == graph ]]; then
            arm=C
            if [[ $variant != baseline ]]; then arm=D; fi
        else
            arm=A
            if [[ $variant != baseline ]]; then arm=B; fi
        fi
        out="../http/$group/$round/$variant"
        .venv/bin/python ../bench.py --model /model --arm "$arm" --variant "$variant" \
            --cells "$@" --warmup 32 --requests 256 --repeats 1 --output "$out"
    done
done
