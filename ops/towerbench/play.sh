#!/bin/bash
# History, not maintained: see docs/runs/2026-12-31-towerbench.md
# play.sh <cores> <gpu|cpu> <memory> <shard.py arguments...>: one match process, memory capped, never swapping
H=$(dirname "$(readlink -f "$0")"); CORES=$1 DEV=$2 MEM=$3; shift 3; G=(); [ $DEV = gpu ] && G=(--gpu)
exec systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 nice -n 5 taskset -c $CORES "$H/sandbox.sh" "${G[@]}" env ${ONNX_CUDA:+ONNX_CUDA=1} ${CAND:+CAND=$CAND} PLAY=1 python -u /scripts/shard.py "$@"
