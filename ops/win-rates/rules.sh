#!/bin/bash
# History, not maintained: see docs/runs/2026-12-31-win-rates.md
# Our network with one playing rule against itself at temperature 1, on one CPU. usage: rules.sh <cpu> <pairs> <rule as for win_rate.py>
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
H=$(dirname "$(readlink -f "$0")"); C=$1; P=$2; shift 2
export WR_REPO=${WR_REPO:-$(readlink -f "$H/../..")} WR_WEIGHTS=${WEIGHTS:-$CRG_HOME/long-run/runs/first/weights-0002500.pt} WR_CONFIG=$H/rules.toml WR_OUT=$CRG_HOME/win-rates/rules; mkdir -p $WR_OUT
nice -n 15 systemd-run --user --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 taskset -c $C $H/sandbox.sh python /repo/scripts/win_rate.py /opponents.toml --opponent itself-t1 --weights /ours/$(basename $WR_WEIGHTS) --pairs $P "$@"
