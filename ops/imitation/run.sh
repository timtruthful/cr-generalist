#!/bin/bash
# History, not maintained: see docs/runs/2026-12-29-imitation.md
# The long training run: one pass over all 28,000 games at 3e-4. usage: run.sh start | pause | resume | stop | status
# start goes on from the last saved state. Going back: stop, cp state-<step>.pt state.pt in the run's folder, start.
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
# $B holds repo (the code, a checkout of this repository) and games (links to both recordings' games).
B=$CRG_HOME/long-run; R=$B/runs/first; mkdir -p $B
alive(){ [ -e $B/pid ] && p=$(cat $B/pid) && [ -e /proc/$p ] && grep -qa "run.sh" /proc/$p/cmdline; }
case "${1:-}" in
start) alive && { echo "already running"; exit 1; }; rm -f $B/stop $R/stop; setsid nohup "$0" loop >> $B/log.txt 2>&1 < /dev/null & echo $! > $B/pid; echo started ;;
loop) export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONPATH=$B/repo; cd $B/repo
  PY=$CRG_TRAIN_PYTHON
  $PY -c "import torch, cr_generalist as c; assert torch.cuda.is_available(), 'no graphics card'; assert c.__file__.startswith('$B/repo/'), c.__file__" || { echo "wrong setup"; exit 1; }
  for try in 1 2 3 4 5; do
    [ -e $B/stop ] && exit 0
    echo "$(date '+%F %T') try $try"; rc=0
    $PY scripts/train.py --device cuda --run $R --games $B/games --passes 1 --check-share 0.02 --learning-rate 3e-4 --hot-c 88 --cool-c 82 --target-c 84 || rc=$?
    echo "$(date '+%F %T') ended with code $rc"; [ -e $B/stop ] && exit 0
    grep -q finished $R/status.txt && { echo "all done"; exit 0; }; sleep 30
  done; echo "gave up"; exit 1 ;;
pause) touch $R/pause; echo pausing ;;
resume) rm -f $R/pause; echo "going on" ;;
stop) touch $B/stop $R/stop; for _ in $(seq 60); do alive || { echo stopped; exit 0; }; sleep 1; done; echo "still running"; exit 1 ;;
status) alive && echo running || echo "not running"; cat $R/status.txt 2>/dev/null; tail -2 $B/log.txt ;;
*) sed -n 2,3p "$0"; exit 2 ;;
esac
