#!/bin/bash
# History, not maintained: see docs/runs/2026-12-29-learning-rate.md
# The three learning rate tests, one after the other. usage: run.sh start | pause | resume | stop | status
# start goes on where it stopped; a finished test is skipped.
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
# $B holds repo (the code, a checkout of this repository) and games (made by pick.py).
B=$CRG_HOME/lr-test; mkdir -p $B
RATES="1.5e-4 3e-4 6e-4"; PASSES=${LR_PASSES:-1}
alive(){ [ -e $B/pid ] && p=$(cat $B/pid) && [ -e /proc/$p ] && grep -qa "run.sh" /proc/$p/cmdline; }
case "${1:-}" in
start) alive && { echo "already running"; exit 1; }; rm -f $B/stop; for r in $RATES; do mkdir -p $B/runs/lr-$r; rm -f $B/runs/lr-$r/stop; done
  setsid nohup "$0" loop >> $B/log.txt 2>&1 < /dev/null & echo $! > $B/pid; echo started ;;
loop) export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONPATH=$B/repo; cd $B/repo
  PY=$CRG_TRAIN_PYTHON   # one with CUDA: the first start used another and ran on the processor
  $PY -c "import torch, cr_generalist as c; assert torch.cuda.is_available(), 'no graphics card'; assert c.__file__.startswith('$B/repo/'), c.__file__" || { echo "wrong setup"; exit 1; }
  for r in $RATES; do
    grep -q finished $B/runs/lr-$r/status.txt 2>/dev/null && continue
    for try in 1 2 3; do
      [ -e $B/stop ] && exit 0
      echo "$(date '+%F %T') learning rate $r, try $try"; rc=0
      $PY scripts/train.py --device cuda --run $B/runs/lr-$r --games $B/games --passes $PASSES --check-share 0.05 --learning-rate $r --hot-c 88 --cool-c 82 --target-c 84 || rc=$?
      echo "$(date '+%F %T') ended with code $rc"; [ -e $B/stop ] && exit 0
      grep -q finished $B/runs/lr-$r/status.txt && break; sleep 30
    done
    grep -q finished $B/runs/lr-$r/status.txt || { echo "gave up on $r"; exit 1; }
  done; echo "$(date '+%F %T') all done" ;;
pause) for r in $RATES; do touch $B/runs/lr-$r/pause; done; echo pausing ;;
resume) rm -f $B/runs/lr-*/pause; echo "going on" ;;
stop) touch $B/stop; for r in $RATES; do touch $B/runs/lr-$r/stop; done; for _ in $(seq 60); do alive || { echo stopped; exit 0; }; sleep 1; done; echo "still running"; exit 1 ;;
status) alive && echo running || echo "not running"; for r in $RATES; do echo "$r: $(cat $B/runs/lr-$r/status.txt 2>/dev/null || echo 'not started')"; done; tail -2 $B/log.txt ;;
*) sed -n 2,3p "$0"; exit 2 ;;
esac
