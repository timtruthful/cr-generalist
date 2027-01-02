#!/bin/bash
# History, not maintained: see docs/runs/2026-12-31-towerbench.md
# usage: sandbox.sh [--gpu] [--old] <cmd...>    No network, empty environment, no home, everything read-only but /out.
# --old: our own game version (crforge 1f4243c4, data 16.635.8) instead of TowerBench's.
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
# $B holds TowerBench's own versions: src/crforge, src/towerbench-eval, src/cr-generalist (this repository with card-table-fix.diff), crforge-cache/tables,
# tbcache (the tool's cache with the board and the bots), ours (our weights and the card table made by cards.py), games (a few recorded ones), out.
B=$CRG_HOME/towerbench; H=$(dirname "$(readlink -f "$0")")
DEV=(--setenv CUDA_VISIBLE_DEVICES "" --setenv TOWERBENCH_TORCH_DEVICE cpu --setenv TB_OURS_DEVICE cpu); PP=
CRF=$B/src/crforge; TAB=$B/crforge-cache/tables; VER=17.456.261213; CT=$B/ours/card_table-17.456.261213.npz
while :; do case "${1:-}" in
 --gpu) shift; PP=/opt/ort:; DEV=(--dev-bind /dev/dxg /dev/dxg --ro-bind /usr/lib/wsl /usr/lib/wsl --setenv LD_LIBRARY_PATH /usr/lib/wsl/lib --ro-bind "$CRG_ORT_GPU" /opt/ort --setenv TOWERBENCH_TORCH_DEVICE cuda --setenv TB_OURS_DEVICE cuda);;
 --old) shift; CRF=$CRG_CRFORGE; TAB=$CRG_TABLES; VER=16.635.8; CT=$CARD_TABLE;;
 *) break;; esac; done
[ -f "$CT" ] || CT=/dev/null
exec bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/localtime /etc/localtime --ro-bind-try /etc/alternatives /etc/alternatives \
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /dev/shm "${DEV[@]}" \
  --ro-bind "$CRG_PYTHON" /opt/py --ro-bind "$CRG_PACKAGES" /opt/sp --ro-bind "$CRG_JDK" /opt/jdk \
  --ro-bind $CRF /opt/crforge --ro-bind $TAB /tables --ro-bind "$CRG_TABLES" /oldtables --ro-bind "$CARD_TABLE" /old_card_table.npz \
  --ro-bind $B/src/towerbench-eval /opt/tb --ro-bind $B/src/cr-generalist /repo --ro-bind $B/tbcache /tbcache --ro-bind $B/ours /ours --ro-bind "$CT" /card_table.npz \
  --ro-bind "$H" /scripts --ro-bind $B/games /games --bind $B/out /out --chdir /out \
  --setenv HOME /tmp --setenv PATH /opt/py/bin:/opt/jdk/bin:/usr/bin:/usr/lib/wsl/lib --setenv JAVA_HOME /opt/jdk \
  --setenv PYTHONPATH $PP/scripts:/opt/tb:/repo:/opt/sp:/opt/crforge/python --setenv PYTHONDONTWRITEBYTECODE 1 --setenv OMP_NUM_THREADS "${THREADS:-1}" --setenv MKL_NUM_THREADS "${THREADS:-1}" \
  --setenv CRFORGE_INSTALL /opt/crforge/env/build/install/env --setenv CRFORGE_TABLES /tables/$VER --setenv TOWERBENCH_CACHE_DIR /tbcache \
  --setenv CARD_TABLE /card_table.npz --setenv TB_OURS_QUEUE "${TB_OURS_QUEUE:-as-shown}" --setenv LANG C.UTF-8 --setenv MPLCONFIGDIR /tmp "$@"
