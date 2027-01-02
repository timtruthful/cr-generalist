#!/bin/bash
# History, not maintained: see docs/runs/2026-12-23-first-recording.md
# usage: SBOX_REPO=<cr-generalist> SBOX_OUT=<games folder> SBOX_SETUP=<folder> sandbox.sh [--gpu] <cmd...>
# No network, empty environment, no home; only /out is writable.
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
# /dev/dxg is always there: nvidia-smi needs it to read the temperature. Without --gpu, CUDA is hidden from the bots.
D=${SBOX_SETUP:-$(dirname "$(readlink -f "$0")")}   # holds adapters, scripts and the config; run.sh makes it
CU=(--setenv CUDA_VISIBLE_DEVICES ""); PP=; [ "${1:-}" = --gpu ] && { shift; CU=(--ro-bind "$CRG_ORT_GPU" /opt/ort); PP=/opt/ort:; }   # onnxruntime-gpu 1.26.0, CUDA 12
# Ctrl-C or a kill of this script asks for a clean stop; bwrap itself is out of the terminal's reach.
trap 'touch "$SBOX_OUT/stop"' INT TERM
setsid bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/localtime /etc/localtime --ro-bind-try /etc/alternatives /etc/alternatives \
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /dev/shm --dev-bind /dev/dxg /dev/dxg --ro-bind /usr/lib/wsl /usr/lib/wsl \
  --ro-bind "$CRG_PYTHON" /opt/py --ro-bind "$CRG_PACKAGES" /opt/sp --ro-bind "$CRG_JDK" /opt/jdk \
  --ro-bind "$CRG_CRFORGE" /opt/crforge --ro-bind "$CRG_TOWERBENCH" /opt/tb \
  --ro-bind "$CRG_TABLES" /tables --ro-bind "$CRG_BOTS" /bots --ro-bind "$CRG_BOT_WEIGHTS" /weights \
  --ro-bind "$CRG_NEW_BOTS" /newbots --ro-bind "$CRG_TOWERBENCH_NEW" /opt/tbnew --ro-bind "$CARD_TABLE" /card_table.npz ${SBOX_MORE:-} \
  --ro-bind "$D/adapters" /adapters --ro-bind "$D" /configs --ro-bind "${SBOX_REPO:?}" /repo --bind "${SBOX_OUT:?}" /out --chdir /out \
  --setenv HOME /tmp --setenv PATH /opt/py/bin:/opt/jdk/bin:/usr/bin:/usr/lib/wsl/lib --setenv JAVA_HOME /opt/jdk --setenv LD_LIBRARY_PATH /usr/lib/wsl/lib \
  --setenv PYTHONPATH ${PP}/repo:/opt/sp:/opt/crforge/python:/opt/tb:/adapters --setenv PYTHONDONTWRITEBYTECODE 1 "${CU[@]}" \
  --setenv CRFORGE_INSTALL /opt/crforge/env/build/install/env --setenv CRFORGE_TABLES /tables/16.635.8 \
  --setenv CARD_TABLE /card_table.npz --setenv LANG C.UTF-8 --setenv MPLCONFIGDIR /tmp "$@" &
P=$!; while kill -0 $P 2>/dev/null; do wait $P && RC=0 || RC=$?; done; exit ${RC:-0}
