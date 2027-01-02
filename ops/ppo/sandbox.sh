#!/bin/bash
# usage: PPO_REPO=<repo> PPO_WEIGHTS=<weights file> PPO_SETUP=<folder with bots.toml, ppo.toml, adapters> PPO_OUT=<folder> sandbox.sh [--gpu] <cmd...>
# No network, empty environment, no home, everything read-only but /out. Our weights file is the only thing seen of its folder.
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
H=${PPO_SETUP:-$(dirname "$(readlink -f "$0")")}
DEV=(--setenv CUDA_VISIBLE_DEVICES ""); PP=
if [ "${1:-}" = --gpu ]; then shift; PP=/opt/ort:; DEV=(--dev-bind /dev/dxg /dev/dxg --ro-bind /usr/lib/wsl /usr/lib/wsl --setenv LD_LIBRARY_PATH /usr/lib/wsl/lib --ro-bind "$CRG_ORT_GPU" /opt/ort); fi
exec bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/localtime /etc/localtime --ro-bind-try /etc/alternatives /etc/alternatives \
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /dev/shm "${DEV[@]}" \
  --ro-bind "$CRG_PYTHON" /opt/py --ro-bind "$CRG_PACKAGES" /opt/sp --ro-bind "$CRG_JDK" /opt/jdk \
  --ro-bind "$CRG_CRFORGE" /opt/crforge --ro-bind "$CRG_TOWERBENCH" /opt/tb --ro-bind "$CRG_TABLES" /tables \
  --ro-bind "$CRG_BOTS" /bots --ro-bind "$CRG_BOT_WEIGHTS" /weights --ro-bind "$CRG_NEW_BOTS" /newbots \
  --ro-bind "$CRG_TOWERBENCH_NEW" /opt/tbnew --ro-bind "$CARD_TABLE" /card_table.npz ${PPO_MORE:-} \
  --ro-bind "$H/adapters" /adapters --ro-bind "$H" /setup --ro-bind "${PPO_REPO:?}" /repo \
  --ro-bind "${PPO_WEIGHTS:?}" "/ours/$(basename "$PPO_WEIGHTS")" --bind "${PPO_OUT:?}" /out --chdir /out \
  --setenv HOME /tmp --setenv PATH /opt/py/bin:/opt/jdk/bin:/usr/bin:/usr/lib/wsl/lib --setenv JAVA_HOME /opt/jdk \
  --setenv PYTHONPATH $PP/repo:/opt/sp:/opt/crforge/python:/opt/tb:/adapters --setenv PYTHONDONTWRITEBYTECODE 1 --setenv OMP_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 \
  --setenv CRFORGE_INSTALL /opt/crforge/env/build/install/env --setenv CRFORGE_TABLES /tables/16.635.8 \
  --setenv CARD_TABLE /card_table.npz --setenv LANG C.UTF-8 --setenv MPLCONFIGDIR /tmp "$@"
