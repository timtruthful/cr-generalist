#!/bin/bash
# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
# lines of "a b pairs battles mirror", one after the other
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
H=$(dirname "$(readlink -f "$0")"); K=$CRG_HOME/ppo/runs/pilot-kept   # the networks to compare
export PPO_REPO=${PPO_REPO:-$CRG_HOME/ppo/repo} PPO_WEIGHTS=$CRG_HOME/long-run/runs/first/weights-0023053.pt PPO_SETUP=${PPO_SETUP:?a setup folder made by ppo/run.sh} PPO_OUT=$CRG_HOME/ppo/duels PPO_MORE="--ro-bind $K /kept --ro-bind $H /scripts"; mkdir -p "$PPO_OUT"
while read -r L line; do   # the first word is the lean of a
  echo "# $line, $(date +%T)"; "$H/../ppo/sandbox.sh" --gpu env BASE=/ours/weights-0023053.pt SEED=${SEED:-5} LEAN=${L:-0} EXCHANGE=${EXCHANGE:-} python /scripts/duel.py $line 2>&1 | grep --line-buffered -v Warning; done
