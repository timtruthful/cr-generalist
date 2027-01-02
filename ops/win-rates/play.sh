#!/bin/bash
# Plays our network against the seven teachers and Buttercup and prints one table.
# usage: play.sh <weights file or "latest"> [opponent ...] [--pairs N] [--cpu|--gpu] [--temperature T] [--act-temperature T] [--greedy] [--table]
#   --pairs N   pairs of games per opponent in all (default 25): games already played with these weights and this rule count, so a larger N adds to them
#   --table     plays nothing, prints the table of what is there
#   Opponents: golemsmash-v1 golemsmash-v2 kylmaro plan-c royalefish-v3634 mastermind-v1 ss-babaaini buttercup. Ctrl-C loses only the games in play.
# On the CPU: one thread (THREADS=2 for two, CORE=n for another core, to run several at once), lowest priority, at most 3 GB, so that training is hardly slowed. Results: $CRG_HOME/win-rates, one folder per opponent, weights and rule.
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
H=$(dirname "$(readlink -f "$0")"); RUN=${LONG_RUN:-$CRG_HOME/long-run/runs/first}; REPO=${WR_REPO:-$(readlink -f "$H/../..")}
ALL=(golemsmash-v1 golemsmash-v2 kylmaro plan-c royalefish-v3634 mastermind-v1 ss-babaaini buttercup)
[ $# -ge 1 ] || { sed -n 2,8p "$0"; exit 2; }
W=$1; shift; PAIRS=25; DEV=cpu; WHO=(); RULE=(); TABLE=; THREADS=${THREADS:-1}
# The rule settled on in docs/runs/2026-12-31-win-rates.md.
DEFAULT=(--temperature 0 --act-temperature 1)
while [ $# -gt 0 ]; do case $1 in
  --pairs) PAIRS=$2; shift ;; --cpu) DEV=cpu ;; --gpu) DEV=cuda ;; --table) TABLE=1 ;; --greedy) RULE+=(--greedy) ;;
  --temperature|--act-temperature) RULE+=("$1" "$2"); shift ;;
  -*) echo "what is $1?"; exit 2 ;; *) [[ " ${ALL[*]} " == *" $1 "* ]] || { echo "no opponent $1; there are: ${ALL[*]}"; exit 2; }; WHO+=("$1") ;; esac; shift; done
[ ${#WHO[@]} -gt 0 ] || WHO=("${ALL[@]}"); [ ${#RULE[@]} -gt 0 ] || RULE=("${DEFAULT[@]}")
[ "$W" = latest ] && W=$(ls "$RUN"/weights-*.pt | sort | tail -1); W=$(readlink -f "$W"); [ -f "$W" ] || { echo "no weights $W"; exit 1; }
OUT=${WR_RESULTS:-$CRG_HOME/win-rates}; mkdir -p "$OUT/logs"; CFG=$OUT/logs/opponents-$DEV.toml; HOT=false; [ $DEV = cuda ] && HOT=88
sed "s/@DEVICE@/$DEV/; s/@HOT@/$HOT/" "$H/opponents.toml" > "$CFG.$$"; mv "$CFG.$$" "$CFG"
box() { WR_REPO=$REPO WR_WEIGHTS=$W WR_CONFIG=$CFG WR_OUT=$OUT "$H/sandbox.sh" "$@"; }
if [ -z "$TABLE" ]; then
  LIMIT=(nice -n 15 systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0); GPU=(--gpu)
  [ $DEV = cpu ] && { LIMIT+=(taskset -c "$([ "$THREADS" = 2 ] && echo 6,7 || echo "${CORE:-7}")"); GPU=(); }
  export WR_REPO=$REPO WR_WEIGHTS=$W WR_CONFIG=$CFG WR_OUT=$OUT
  for o in "${WHO[@]}"; do
    LOG=$OUT/logs/$(basename "$W" .pt)-$o.log; echo "$(date +%T) $o ..." >&2; t=$(date +%s)
    "${LIMIT[@]}" "$H/sandbox.sh" "${GPU[@]}" python /repo/scripts/win_rate.py /opponents.toml --opponent "$o" --weights "/ours/$(basename "$W")" --pairs "$PAIRS" \
      --device $DEV --threads "$THREADS" "${RULE[@]}" >> "$LOG" 2>&1 || echo "  $o failed: $LOG" >&2
    echo "$(date +%F\ %T) $o $(( $(date +%s) - t )) s $DEV threads=$THREADS ${RULE[*]} pairs=$PAIRS: $(grep -E '^score|no pair' "$LOG" | tail -1)" | tee -a "$OUT/logs/times.txt" >&2
  done
fi
box python /scripts/table.py /opponents.toml "/ours/$(basename "$W")" "${RULE[@]}" -- "${WHO[@]}"
