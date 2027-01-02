#!/bin/bash
# The long PPO run. usage: run.sh start [--change "why"] | status | pause | resume | stop | update <commit>
#   start   starts it, or goes on from its last checkpoint, in the background; it survives this terminal. configs/ppo.toml and
#           bots.toml beside this script are read at each start; a changed ppo.toml needs --change "why", which goes into the run's record
#   status  where it stands
#   pause   idles within seconds and leaves CPU and GPU free, but keeps its memory; resume goes on
#   stop    saves and ends within about a minute; only the games in play are lost, and start goes on from there
#   update <commit> [repo]   between runs: moves its copy of the code to another commit of cr-generalist (main: the merged code)
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
H=$(dirname "$(readlink -f "$0")"); B=$CRG_HOME/ppo; ORIGIN=https://github.com/timtruthful/cr-generalist
RUN=${PPO_RUN:-$B/runs/first}; CONFIG=${PPO_CONFIG:-$H/../../configs/ppo.toml}; LOG=$RUN.log; PID=$RUN.pid; SETUP=$RUN.setup
REPO=${PPO_CODE:-$B/repo}; WEIGHTS=$CRG_HOME/long-run/runs/first/weights-0023053.pt
alive(){ [ -e "$PID" ] || return 1; p=$(cat "$PID"); [ -e "/proc/$p" ] && grep -qa "loop" "/proc/$p/cmdline"; }
case "${1:-}" in
start)
  shift; ! alive || { echo "already running: $(cat "$PID")"; exit 1; }
  [ -e "$REPO/scripts/ppo.py" ] || { echo "no code in $REPO yet: run.sh update main"; exit 1; }
  mkdir -p "$RUN"; rm -f "$RUN/stop"
  # Copied, so that a later edit cannot disturb a run under way.
  rm -rf "$SETUP"; mkdir "$SETUP"; cp -r "$CRG_ADAPTERS" "$SETUP/adapters"; cp "$H/bots.toml" "$H/sandbox.sh" "$SETUP/"; cp "$CONFIG" "$SETUP/ppo.toml"
  echo "$(date '+%F %T') start, code $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)" >> "$LOG"
  setsid nohup "$0" loop "$@" >> "$LOG" 2>&1 < /dev/null & echo $! > "$PID"
  [ -e "$RUN/pause" ] && echo "note: it is paused; run.sh resume"; echo "started, log $LOG" ;;
loop)   # a crash is tried again after a while, an end or an alarm is not
  shift; tries=0
  while :; do
    began=$(date +%s); rc=0
    PPO_REPO=$REPO PPO_WEIGHTS=$WEIGHTS PPO_SETUP=$SETUP PPO_OUT=$RUN "$SETUP/sandbox.sh" --gpu python /repo/scripts/ppo.py /setup/ppo.toml --run /out --bots /setup/bots.toml --start-from "/ours/$(basename $WEIGHTS)" "$@" || rc=$?
    echo "$(date '+%F %T') ended with code $rc"
    { [ $rc = 0 ] || [ $rc = 3 ] || [ -e "$RUN/stop" ]; } && break
    [ $(($(date +%s) - began)) -gt 3600 ] && tries=0
    tries=$((tries + 1)); [ $tries -ge 5 ] && { echo "gave up after 5 tries"; break; }
    # The reason for a change is said once, if the run got as far as noting it.
    if [ $# -gt 0 ] && grep -qF -- "${2:-}" "$RUN/record.md" 2>/dev/null; then set --; fi
    sleep 30
  done ;;
status)
  alive && echo "running$([ -e "$RUN/pause" ] && echo ', paused')" || echo "not running"
  for f in alarm.txt decision-needed.txt; do [ -e "$RUN/$f" ] && echo "$f: $(cat "$RUN/$f")"; done
  cat "$RUN/status.txt" 2>/dev/null || true; echo "last events:"; sed -n '/^## Log/,$p' "$RUN/record.md" 2>/dev/null | tail -4 | cut -c1-400 ;;
pause) touch "$RUN/pause"; echo "pausing" ;;
resume) rm -f "$RUN/pause"; echo "going on" ;;
stop)
  alive || { echo "not running"; exit 0; }
  touch "$RUN/stop"; for _ in $(seq 180); do alive || break; sleep 1; done
  alive && { echo "still running after 3 minutes: $(cat "$PID")"; exit 1; } || { rm -f "$RUN/stop"; echo "stopped"; } ;;
update)
  ! alive || { echo "stop it first"; exit 1; }
  to=${2:?which commit}; N=$REPO.new; rm -rf "$N"; git clone -q "${3:-$ORIGIN}" "$N"
  git -C "$N" checkout -q --detach "$(git -C "$N" rev-parse -q --verify "origin/$to^{commit}" || git -C "$N" rev-parse --verify "$to^{commit}")"
  [ -e "$N/scripts/ppo.py" ] || { echo "$to has no scripts/ppo.py: nothing changed"; rm -rf "$N"; exit 1; }
  rm -rf "$REPO.old"; [ -e "$REPO" ] && mv "$REPO" "$REPO.old"; mv "$N" "$REPO"; echo "now at $(git -C "$REPO" log --oneline -1)" ;;
*) sed -n 2,8p "$0"; exit 2 ;;
esac
