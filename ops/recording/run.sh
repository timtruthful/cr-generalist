#!/bin/bash
# History, not maintained: see docs/runs/2026-12-23-first-recording.md
# The recording runs. RUN=first or RUN=second says which (default second). usage: run.sh start [games] | pause | resume | stop | status | update <commit>
#   start   plays what is missing of the first [games] (default: the config's), in the background; it survives this terminal
#   pause   idles within seconds and leaves CPU and GPU free; resume goes on
#   stop    ends cleanly: only the games in play are lost, and start goes on from there
#   update <commit> [repo]   between runs: moves to another commit of cr-generalist and keeps the recorded games; refused if that
#           commit would plan other games than those recorded. commits.txt beside the games says which commit played when
set -euo pipefail
. "${CRG_PATHS:?the file with the paths of this computer, see ops/paths.example.sh}"
export RUN=${RUN:-second}; F=$(dirname "$(readlink -f "$0")"); B=$CRG_HOME/$RUN-recording; mkdir -p "$B"
OUT=${RUN_OUT:-$CRG_GAMES/$RUN}; CONFIG=$RUN.toml; [ $RUN = first ] && USUAL=2 || USUAL=3; PARTS=${RUN_PARTS:-$USUAL}; GPU=${RUN_GPU---gpu}
PATCH=$F/several-processes.patch; ORIGIN=https://github.com/timtruthful/cr-generalist
setup(){ cp -r "$CRG_ADAPTERS" "$1/adapters"; cp -r "$F/checks" "$F/sandbox.sh" "$F/$CONFIG" "$1/"; }
clean(){ [ "$(git -C $B/repo diff | sha256sum)" = "$(sha256sum < $B/applied.patch)" ]; }
TAG=$(echo "$OUT" | md5sum | cut -c1-8); STATE=$B/runs/$TAG; LOG=$OUT.log; mkdir -p "$STATE"
alive(){ for f in "$STATE"/*.pid; do [ -e "$f" ] || continue; p=$(cat "$f"); [ -e "/proc/$p" ] && grep -qa "part-loop" "/proc/$p/cmdline" && echo "$p"; done; true; }
case "${1:-}" in
start)
  [ -z "$(alive)" ] || { echo "already running: $(alive | tr '\n' ' ')"; exit 1; }
  [ -d "$B/repo" ] || { echo "no code in $B/repo yet: RUN=$RUN run.sh update <commit>"; exit 1; }
  clean || { echo "$B/repo was edited: it is no longer its commit plus the patch"; exit 1; }
  mkdir -p "$OUT"; rm -f "$OUT/stop" "$STATE"/*.pid
  # The adapters, the config and the sandbox are copied once, so a later edit cannot disturb a run under way.
  if [ ! -d "$STATE/setup" ]; then mkdir "$STATE/setup.new"; setup "$STATE/setup.new"; mv "$STATE/setup.new" "$STATE/setup"; fi
  echo "$(date '+%F %T') $(git -C $B/repo rev-parse HEAD) from $(find "$OUT" -name '*.npz' | wc -l) games on" >> "$OUT.commits.txt"
  for i in $(seq 0 $((PARTS - 1))); do
    SBOX_OUT=$OUT SBOX_SETUP=$STATE/setup SBOX_REPO=$B/repo setsid nohup "$0" part-loop "$i/$PARTS" "$STATE/setup/sandbox.sh" "$GPU" "/configs/$CONFIG" ${2:+--games $2} >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$STATE/$i.pid"
  done
  [ -e "$OUT/pause" ] && echo "note: it is paused; run.sh resume"; echo "started $PARTS processes, log $LOG" ;;
part-loop)   # one process; a crash is tried again, a clean end is not
  part=$2; box=$3; gpu=$4; shift 4
  for try in 1 2 3 4 5; do
    rc=0; "$box" $gpu python /repo/scripts/generate_games.py "$@" --part "$part" 2>&1 | sed -u "s#^#[$part] #" || rc=$?
    echo "[$part] $(date '+%F %T') ended with code $rc"; { [ $rc = 0 ] || [ -e "$SBOX_OUT/stop" ]; } && break; sleep 30
  done ;;
update)
  [ -z "$(alive)" ] || { echo "stop it first"; exit 1; }
  to=${2:?which commit}; mkdir -p "$OUT"; N=$B/repo.new; rm -rf "$N"; if [ -d "$B/repo" ]; then git clone -q "$B/repo" "$N"; else git clone -q "$ORIGIN" "$N"; fi; git -C "$N" fetch -q "${3:-$ORIGIN}" "$to" || git -C "$N" fetch -q "${3:-$ORIGIN}"; git -C "$N" checkout -q --detach "$(git -C "$N" rev-parse -q --verify "$to^{commit}" || echo FETCH_HEAD)"
  # The patch is left out once the commit can itself share a folder between processes.
  if grep -q '"--part"' "$N/scripts/generate_games.py"; then :; else git -C "$N" apply "$PATCH" || { echo "the patch does not fit $to: nothing changed"; exit 1; }; fi
  git -C "$N" diff > $B/applied.new; setup=$STATE/setup; [ -d "$setup" ] || { mkdir -p "$setup"; setup "$setup"; }
  if SBOX_OUT=$OUT SBOX_SETUP=$setup SBOX_REPO=$N $setup/sandbox.sh python /configs/checks/same_schedule.py "/configs/$CONFIG" /out; then
    rm -rf $B/repo.old; [ -d $B/repo ] && mv $B/repo $B/repo.old; mv "$N" $B/repo; mv $B/applied.new $B/applied.patch; echo "now at $(git -C $B/repo log --oneline -1)"
  else echo "nothing changed"; exit 1; fi ;;
pause) touch "$OUT/pause"; echo "pausing" ;;
resume) rm -f "$OUT/pause"; echo "going on" ;;
stop)
  [ -n "$(alive)" ] || { echo "not running"; exit 0; }
  touch "$OUT/stop"; for _ in $(seq 120); do [ -z "$(alive)" ] && break; sleep 1; done
  [ -z "$(alive)" ] && { rm -f "$OUT/stop"; echo "stopped"; } || { echo "still running after 2 minutes: $(alive)"; exit 1; } ;;
status)
  n=$(find "$OUT" -name '*.npz' | wc -l); echo "$n games, $(du -sh "$OUT" | cut -f1); processes: $(alive | wc -l)$([ -e "$OUT/pause" ] && echo ', paused')"; cat "$OUT"/status*.txt 2>/dev/null ;;
*) sed -n 2,8p "$0"; exit 2 ;;
esac
