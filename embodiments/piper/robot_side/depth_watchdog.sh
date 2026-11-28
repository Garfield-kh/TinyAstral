#!/bin/bash
# depth_watchdog.sh [STALE_S] [SERIAL...] : restart the depth dumper when a camera's depth frame stops updating.
# Every 5 s, if DEPTH_DIR/SERIAL.json of any listed camera (default: every *.json frame file) is older than STALE_S
# seconds (default 15), the dumper process recorded by depth_loop.sh is stopped and depth_loop.sh starts a new one.
cd "$(dirname "$0")"
STALE=${1:-15}; shift
D=depth_live
while [ ! -f $D/STOP ]; do
  sleep 5
  [ -f $D/dumper.pid ] || continue
  now=$(date +%s); old=""
  if [ $# -gt 0 ]; then files=(); for s in "$@"; do files+=("$D/$s.json"); done; else files=($D/*.json); fi
  for f in "${files[@]}"; do
    case "$f" in *.param.json) continue;; esac
    [ -f "$f" ] || { old="$f"; break; }
    [ $((now - $(stat -c %Y "$f"))) -gt "$STALE" ] && { old="$f"; break; }
  done
  if [ -n "$old" ]; then
    pid=$(cat $D/dumper.pid)
    echo "$(date '+%F %T') stale $old, restarting dumper $pid" >> depth_dump.log
    kill "$pid" 2>&-
    sleep 20          # let the new dumper open the cameras before checking again
  fi
done
