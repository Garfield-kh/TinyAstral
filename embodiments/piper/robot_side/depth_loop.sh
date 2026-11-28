#!/bin/bash
# Keep ob_depth_dump running; it exits when a camera stalls (e.g. USB re-enumeration).
# The current dumper PID is kept in depth_live/dumper.pid (used by depth_watchdog.sh). Stop with: touch depth_live/STOP
cd "$(dirname "$0")"
mkdir -p depth_live
while [ ! -f depth_live/STOP ]; do
  ./ob_depth_dump depth_live 10 >> depth_dump.log 2>&1 &
  echo $! > depth_live/dumper.pid
  wait $!
  echo "$(date '+%F %T') ob_depth_dump exited $?" >> depth_dump.log
  sleep 2
done
