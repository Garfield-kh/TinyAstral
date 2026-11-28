#!/bin/bash
# snapshot.sh before|after DEPTH_DIR FRAME_URL SERIAL... : write a tar of the latest colour JPEG and depth frame of
# each camera to stdout (SERIAL.jpg from FRAME_URL with {serial} substituted; SERIAL.raw, SERIAL.json and
# SERIAL.param.json from DEPTH_DIR, written by ob_depth_dump). now_ms holds the robot clock in ms, taken before or
# after the copy, so the caller can check how old each depth frame is (stamp_ms in SERIAL.json).
CLOCK=$1; DEPTH=$2; URL=$3; shift 3
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
[ "$CLOCK" = before ] && date +%s%3N > "$T/now_ms"
for s in "$@"; do
  curl -s -m3 -f -o "$T/$s.jpg" "${URL//\{serial\}/$s}"
  cp "$DEPTH/$s.raw" "$DEPTH/$s.json" "$DEPTH/$s.param.json" "$T/" 2>&-
done
[ "$CLOCK" = after ] && date +%s%3N > "$T/now_ms"
tar cf - -C "$T" .
