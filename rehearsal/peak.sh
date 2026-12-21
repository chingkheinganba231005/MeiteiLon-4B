#!/bin/bash
# Run a command; when it ends, print its peak resident memory (largest of it and its children) and /dev/shm use.
"$@" & P=$!
peak=0
while kill -0 $P 2>/dev/null; do
  for c in $P $(pgrep -P $P); do
    h=$(awk '/VmHWM/{print $2}' /proc/$c/status 2>/dev/null)
    [ -n "$h" ] && [ "$h" -gt "$peak" ] && peak=$h
  done
  sleep 1
done
wait $P; rc=$?
echo "PEAK_RSS_MB $((peak / 1024)) SHM_MB $(du -sm /dev/shm 2>/dev/null | cut -f1) RC $rc"
exit $rc
