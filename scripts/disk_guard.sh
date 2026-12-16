#!/bin/bash
# Pause a download driver while the disk runs low: SIGSTOP the driver process only (its running pull finishes,
# the next one waits), SIGCONT once space is back. Exits when the driver is gone.
# Usage (from the scratch root): bash scripts/disk_guard.sh <driver pid> [stop GB=12] [resume GB=18]
PID=$1; LO=${2:-12}; HI=${3:-18}; stopped=0
while kill -0 "$PID" 2>/dev/null; do
  free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  if [ "$stopped" = 0 ] && [ "$free" -lt "$LO" ]; then
    kill -STOP "$PID"; stopped=1; echo "$(TZ=Asia/Tokyo date +%H:%M) ${free}G free: pull driver paused"
  elif [ "$stopped" = 1 ] && [ "$free" -gt "$HI" ]; then
    kill -CONT "$PID"; stopped=0; echo "$(TZ=Asia/Tokyo date +%H:%M) ${free}G free: pull driver resumed"
  fi
  sleep 60
done
