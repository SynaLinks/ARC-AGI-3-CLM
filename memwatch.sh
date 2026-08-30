#!/bin/bash
# Kill any python process whose RSS exceeds LIMIT_MB (default 3000; the 2h
# launchers pass 4500: the agent host itself, Mirage sandbox included, reaches
# 2-3 GB after an hour of snippets, and a runaway still crosses 4.5 GB in
# seconds). Runaway
# agent snippets (an infinite loop appending to a list) fill 11 GB in ~40 s,
# faster than the sandbox timeout; the kernel OOM killer then takes the desktop
# down (2026-08-27). Run alongside a launch; stop it with kill.
LIMIT_MB=${LIMIT_MB:-3000}
while true; do
  ps -eo pid,rss,comm --no-headers | awk -v lim=$((LIMIT_MB*1024)) '$3=="python" && $2>lim {print $1, int($2/1024)}' |
  while read pid mb; do
    echo "[MEMWATCH] $(date +%H:%M:%S) killed pid $pid ($mb MB, $(ps -o args= -p $pid | cut -c1-60))"
    kill -KILL $pid
  done
  sleep 2
done
