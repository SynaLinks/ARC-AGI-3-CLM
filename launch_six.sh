#!/bin/bash
# Six games, 45 min each: the four AUTORESEARCH targets plus tu93 (move-only)
# and tn36 (click-only), so each control scheme has three games.
# 6 is the hard ceiling for parallelism on this 16 GB machine (see AUTORESEARCH.md).
cd "$(dirname "$0")"
./memwatch.sh > memwatch.out 2>&1 & MEMWATCH=$!
trap 'kill $MEMWATCH 2>/dev/null' EXIT
GAMES=""
for g in ls20 tr87 tu93 vc33 ft09 tn36; do
  ( timeout -k 30 45m .venv/bin/python scripts/play_local.py --game $g --max-steps 300 > run_$g.log 2>&1;
    rc=$?; { [ $rc -eq 124 ] || [ $rc -eq 137 ]; } && echo '[HARNESS] timeout: killed after 45m' >> run_$g.log;
    echo "[HARNESS] exit code $rc" >> run_$g.log ) & GAMES="$GAMES $!"
done; wait $GAMES; echo "[LAUNCH] all games finished"
