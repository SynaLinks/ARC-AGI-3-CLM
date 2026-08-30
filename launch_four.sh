#!/bin/bash
# The AUTORESEARCH.md experiment command: the four target games, 2 hours each.
cd "$(dirname "$0")"
LIMIT_MB=${LIMIT_MB:-4500} ./memwatch.sh > memwatch.out 2>&1 & MEMWATCH=$!
trap 'kill $MEMWATCH 2>/dev/null' EXIT
GAMES=""
for g in ls20 tr87 vc33 ft09; do
  ( timeout -k 30 2h .venv/bin/python scripts/play_local.py --game $g --max-steps 200 > run_$g.log 2>&1;
    rc=$?; { [ $rc -eq 124 ] || [ $rc -eq 137 ]; } && echo '[HARNESS] timeout: killed after 2h' >> run_$g.log;
    echo "[HARNESS] exit code $rc" >> run_$g.log ) & GAMES="$GAMES $!"
done; wait $GAMES; echo "[LAUNCH] all games finished"
