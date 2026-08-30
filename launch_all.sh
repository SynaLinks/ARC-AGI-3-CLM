#!/bin/bash
# Run every game under environment_files/, at most MAX_PARALLEL at a time.
# Each game process (agent host + Mirage sandbox) needs ~0.5 GB at init and
# grows ~3 MB per snippet; 25 at once OOM-killed a 16 GB machine (2026-08-27).
cd "$(dirname "$0")"
LIMIT_MB=${LIMIT_MB:-4500} ./memwatch.sh > memwatch.out 2>&1 & MEMWATCH=$!
trap 'kill $MEMWATCH 2>/dev/null' EXIT
GAMES=""
MAX_PARALLEL=${MAX_PARALLEL:-4}
run_game() {
  g=$1
  timeout -k 30 2h .venv/bin/python scripts/play_local.py --game $g --max-steps 200 > run_$g.log 2>&1
  rc=$?; { [ $rc -eq 124 ] || [ $rc -eq 137 ]; } && echo '[HARNESS] timeout: killed after 2h' >> run_$g.log
  echo "[HARNESS] exit code $rc" >> run_$g.log
}
for g in $(ls environment_files); do
  while [ "$(jobs -rp | wc -l)" -ge "$((MAX_PARALLEL + 1))" ]; do sleep 5; done
  run_game $g & GAMES="$GAMES $!"
done
wait $GAMES; echo "[LAUNCH] all games finished"
