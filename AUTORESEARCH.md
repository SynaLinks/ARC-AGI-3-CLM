# autoresearch

This is an experiment to have the LLM do its own research on the ARC-AGI-3
agent in this repo. The agent (`agent/my_agent.py`) is a compositional
language model that discovers a game's rules by writing Python in a sandbox,
verifies them against the recorded frames, and plans actions with them. The
research question is: what changes to the prompt, the primitives, the planner
or the agent loop make it clear more levels?

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `aug27`).
   The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current `main`.
3. **Read the in-scope files**. The repo is small. Read these for full context:
   - `README.md` — repository context and the Kaggle submission flow.
   - `scripts/play_local.py` — the harness: loads `MyAgent`, plays it against
     real games through `arc_agi`, prints the per-game result. Do not modify.
   - `agent/my_agent.py` — the file you modify. Prompt (`INSTRUCTIONS_TEMPLATE`,
     `FINAL_INSTRUCTIONS`, `MEMORY_TEMPLATE`), seeded primitives
     (`render_grid` … `plan`), the `CompositionalLanguageModel`, and `MyAgent`
     (the action loop). Constants: `MAX_ITERATIONS`, `TIMEOUT`, `MAX_LLM_CALLS`,
     `MyAgent.MAX_ACTIONS`.
   - `analyze.py` — reads the run logs and rebuilds each run: actions,
     levels, investigations, sandbox errors, submits, scorecard/replay links.
4. **Verify the environment**: `.env` must provide `ARC_API_KEY`,
   `HOSTED_VLLM_MODEL`, `HOSTED_VLLM_API_BASE` (see `.env.template`), and the
   vLLM server must answer: `curl -s $HOSTED_VLLM_API_BASE/models | head -c 300`.
   If not, tell the human to start it.
5. **Agree on the target**: which games and step budget. Default:
   `GAME=ls20,tr87,vc33,ft09` with `--max-steps 200` (200 actions per game). Always several different games, covering both control schemes:
   `ls20` (7 levels) and `tr87` (6 levels) offer only the move actions
   `[1, 2, 3, 4]`, while `vc33` (7 levels) and `ft09` (6 levels) offer only
   `ACTION6`, the click with `x`/`y`. A change that only helps one game or
   one control scheme (overfitting to its mechanics) then shows up as a loss
   on the others. A run's result is only comparable to runs with the same
   `GAME` and `STEPS`.
6. **Initialize results.tsv**: create `results.tsv` with just the header row.
   The baseline will be recorded after the first run.
7. **Confirm and go**: confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment is one run of the agent against the four target games, one
process per game in parallel, each writing its own log:

```
for g in ls20 tr87 vc33 ft09; do
  ( timeout -k 30 2h .venv/bin/python scripts/play_local.py --game $g --max-steps 200 > run_$g.log 2>&1;
    rc=$?; { [ $rc -eq 124 ] || [ $rc -eq 137 ]; } && echo '[HARNESS] timeout: killed after 2h' >> run_$g.log;
    echo "[HARNESS] exit code $rc" >> run_$g.log ) &
done; wait $GAMES
```

**Memory watchdog.** A snippet with a runaway loop (an `append` in a loop
that never advances) fills 11 GB in 40 s, faster than the sandbox timeout;
the launchers therefore start `memwatch.sh`, which kills any python process
above `LIMIT_MB` (the launchers pass 4500). The Mirage sandbox runs inside
the agent process, so the limit has to sit above the host's own growth:
~2 GB after an hour of snippets, ~3 GB on a heavy-reasoning game (tr87 was
killed at 3007 MB at 42 min under the old 3000 MB limit on 2026-08-30). A
memwatch kill ends the game with exit 137, which the launcher labels like the
budget kill: when a game goes silent before its 2h, check `memwatch.out`.
Do not launch games without it.

**Step cap is 200, time budget is 2 hours.** The binding budget is the
wall-clock one: 200 actions is a ceiling the agent rarely reaches, so what an
experiment measures is how much it achieves in two hours. A run is only
comparable to runs with the same `GAME`, the same `--max-steps` and the same
`timeout` (rows in `results.tsv` from the 45-minute era are not comparable to
2-hour rows on actions or minutes; their levels are a lower bound).

**Never run more than 4 games at once.** Each game process (agent host plus
its Mirage sandbox) takes ~0.5 GB at init and grows ~3 MB per snippet; on
2026-08-27 launching all 25 games in parallel exhausted the machine's 16 GB
and the OOM killer took the desktop down. To sweep every game use
`launch_all.sh`, which runs the same command through a bounded pool
(`MAX_PARALLEL=4` by default, 6 at the very most); at 2 hours per game a full
25-game sweep at 4-wide takes about 13 hours.

One `play_local.py` process per game, output redirected to `run_<g>.log`,
each under `timeout 2h`: the game is killed (SIGTERM; SIGINT does not stop
it, the agent sits inside its event loop) when the wall-clock budget runs
out, a `[HARNESS]` line records it, and `analyze.py` then shows it as
`killed` with the levels and actions it reached. **Every experiment therefore has the
same fixed time budget per game, 2 hours**, like a fixed training budget:
the question is how much the agent achieves inside it, and the step cap is
only a ceiling. (`make play-parallel` runs the same four games without the
time cap; do not use it for experiments.) The four processes share
the vLLM server, which batches their requests; every Synalinks module is
named after its game (`clm_ls20`, `lm_tr87`, …) so the logs stay
attributable even when they are mixed. Never `tee` or `cat` a log into your
context: each is several MB of debug blocks. Read them only through
`python analyze.py`.

**What you CAN do:**
- Modify `agent/my_agent.py` — this is the only file you edit. Everything in
  it is fair game: the prompt and hints, the memory template, which primitives
  are seeded and how they work, the planner, the verification report, the
  iteration/LLM-call/timeout budgets, how `MyAgent` handles plans, resets and
  unchanged frames.
- Modify `analyze.py` to extract more signal from a log. It is tooling, not
  the agent; a change there is never an experiment by itself.

**What you CANNOT do:**
- Modify `scripts/play_local.py`, `vendor/`, or anything under `.venv`. The
  harness, the `arc_agi` client and the `arcengine` frame format are fixed.
- Install new packages or add dependencies. `agent/my_agent.py` is spliced
  verbatim into the Kaggle notebook by `scripts/build_notebook.py`, so it
  must stay a single self-contained file that imports only what is already
  available (`synalinks`, `numpy`, `scipy`, the standard library).
- Change the model. `HOSTED_VLLM_MODEL` is the model the competition budget
  allows; prompt and code are what you tune.
- Cheat the metric: no hard-coded solutions for a specific game, no reading
  `environment_files/` from the agent, nothing that would not transfer to an
  unseen game. The competition runs on hidden games.

**The goal is simple: clear levels fast, on every game, inside the 2-hour
budget.** Three numbers, read from `python analyze.py`:

1. `levels`: total levels completed over the four games (the sum of the
   `RESULT` lines), higher is better.
2. `max`: the highest level each game ever reached, resets included (the `max`
   column of the per-game table). A game over sends the agent back to level 0,
   so `levels` alone hides progress that was made and then lost; `max` is the
   depth the agent actually got to. It is never lower than `levels`, and a run
   where `max` climbs while `levels` stays flat is one where the agent
   understands the game but keeps dying.
3. `first`: actions needed to clear the first level of each game (the `first
   level` column of the per-game table; `-` when the game was never cleared).
   Lower is better. The speed at which the agent clears the first level is
   the best single indicator of how well it discovers a game's mechanics, and
   it is comparable across games in a way total levels are not.

A change is an improvement when it does not lose levels on any game and
either clears more levels in total or clears first levels sooner (compare
the per-game `first` values, not just their sum: a change that halves one
game's first-level cost and doubles another's is not a win, it is
overfitting). Ties on levels are broken by `max` (deeper is better), then by
total actions, then by the wall-clock time of the run. Runs are capped by `STEPS` actions per game, so an agent that
dithers loses levels to the budget, not just time.

**Noise**: the agent is an LLM in a loop; two runs of the same code do not
give the same result. One run per idea is the default, but before you keep a
change that only won on a tie-breaker, or before you discard one that lost by
a single level, run it a second time. Never keep a change on one lucky run
that also made the code more complex.

**Simplicity criterion**: all else being equal, simpler is better. A small
improvement that adds ugly complexity is not worth it. Conversely, removing
something (a hint, a primitive, a whole prompt section) and getting equal or
better results is a great outcome — that's a simplification win. When
evaluating whether to keep a change, weigh the complexity cost against the
improvement magnitude. Equal levels with a shorter prompt or fewer
primitives? Keep. One more level from 80 lines of special-casing? Probably
not.

**The first run**: your very first run should always be to establish the
baseline, so you will run the agent as is.

## Output format

When a game finishes, its `play_local.py` process prints a summary like this
at the end of its `run_<g>.log`:

```
  → state=NOT_FINISHED, levels_completed=1, actions=200
========= SUMMARY =========
  ls20     levels=  1  actions=  200  state=NOT_FINISHED

Aggregate scorecard score: ...
```

Read it, and everything else, through the analyzer:

```
python analyze.py run_*.log              # combined per-game table + one block per game
python analyze.py run_ls20.log           # one game: result, timing, actions, investigations, errors, links
python analyze.py run_ls20.log --errors  # every distinct sandbox error with the snippet that raised it
python analyze.py run_ls20.log --memory  # the last MEMORY.md the agent wrote
python analyze.py run_ls20.log --reasoning
python analyze.py run_ls20.log -t 40     # the last 40 [AGENT] events
```

The `RESULT` lines give `levels`, `actions` and `state` per game, and the
per-game table below them gives, for each game, the actions and minutes
spent and the action count at which its first level was cleared. If there is
no `RESULT` line for a game the run crashed or was killed before it; `analyze.py` prints `CRASH: <exception>` when it finds a
Python traceback. The `scorecard`/`replay` links open the run on
three.arcprize.org so you can watch what the agent actually did.

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT
comma-separated — commas break in descriptions).

The TSV has a header row and 9 columns:

```
commit    levels    per_game    max_per_game    first    actions    minutes    status    description
```

1. git commit hash (short, 7 chars)
2. total levels completed over the games (e.g. 3) — use 0 for crashes
3. levels completed per game, one value per game in `GAME` order, joined with
   `/` (e.g. `1/0/2/0`; it sums to column 2) — use `-/-/-/-` for crashes.
   `analyze.py` prints this string under the TOTAL row of its table.
4. the max level reached per game, resets included, one value per game in
   `GAME` order, joined with `/` (e.g. `2/0/2/1`). Each slot is >= the same
   slot of column 3; a gap means the agent got there and then lost it to a
   game over. `analyze.py` prints this string too, right under column 3's.
5. actions to the first level, one value per game in `GAME` order, joined
   with `/`, `-` for a game that never cleared one (e.g. `37/-/-/12`) — use
   `-/-/-/-` for crashes
6. total actions used over the games (e.g. 637) — use 0 for crashes
7. wall-clock minutes of the slowest game, round to .1f (120.0 when it ran to
   the budget) — use 0.0 for crashes
8. status: `keep`, `discard`, or `crash`
9. short text description of what this experiment tried

Columns 3, 4 and 5 have one slot per game of the run's `GAME` set, so a row is
only comparable to rows with the same set; when a run uses a different set,
say so in the description.

Example:

```
commit    levels    per_game    max_per_game    first    actions    minutes    status    description
a1b2c3d    1    0/0/0/1    1/0/0/1    -/-/-/58    800    120.0    keep    baseline
b2c3d4e    3    1/0/0/2    2/1/0/2    41/-/-/49    757    120.0    keep    drop the code examples from the prompt
c3d4e5f    3    2/0/0/1    2/0/0/1    39/-/-/120    800    120.0    discard    raise MAX_ITERATIONS to 25 (ft09 first level much slower)
d4e5f6g    0    -/-/-/-    -/-/-/-    -/-/-/-    0    0.0    crash    plan over sub-frames (IndexError in verify_world_model)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/aug27`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on.
2. Tune `agent/my_agent.py` with an experimental idea by directly hacking the
   code. Before the first run of a change, check it still loads:
   `.venv/bin/python -c "import ast; ast.parse(open('agent/my_agent.py').read())"`.
3. `git commit`.
4. Run the experiment with the launch loop above (same games, `timeout` and
   `--max-steps` as the baseline, always). It blocks until the slowest game
   finishes or the budget expires.
5. Read out the results: `python analyze.py run_*.log` (combined table), then
   `python analyze.py run_<g>.log` for the game you want to look into.
6. If a game has no `RESULT` line, its process crashed. `analyze.py` shows the
   exception; if you need the trace, `grep -n -A 30 "^Traceback" run_<g>.log | tail -40`.
   Attempt a fix. If you can't get things to work after more than a few
   attempts, give up on the idea.
7. Record the results in the tsv (NOTE: do not commit `results.tsv` and do not
   commit the `run_*.log` files; they stay untracked).
8. If the result improved (no game lost a level, and more levels in total or
   first levels cleared in fewer actions; then fewer actions, then a shorter
   run), you "advance" the branch, keeping the git commit.
9. If the result is worse, you `git reset --hard` back to where you started.

The idea is that you are a completely autonomous researcher trying things
out. If they work, keep. If they don't, discard. And you're advancing the
branch so that you can iterate. If you feel like you're getting stuck in some
way, you can rewind but you should probably do this very very sparingly (if
ever).

**Timeout**: every game is capped at 2 hours by the `timeout` on the
launch command (use it exactly as written: `wait` blocks until every game
has finished or been killed), so an experiment lasts 2 hours plus startup, whatever
the agent does. A game
that ends `killed` is not a failure, it is the normal end of the budget;
its levels and actions count. Only a game with no `[AGENT]` events at all,
or a Python traceback, is a crash. To check on a run without waiting,
`python analyze.py run_*.log -t 5` works on the logs while they are being
written.

**Crashes**: if a run crashes (a Python exception in the agent, the sandbox
dying, the vLLM server going away), use your judgment: if it's something dumb
and easy to fix (a typo, a wrong dict key, an f-string brace), fix it and
re-run. If the idea itself is fundamentally broken, just skip it, log `crash`
as the status in the tsv, and move on. A run that ends with `RESULT` but many
sandbox errors did NOT crash: the errors are the agent's own snippets failing,
and the `sandbox errors` histogram from `analyze.py` is one of the best
signals for what to fix in the prompt or the primitives next.

**Where to look for ideas** — `analyze.py` tells you how the run was spent:
- many actions but no level: the world model is wrong or `is_won` is; read
  `--memory` and `--reasoning`, look at the replay.
- few actions in a long run: the agent explores in Python instead of acting;
  hints, `MAX_ITERATIONS`, the plan/probe policy.
- repeated sandbox errors of one shape: an API the agent keeps guessing wrong;
  rename it, document it in the prompt, or give it the signature the agent
  expects.
- zero memory updates: the memory instructions are not landing.
- `frame unchanged by last action, dropping N planned`: plans built on a rule
  that does not hold; the verification report or the planner.

**NEVER STOP**: once the experiment loop has begun (after the initial setup),
do NOT pause to ask the human if you should continue. Do NOT ask "should I
keep going?" or "is this a good stopping point?". The human might be asleep,
or gone from a computer and expects you to continue working *indefinitely*
until you are manually stopped. You are autonomous. If you run out of ideas,
think harder — re-read the in-scope files for new angles, read the replays of
the discarded runs, try combining previous near-misses, try more radical
changes to the prompt structure, the primitive set or the planner. The loop
runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. With
one experiment every ~2 hours, that is about 4 experiments over a night:
choose them well, and prefer ideas that address what the last run's
`analyze.py` output showed on all four games rather than on one.
The user then wakes up to experimental results, all completed by you while
they slept!
