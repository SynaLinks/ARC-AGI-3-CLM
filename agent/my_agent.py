"""Your ARC-AGI-3 agent. This is the *only* file you should normally edit.

`scripts/build_notebook.py` splices the contents of this file into the
Kaggle submission notebook, so your local dev loop and your Kaggle
submission stay in lock-step:

    [edit my_agent.py] → [make play-local] → [make submit]

The default body below is a port of the Stochastic Goose / random_agent
sample — a known-good baseline that produces a valid submission and
proves your end-to-end pipeline works. Replace `choose_action` with your
real strategy.

Contract (enforced by the ARC-AGI-3-Agents framework):
  - Subclass `agents.agent.Agent`.
  - Class must be named `MyAgent` (the notebook's __init__.py registers it).
  - Implement `is_done(frames, latest_frame) -> bool`.
  - Implement `choose_action(frames, latest_frame) -> GameAction`.
"""

import asyncio
import logging
import os
import random
import time
import numpy as np
import warnings
from typing import Any, List, Optional

from arcengine import ActionInput, FrameData, GameAction, GameState

import ast
import builtins
import copy
import inspect
import re
import sys
import textwrap
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Literal

# litellm reads LITELLM_LOG at import time; set it before synalinks imports it.
os.environ.setdefault("LITELLM_LOG", "WARNING")
# glibc gives every thread that allocates its own 64 MB malloc arena and never
# hands freed memory in it back, so a host with ~28 threads (asyncio executor,
# sandbox I/O, httpx) sat at 1.8 GB of resident arenas after an hour while its
# Python objects totalled 14 MB (MEMTRACE, 2026-08-30). Cap the arenas before
# any thread starts; `malloc_trim` after each investigation returns the rest.
try:
    import ctypes as _ctypes
    import ctypes.util as _ctypes_util
    _LIBC = _ctypes.CDLL(_ctypes_util.find_library("c") or "libc.so.6")
    _LIBC.mallopt(-8, 2)  # M_ARENA_MAX
except Exception:  # not glibc: nothing to cap
    _LIBC = None


def malloc_trim() -> None:
    """Give freed heap pages back to the OS (all arenas, glibc >= 2.8)."""
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


import synalinks  # noqa: E402

# When run inside the ARC-AGI-3-Agents framework (locally or on Kaggle)
# the `agents` package is on sys.path, so this import resolves.
from agents.agent import Agent

synalinks.enable_logging()

def _load_dotenv() -> None:
    """Load a `.env` file so secrets stay out of the code.

    Searches this file's directory and its parents, then the CWD. Existing
    environment variables always win. Uses python-dotenv when available and
    falls back to a minimal KEY=VALUE parser so this file stays self-contained.
    """
    here = Path(__file__).resolve().parent
    candidates = [d / ".env" for d in (here, *here.parents)] + [Path.cwd() / ".env"]
    env_path = next((c for c in candidates if c.is_file()), None)
    if env_path is None:
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# Silence litellm's chatty INFO output (LITELLM_LOG is set above, before import).
for _name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "litellm", "httpx"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# Agent progress log: one `[AGENT] <time> key=value ...` line per event on
# stderr, so `analyze.py` can rebuild a run's timeline from `last_run.log`.
LOG = logging.getLogger("my_agent")
if not LOG.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[AGENT] %(asctime)s %(message)s", "%H:%M:%S"))
    LOG.addHandler(_handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False

# Ephemeral runtime state only: keep the primitive graph in RAM.
# Do not point this at a filesystem path for Kaggle submissions.
DEFAULT_GRAPH_URI = "ladybug://:memory:"
BUILTINS = set(dir(builtins))
# Names the sandbox defines for every snippet; a primitive may use them freely.
SANDBOX_GLOBALS = {"inputs"}

MEMTRACE = os.getenv("MEMTRACE", "") not in ("", "0")
MAX_ITERATIONS = 15
TIMEOUT = 120
MEMORY_FILE = "MEMORY.md"
ACTIONS = [1, 2, 3, 4, 5, 6, 7]

class GameFrames(synalinks.DataModel):
    """Planner input containing native ARC-AGI-3 frame data.

    Attributes:
        frames (List[FrameData]): Every frame shown by the game, oldest first.
            Each frame's ``action_input`` is patched with the action that
            produced it.
        latest_frame (FrameData): Frame from which the next moves will be
            played.
        available_actions (List[int]): Action ids (1-7) the game offers on
            ``latest_frame``; the plan may only use these.
        level_start (List[List[int]]): Grid the current level started on,
            what a RESET brings the game back to.
    """
    frames: List[FrameData] = synalinks.Field(
        description=(
            "Native ARC-AGI-3 FrameData history. `action_input` identifies "
            "the action that produced each frame."
        ),
    )
    latest_frame: FrameData = synalinks.Field(
        description="Native ARC-AGI-3 FrameData for the current frame.",
    )
    available_actions: List[int] = synalinks.Field(
        description=(
            "Action ids (1-7) the game offers right now; 6 is the click. "
            "Submitted actions outside this list are discarded."
        ),
    )
    level_start: List[List[int]] = synalinks.Field(
        description="64x64 grid the current level started on: the grid a RESET (id 0) returns to.",
    )


class ActionPlan(synalinks.DataModel):
    """The actions the CLM commits to play next, in order.

    Attributes:
        actions (List[ActionInput]): Actions to play, first one first, each
            the engine's own ``ActionInput`` (``id`` 1-7, ``data`` holding
            ``x``/``y`` for ACTION6). The locked ``plan`` primitive returns
            exactly this shape.
    """
    actions: List[ActionInput] = synalinks.Field(
        description="The actions to play next, in order.",
    )

################################################################################
## Prompts and templates
################################################################################

COLORMAP = (
    "Color palette (cell value → rendered color): 0=white, 1=light-grey, "
    "2=grey, 3=dark-grey, 4=charcoal, 5=black, 6=magenta, 7=pink, "
    "8=red, 9=blue, a=cyan, b=yellow, c=orange, d=maroon, e=green, "
    "f=purple. Treat them as opaque IDs; the names are just for reference."
)

MEMORY_TEMPLATE = """# Objective ledger

The one thing neither the frames nor the library can tell your next turn:
which win and loss conditions have been proposed, and which of them the
record has already killed. Nothing else belongs here. The controls and the
mechanics live in the `world_model_*` primitives and `verify_world_model`
judges them; the board lives in the frames. Describe neither.

One line per candidate, newest first under its heading, its state in the brackets:
  [ ] untested   [~] being tested   [x] ruled out   [v] confirmed
Positions are `(x=<col>, y=<row>)`, boxes `x<c0>-<c1>, y<r0>-<r1>`.

## is_won
<!-- [ ] <expression over grid> -- u=0.50. Test: <the cheapest probe that fires it>
     [~] <expression> -- plan submitted at step N, predicted win at step M
     [x] <expression> -- step N: <fired on a frame that did not clear | reached and nothing happened | missed the win frame>
     [v] <expression> -- cleared level N at step S, u=0.25
     A [x] line is never deleted or rewritten: it is what stops the next turn
     from proposing the same thing again. -->

## is_game_over
<!-- same lines, for the losing condition -->

## Levels cleared
<!-- level N -- step S, by <the one thing that did it> -->
"""

FINAL_INSTRUCTIONS = """Return the action plan to play next. The result must
have one field, `actions`: a list of `{"id": <1-7>, "data": {...}}` in play
order, ACTION6 carrying `x`/`y` in `data`. This is the output of
`plan(inputs["frames"], inputs["latest_frame"])` you computed in a snippet
and checked with `simulate_plan`, copied as is, or a sequence
`simulate_plan` predicted to WIN. Otherwise return at most ONE probe action
with a stated prediction, or an empty list (the harness then plays one
random action and investigates again). Never return any other hand-written
sequence: the harness plays it blindly and drops it at the first action
that leaves the frame unchanged."""

INSTRUCTIONS_TEMPLATE = f'''You are discovering an unknown 64x64 grid puzzle.
{COLORMAP}
Your job is to discover and encode the game's rules in these functions:
`world_model_action*`, `is_won`, and `is_game_over`.
There are no instructions: you must discover the game's mechanics, objective, and \
controls by experimenting and observing.

`is_won` is the hard one and the one that decides the run. Rules for what the
actions DO are cheap: every recorded step tests them, and `verify_world_model`
will tell you when they are right. Nothing tests what the game WANTS until a
level is actually cleared, so a run can reach a perfectly verified world model
and still never win, because `plan` has no target to search for. Treat the
objective as the thing you are looking for, and the mechanics as what you need
in order to look.

## Your memory: MEMORY.md

Each turn starts with no recollection of the previous ones. Three things
survive a turn: the frames, the primitive library, and `/MEMORY.md`. The
library already carries everything you know about the controls and the
mechanics (the `world_model_*` rules, judged every turn by
`verify_world_model`); the frames carry the board. MEMORY.md carries the one
thing neither can: the **objective ledger**, a todo list of `is_won` and
`is_game_over` candidates with their state, `[ ]` untested, `[~]` being
tested, `[x]` ruled out, `[v]` confirmed. It exists so that no turn proposes
a hypothesis an earlier turn already killed, and so that a test one turn
started is read out by the next.

Every line you write is a line the next turn has to check against the
frames before it can act on it, and it will, at about a minute a line,
because it cannot know which are still true. A fact it can recompute from
`inputs["latest_frame"]` in one snippet costs it more to read than to
recompute, so the board, the positions and the mechanics do not go in: the
frames and the `world_model_*` rules are the record of those, and a
"reference" section is one the reader has to audit anyway. The one place a
position belongs is the `Test:` clause of a `[ ]` line, which names exactly
the objects that matter. A hypothesis you have and did not write as a `[ ]`
line is lost to the next turn however well you described the board.

Read it first, with `read_memory()`. Then write the ledger line at the
moment the state changes, not at the end of the turn (a turn can be cut
off at any point). A line is one call: `update_memory("[ ] ...",
old="## is_won", append=True)` adds it under the heading and touches
nothing else; `update_memory("[x] ...", old="[ ] ...")` flips one line's
state. Never rewrite the whole file: that is how a ledger gets lost.
- you propose an objective: add its `[ ]` line, with the cheapest probe
  that would make it fire, BEFORE you start testing it. Check the `[x]`
  lines first: a candidate already there is dead, do not re-propose it in
  other words.
- you submit the plan that tests one: mark it `[~]` with the step and the
  predicted win step, so the next turn knows what to look at first.
- the record answers: `[x]` with the step and the reason (fired on a frame
  that did not clear, reached and nothing happened, missed a real win), or
  `[v]` with the level it cleared. A `[x]` line is never deleted.
- `levels_completed` went up: one line in **Levels cleared** with what did
  it, and the `[v]` on the candidate it confirms.

## Tools

- search_primitives: search for python primitives stored in your long-term memory
- read_primitives: read python primitives (including its dependencies)
- read_memory: read `/MEMORY.md`
- update_memory: `append=True` with `old="## is_won"` adds one line under that heading; `old` alone replaces that one substring; neither replaces the file
- run_python_code: run a snippet in the persistent sandbox; only printed output comes back

A TOOL IS NOT A SANDBOX PRIMITIVE, NEVER CALL THEM FROM A PYTHON SNIPPET.
You can perform multiple search at once and read the memory in the same turn.

## Primitives

Python functions ONLY defined in the sandbox; call them from snippets using `run_python_code`:

- render_grid, diff_grid, describe_grid, find_objects, background_colors: inspect a grid or a region of it
- explain_frames: summarize the recorded steps
- world_model: apply an action id to a grid with your `world_model_action*` rules
- verify_world_model: verify every recorded step against your rules and every recorded grid against `is_won`/`is_game_over`, return failures; `predicate_failures` is the `is_won`/`is_game_over` half and the one to read first; timer strips and cells wrong by a constant on every step are reported as `ignored_cells`, not failures: do not spend turns modelling them
- plan: deterministic shortest-path search over the world model (BFS over predicted grids, solved with Dijkstra); it searches for a state your `is_won` accepts, so an `is_won` that is never true turns every plan into an aimless probe
- simulate_plan: play a plan in the world model and tell whether it clears the level (`win`, `win_at`, `steps`, first `problem`); run it on every plan before you submit it
- submit: hand in the action plan and end the run

Every top-level function you define in a snippet using `run_python_code` becomes a primitive too.
Give each one a Google-style docstring (summary line, `Args:`, `Returns:`):
`search_primitives` matches on it, so an undocumented primitive is lost to
your next run.

## Discovering the objective

`is_won(grid)` is what `plan` searches for, and the rule the record judges
hardest. `verify_world_model` scores it exactly like it scores an action, in
`uncertainty["is_won"]`, and `plan` spends that number: the more uncertain the
objective, the shorter the route it will walk to reach one. So a speculative
`is_won` gets tested by a short walk rather than committed to for fifteen
actions.

One number, low is good:

- around 0.5: UNTESTED. Either it never fired on a recorded grid, or no level
  was ever cleared on the record, so there is no positive to judge it against.
  This is where every guess starts, and a pile of frames it did not fire on is
  not evidence for it: `lambda g: False` scores the same. The only thing that
  moves it is causing a win.
- above 0.5: it fires where the game does not clear a level. TOO LOOSE. Read
  `predicate_failures` for the steps it fired on and add what those grids lack.
  If instead `predicate_reliability["is_won"]["false_negatives"]` is what
  moved, a level cleared and it did not notice: TOO STRICT, drop the clause the
  win frame violates.
- below 0.3: it agreed with real wins, more than once. Not proof, but `plan`
  will now walk a long way for it.

`uncertainty["is_game_over"]` is the same number for the losing condition, and
`plan` counts it against any plan whose search had to write off a predicted
death.

The loop, every turn: read the ledger, look first at any `[~]` line (the
frames since its step are the answer to that test: mark it `[x]` or `[v]`),
set `is_won` to the best surviving candidate, run `verify_world_model`, and
if it now fires on a frame the game did not clear, write its `[x]` line
before anything else. A candidate the record just killed is dead: do not
tune it twice, propose the next one.

When you reach what looks like the goal and nothing happens, the win
depends on something `is_won` ignores: `diff_grid` the frames around the
near miss and add the region that differs.

## Hints

- Every action carries a stated hypothesis and a prediction of its result. That is one sentence of \
work, not a research project: write the prediction, play the probe, compare. The failure to avoid is \
firing a burst of actions with no prediction — not acting at all. A turn that ends with no action \
played has bought no evidence, and evidence is the only thing that ends the run.
- Do all spatial work in python using `run_python_code` to parse boards, inspect changes, locate objects, \
and count cells. Never eyeball full 64x64 boards; boards at full scale are easy to misread.
- Form explicit hypotheses about what each action does and what the goal is; test the cheapest discriminating 
check next prefer a computation to a live action submitted whenever one can separate your hypotheses. 
When evidence contradicts a hypothesis, drop it — do not lock in early.
- Test a hypothesis against the history first: `verify_world_model` checks it against every recorded \
frame for free. But the history answers only questions it already contains. The moment two hypotheses \
predict the same thing on every recorded frame, no further analysis can separate them and the only \
move left is the probe that splits them. Recognise that moment early — a second pass over frames you \
have already read is the most expensive thing you can do with a turn.
- A hypothesis you cannot separate from its rivals using the record is a hypothesis you must \
buy evidence for: play the one action that splits them. Re-deriving what the frames already showed \
is not caution, it is a wasted turn.
- ALWAYS submit `plan(inputs["frames"], inputs["latest_frame"])`: it searches your verified world model \
for the shortest path to a win, or to the nearest unseen state when no win is predicted. Before any submit run \
`simulate_plan(the_plan)`: it tells whether the plan is predicted to clear the level and in how many steps, or \
where it breaks. A hand-written submit is either a deliberate probe of ONE action whose effect is still uncertain, \
with a stated prediction, or a sequence `simulate_plan` predicts to WIN. Never hand-write a longer sequence otherwise: the harness plays a plan one action at a time and drops the rest at the first action \
that leaves the frame unchanged, which is where runs stall; `plan` never proposes such an action. If an \
action produced no change or a bad outcome, do not simply repeat it; form a new hypothesis for why the \
result would differ and update your world model before submitting again.
- ACTION1-ACTION5 are abstract inputs (often up/down/left/right/interact, but verify per game). ACTION6 \
takes grid coordinates x and y (0-63, x is column, y is row). ACTION7 is often undo.
Only the ids in `inputs["available_actions"]` are playable now.
- Coordinate convention, everywhere (memory, snippets, primitives): `x` is the column, `y` is the row, `grid[y, x]` indexes a cell, and `render_grid(grid, x0, y0, x1, y1)` prints rows labelled by `y` with `x` running left to right. Always write positions as `(x=<col>, y=<row>)` and boxes as `x<col0>-<col1>, y<row0>-<row1>`; never bare `(a, b)` pairs, and never row-first.
- A full-width or full-height strip hugging a board edge that changes on most steps is a \
  timer or step budget, not gameplay; it should be tracked as a deadline, not treated as evidence an action worked.
- A background is often SEVERAL colours (a checkerboard, a floor plus a frame, a sky over ground). `find_objects` and `plan` exclude all of `background_colors(grid)` by default; check that list with `describe_grid` first, and pass `background=[...]` when it is wrong for the game.
- Coordinates come from code, never from reading a render: use `find_objects`, `np.nonzero`, `np.argwhere` or `diff_grid` to get x/y and bboxes. Counting characters in a `render_grid` row to find a column is slow and error-prone; a render is only for a quick look at a region you have already located numerically.
- The first level of a game is the easiest one, don't over complicate it. Once you understand the game mechanics
and verified them with `verify_world_model` commit a final plan to finish the level.
- Budget: spend at most the first third of your turns before the first probe is played. A model that
is still being refined at two thirds is a model that will never be used; play the best plan you have,
and let the frame it returns correct you.
- Every recorded transition is evidence: verify your rules against all of them. If a level was ever cleared in the history, that win frame is ground truth for `is_won`: find it first (`levels_completed` going up) — before modelling the actions.
- Frames are plain dicts, always read through `inputs`: `inputs["frames"]` (oldest first), `inputs["latest_frame"]`, `inputs["available_actions"]`. There is no bare `frames` or `latest_frame` name. A frame's `"frame"` field is a LIST of sub-frames (shape `(n, 64, 64)`), never a grid: the current grid is `frame["frame"][-1]`. Several sub-frames mean an ANIMATION, nothing more: a level clear plays one, but so does a death, a failed attempt or a level restart. The only win signals are `levels_completed` going up or `state == "WIN"`; on such a frame the grid the level was cleared on is `frame["frame"][0]`. An animation after which `levels_completed` is unchanged and the level is presented again from its start is a LOSS or a restart: the sequence you played was wrong, never conclude that the fields are unreliable. A frame dict looks like \
`{{"frame": [<64x64 grid>, ...], "state": "NOT_FINISHED", "levels_completed": 0, "action_input": {{"id": 3, "data": {{}}}}, "available_actions": [1, 2, 3, 4]}}`; \
`action_input` is the action that PRODUCED the frame (`id` 0 is RESET, ACTION6 carries `x`/`y` in `data`). \
RESET (`id` 0) is a submittable action that restarts the current level on `inputs["level_start"]` for the cost of one action (`world_model_action0`), except that a RESET with nothing played since the level started, or after a WIN, restarts the whole game from level 1. \
Cast NumPy scalars with `int(...)` before `%d`/`str` formatting.
- Submit from a snippet: `submit(result=plan(inputs["frames"], inputs["latest_frame"]))`, or a single-action probe \
`submit(result={{"actions": [{{"id": 6, "data": {{"x": 12, "y": 40}}}}]}})`.

Constraints: 
- Empty snippets do nothing; the sandbox has no network or package installation; 
- Use the standard library, numpy, and provided primitives, include imports inside the top-level primitives\
  to keep them self-contained.
- You have {{max_iterations}} turns budget to submit a plan.
- Keep the last 4 turns to submit the plan and update your memory!
'''

################################################################################
## Primitives library as dependency graph
################################################################################

class PrimitiveStatus(str, Enum):
    DEFINED = "defined"
    VERIFIED = "verified"
    LOCKED = "locked"


class Primitive(synalinks.Entity):
    """Reusable Python primitive stored as a graph entity.

    Attributes:
        label (Literal["Primitive"]): Graph label for primitive nodes.
        name (str): Primitive name and primary key.
        signature (str): Function signature extracted from source.
        docstring (str): Function docstring used for search and inspection.
        source (str): Self-contained source code, including required imports.
        status (PrimitiveStatus): Lifecycle state controlling verification and
            mutability.
    """
    label: Literal["Primitive"] = "Primitive"
    name: str = synalinks.Field(
        description="The primitive name, the node's primary key.",
    )
    signature: str = synalinks.Field(
        description="The primitive signature, e.g. `def add(a: int, b: int) -> int:`.",
    )
    docstring: str = synalinks.Field(
        default="",
        description="The primitive docstring: what it does, for whom, with what units.",
    )
    source: str = synalinks.Field(
        default="",
        description="The primitive's source, with the imports it needs.",
    )
    status: PrimitiveStatus = synalinks.Field(
        default=PrimitiveStatus.DEFINED,
        description=(
            "'defined' (implemented), 'verified' (implemented and executed "
            "successfully) or 'locked' (verified and frozen: rewrites and deletes are "
            "refused)."
        ),
    )

class DependsOn(synalinks.Relation):
    """Call dependency relation between two primitives.

    Attributes:
        label (Literal["DependsOn"]): Graph label for dependency edges.
        subj (Primitive): Caller primitive.
        obj (Primitive): Callee primitive.
    """
    label: Literal["DependsOn"] = "DependsOn"
    subj: Primitive
    obj: Primitive


Primitive.model_rebuild()
DependsOn.model_rebuild()

PRIMITIVES = {}


def primitive(func=None, *, status="verified"):
    """Registers a hand-written function as a seed primitive.

    The decorated function is returned unchanged. The decorator records its
    source, without the decorator line, and the top-level imports from its
    module in ``PRIMITIVES``. ``DependencyGraph.seed_library`` later persists
    that registry into the graph.

    Seed primitives should be general, self-contained, and preferably
    documented, because primitive search matches names and docstrings.

    Args:
        func (Callable | None): Function to register. When omitted, returns a
            decorator.
        status (str | PrimitiveStatus): Initial primitive status. Use
            ``"verified"`` for tested seeds, ``"defined"`` for untested seeds,
            and ``"locked"`` for verified seeds that must not be rewritten.

    Returns:
        Callable: The original function, or a decorator when ``func`` is
        omitted.
    """

    def register(func):
        source = textwrap.dedent(inspect.getsource(func))
        body = ast.parse(source).body[0]
        imports = []
        module = sys.modules.get(func.__module__)
        try:
            module_source = inspect.getsource(module)
            lines = module_source.splitlines()
            imports = [
                "\n".join(lines[node.lineno - 1:node.end_lineno]).rstrip()
                for node in ast.parse(module_source).body
                if isinstance(node, (ast.Import, ast.ImportFrom))
            ]
        except (OSError, TypeError, SyntaxError):
            pass
        PRIMITIVES[func.__name__] = {
            "source": "\n".join(source.splitlines()[body.lineno - 1:]).rstrip(),
            "imports": imports,
            "status": PrimitiveStatus(status),
        }
        return func

    return register if func is None else register(func)


class DependencyGraph:
    """Provides CRUD access to Python primitives and dependency edges.

    Args:
        knowledge_base (synalinks.KnowledgeBase | None): Optional Synalinks
            knowledge base to use directly.
        graph_uri (str): Graph storage URI used when creating a knowledge base.
        wipe_on_start (bool): Whether to wipe the graph when creating a
            knowledge base.
    """

    def __init__(
        self, *, knowledge_base=None, graph_uri=DEFAULT_GRAPH_URI, wipe_on_start=False
    ):
        if (
            knowledge_base is None
            and graph_uri.startswith("ladybug://")
            and graph_uri != "ladybug://:memory:"
        ):
            # Ladybug opens file-backed graphs but does not create their directory.
            Path(graph_uri[len("ladybug://"):]).parent.mkdir(parents=True, exist_ok=True)
        self.knowledge_base = knowledge_base or synalinks.KnowledgeBase(
            graph_uri=graph_uri,
            entity_models=[Primitive],
            relation_models=[DependsOn],
            wipe_on_start=wipe_on_start,
            name="primitives_library",
        )
        self.knowledge_base._require_graph_adapter()

    async def seed_library(self, registry=None, *, overwrite=False):
        """Seeds the graph with registered primitives.

        Seed primitives are written as one program, with imports before
        function definitions, so seeds can depend on each other. Existing
        primitives are kept by default to avoid undoing runtime repairs. Locked
        seeds are refreshed when their stored source differs from the registry.

        Args:
            registry (Mapping[str, dict] | None): Mapping of primitive names to
                seed entries. Defaults to the global ``PRIMITIVES`` registry.
            overwrite (bool): Whether to rewrite existing primitives from the
                registry.

        Returns:
            dict: A dictionary with operation status, seeded names, kept names,
            and any refused definitions.
        """
        registry = PRIMITIVES if registry is None else registry
        if not registry:
            return {"ok": True, "seeded": [], "kept": []}
        found = await self.knowledge_base.get_entity(list(registry), label="Primitive")
        stored_source = {}
        for name, entity in zip(registry, found):
            source = (entity or {}).get("source") or ""
            stored_source[name] = source[source.find("def "):] if "def " in source else None
        known = {name for name, source in stored_source.items() if source is not None}
        fresh = {
            name: entry for name, entry in registry.items()
            if overwrite or name not in known or (
                entry["status"] == PrimitiveStatus.LOCKED
                and stored_source[name] != entry["source"]
            )
        }
        kept = sorted(set(registry) - set(fresh))
        if not fresh:
            return {"ok": True, "seeded": [], "kept": kept}
        imports = dict.fromkeys(
            statement for entry in fresh.values() for statement in entry["imports"]
        )
        program = "\n".join(
            [*imports, "", *(entry["source"] + "\n" for entry in fresh.values())]
        )
        written = await self.update_primitives(program, allow_locked=True)
        if not written["ok"]:
            return {"ok": False, "error": written["error"], "kept": kept}
        stored = set(written["stored"])
        await self.verify_primitives([
            name for name, entry in fresh.items()
            if name in stored and entry["status"] == PrimitiveStatus.VERIFIED
        ])
        await self.lock_primitives([
            name for name, entry in fresh.items()
            if name in stored and entry["status"] == PrimitiveStatus.LOCKED
        ])
        return {
            "ok": True,
            "seeded": sorted(fresh),
            "kept": kept,
            "refused": written["refused"],
        }

    async def update_primitives(self, program, *, allow_locked=False):
        """Upserts top-level functions from a Python program.

        Only top-level function definitions and the imports they reference are
        stored. Other top-level statements are ignored. Stored dependency edges
        are rewired to match the accepted function bodies.

        Args:
            program (str): Python source containing primitive definitions.
            allow_locked (bool): Whether locked primitives may be rewritten.

        Returns:
            dict: A dictionary containing ``ok``, stored primitive names, and
            refused definitions, or an error for invalid source.
        """
        text = program.strip("\n")
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            return {
                "ok": False,
                "error": (
                    f"SyntaxError at line {exc.lineno}, column {exc.offset}: {exc.msg}"
                ),
            }
        lines = text.splitlines()
        imports, defs = {}, []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.append(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.update(dict.fromkeys(
                    (a.asname or a.name.split(".")[0] for a in node.names),
                    "\n".join(lines[node.lineno - 1:node.end_lineno]).rstrip(),
                ))
        if not defs:
            return {"ok": True, "stored": [], "refused": {}}
        duplicates = sorted(
            name
            for name, count in Counter(node.name for node in defs).items()
            if count > 1
        )
        if duplicates:
            return {
                "ok": False,
                "error": f"{duplicates} defined more than once. One primitive per name.",
            }
        private = next((node.name for node in defs if node.name.startswith("_")), None)
        if private is not None:
            return {
                "ok": False,
                "error": (
                    "Primitive names must not start with an underscore "
                    f"(got {private!r})."
                ),
            }

        analyses = []
        for node in defs:
            bound, loads, attribute_bases = BUILTINS | {node.name}, [], set()
            for child in ast.walk(node):
                kind = type(child)
                if kind is ast.Name:
                    if type(child.ctx) is ast.Load:
                        loads.append(child)
                    else:
                        bound.add(child.id)
                elif kind is ast.Attribute:
                    if type(child.value) is ast.Name:
                        attribute_bases.add(id(child.value))
                elif kind is ast.arguments:
                    args = [*child.posonlyargs, *child.args, *child.kwonlyargs,
                            *filter(None, (child.vararg, child.kwarg))]
                    bound |= {a.arg for a in args}
                elif kind in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef):
                    bound.add(child.name)
                elif kind in (ast.Import, ast.ImportFrom):
                    bound |= {a.asname or a.name.split(".")[0] for a in child.names}
                elif kind is ast.ExceptHandler and child.name:
                    bound.add(child.name)
                elif kind in (ast.MatchAs, ast.MatchStar) and child.name:
                    bound.add(child.name)
                elif kind is ast.MatchMapping and child.rest:
                    bound.add(child.rest)
            free = {}
            for load in loads:
                if load.id not in bound:
                    free[load.id] = (
                        free.get(load.id, False) or id(load) not in attribute_bases
                    )
            needed = list(dict.fromkeys(imports[n] for n in free if n in imports))
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            source = "\n".join(lines[start - 1:node.end_lineno]).rstrip()
            clone = copy.copy(node)
            clone.decorator_list, clone.body = [], [ast.Expr(ast.Constant(...))]
            analyses.append({
                "name": node.name,
                "signature": ast.unparse(clone).splitlines()[0].strip(),
                "docstring": ast.get_docstring(node) or "",
                "source": "\n".join([*needed, "", source]) if needed else source,
                "references": [
                    n for n, bare in free.items() if bare and n not in imports
                ],
            })

        references = list(dict.fromkeys(
            reference for analysis in analyses for reference in analysis["references"]
        ))
        wanted = list(dict.fromkeys(
            [*(analysis["name"] for analysis in analyses), *references]
        ))
        found = await self.knowledge_base.get_entity(wanted, label="Primitive")
        existing = {
            name: entity.get_json()
            for name, entity in zip(wanted, found)
            if entity is not None
        }

        defined = {analysis["name"] for analysis in analyses}
        internal_callers, unresolved, blocked = {}, {}, {}
        for analysis in analyses:
            name = analysis["name"]
            unresolved[name] = {
                reference for reference in analysis["references"]
                if reference not in existing and reference not in defined
                and reference not in SANDBOX_GLOBALS
            }
            blocked[name] = set()
            for reference in analysis["references"]:
                if reference in defined and reference != name:
                    internal_callers.setdefault(reference, []).append(name)
        refused = {
            name: (
                "locked: this primitive is frozen and cannot be rewritten. "
                "Build on it under a new name."
            )
            for name in defined
            if not allow_locked
            and existing.get(name, {}).get("status") == PrimitiveStatus.LOCKED
        }
        queue = list(dict.fromkeys([
            *refused,
            *(name for name in defined if unresolved[name]),
        ]))
        while queue:
            name = queue.pop(0)
            if name not in refused:
                reasons = []
                if unresolved[name]:
                    reasons.append(
                        f"uses {sorted(unresolved[name])}, which are neither its "
                        "parameters, nor imports it makes, nor primitives. A stored "
                        "primitive is preloaded on its own and sees nothing else: pass "
                        "these in as parameters, or define them inside it."
                    )
                if blocked[name]:
                    reasons.append(
                        f"depends on {sorted(blocked[name])}, whose definitions in "
                        "this update were not stored."
                    )
                refused[name] = " ".join(reasons)
            for caller in internal_callers.get(name, []):
                if caller not in refused:
                    blocked[caller].add(name)
                    queue.append(caller)
        analyses = [a for a in analyses if a["name"] not in refused]
        names = [analysis["name"] for analysis in analyses]
        if not names:
            return {"ok": True, "stored": [], "refused": refused}

        primitives = {
            analysis["name"]: Primitive(
                name=analysis["name"],
                signature=analysis["signature"],
                docstring=analysis["docstring"],
                source=analysis["source"],
                status=PrimitiveStatus.DEFINED,
            )
            for analysis in analyses
        }
        await self.knowledge_base.update_entities(list(primitives.values()))

        await self.knowledge_base.cypher(
            "MATCH (s:Primitive)-[r:DependsOn]->(:Primitive) "
            "WHERE s.name IN $names DELETE r",
            params={"names": names},
            read_only=False,
        )
        relations = [
            DependsOn(
                subj=primitives[analysis["name"]],
                obj=primitives.get(reference) or Primitive(**existing[reference]),
            )
            for analysis in analyses
            for reference in analysis["references"]
            if reference not in SANDBOX_GLOBALS
        ]
        if relations:
            await self.knowledge_base.update_relations(relations)
        return {"ok": True, "stored": names, "refused": refused}

    async def search_primitives(self, *, pattern="", limit=20):
        """Searches primitives by name or docstring.

        Args:
            pattern (str): Case-insensitive regular expression. Empty lists all
                primitives up to ``limit``.
            limit (int): Maximum number of results.

        Returns:
            list[dict[str, str]]: A list of dictionaries containing primitive
            names and docstrings.

        Raises:
            ValueError: If ``pattern`` is not a valid regular expression.
        """
        limit = max(1, limit)
        if pattern.strip():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid pattern: {exc}") from exc
            hits = await self.knowledge_base.entity_regex_search(
                f"[\\s\\S]*(?:{pattern})[\\s\\S]*",
                label="Primitive",
                fields=["name", "docstring"],
                case_sensitive=False,
                k=limit,
            )
            rows = sorted((hit["node"] for hit in hits), key=lambda row: row["name"])
        else:
            rows = await self.knowledge_base.cypher(
                "MATCH (n:Primitive) RETURN n.name AS name, n.docstring AS docstring "
                f"ORDER BY n.name LIMIT {limit}"
            )
        return [{"name": row["name"], "docstring": row["docstring"]} for row in rows]

    async def read_primitives(self, names):
        """Reads primitives as one dependency-ordered Python program.

        Args:
            names (Iterable[str]): Primitive names to read. An empty iterable
                reads all known primitives.

        Returns:
            dict: ``"program"`` with the source for the requested primitives,
            dependencies before callers, plus the included names in that same
            order under ``"verified"`` and ``"locked"``. Requested names the
            library does not hold are listed under ``"unknown"``.
        """
        rows, status = {}, {}
        for row in await self.knowledge_base.cypher(
            "MATCH (n:Primitive) RETURN n.name AS name, n.source AS source, "
            "n.status AS status"
        ):
            rows[row["name"]], status[row["name"]] = row["source"], row["status"]
        dependencies = {}
        for edge in await self.knowledge_base.cypher(
            "MATCH (s:Primitive)-[:DependsOn]->(o:Primitive) "
            "RETURN s.name AS caller, o.name AS callee"
        ):
            dependencies.setdefault(edge["caller"], []).append(edge["callee"])
        known = set(rows)
        order, seen = [], set()

        def visit(name):
            if name in seen or name not in known:
                return
            seen.add(name)
            for callee in sorted(dependencies.get(name, [])):
                visit(callee)
            order.append(name)

        for name in names or sorted(known):
            visit(name)
        return {
            "program": "\n\n".join(rows[name] for name in order if rows[name]),
            "verified": [n for n in order if status[n] == PrimitiveStatus.VERIFIED],
            "locked": [n for n in order if status[n] == PrimitiveStatus.LOCKED],
            "unknown": [n for n in names if n not in known],
        }

    async def verify_primitives(self, names, *, follow_dependencies=False):
        """Promotes primitives to verified status.

        Args:
            names (Iterable[str]): Primitive names to verify.
            follow_dependencies (bool): Whether to also verify dependency
                closure.

        Returns:
            dict: A dictionary containing found targets and newly promoted
            names.
        """
        targets = list(dict.fromkeys(names))
        if not targets:
            return {"targets": [], "promoted": []}
        if follow_dependencies:
            known = {
                row["name"]
                for row in await self.knowledge_base.cypher(
                    "MATCH (n:Primitive) RETURN n.name AS name"
                )
            }
            dependencies = {}
            for edge in await self.knowledge_base.cypher(
                "MATCH (s:Primitive)-[:DependsOn]->(o:Primitive) "
                "RETURN s.name AS caller, o.name AS callee"
            ):
                dependencies.setdefault(edge["caller"], []).append(edge["callee"])
            order, seen = [], set()

            def visit(name):
                if name in seen or name not in known:
                    return
                seen.add(name)
                for callee in sorted(dependencies.get(name, [])):
                    visit(callee)
                order.append(name)

            for name in targets:
                visit(name)
            targets = order
            if not targets:
                return {"targets": [], "promoted": []}
        found = await self.knowledge_base.get_entity(targets, label="Primitive")
        records = [entity.get_json() for entity in found if entity is not None]
        stale = [r for r in records if r["status"] == PrimitiveStatus.DEFINED]
        if stale:
            await self.knowledge_base.update_entities([
                Primitive(**{**record, "status": PrimitiveStatus.VERIFIED})
                for record in stale
            ])
        return {
            "targets": sorted(record["name"] for record in records),
            "promoted": sorted(record["name"] for record in stale),
        }

    async def verify_snippet(self, code):
        """Verifies primitives actually called by an executed snippet.

        Only direct name calls count. References such as ``print(render)`` are
        ignored, as are calls inside function, class, or lambda bodies. Call
        this only after the snippet has run without error.

        Args:
            code (str): Executed Python snippet to inspect.

        Returns:
            dict: The result of verifying called primitives and their
            dependencies.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return {"targets": [], "promoted": []}
        stack, called = [tree], set()
        while stack:
            for node in ast.iter_child_nodes(stack.pop()):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    called.add(node.func.id)
                if not isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
                ):
                    stack.append(node)
        return await self.verify_primitives(sorted(called), follow_dependencies=True)

    async def lock_primitives(self, names):
        """Locks primitives against rewrite and ordinary deletion.

        Args:
            names (Iterable[str]): Primitive names to lock.

        Returns:
            dict: A dictionary containing found targets, newly locked names,
            and unknown names.
        """
        targets = list(dict.fromkeys(names))
        if not targets:
            return {"targets": [], "locked": [], "unknown": []}
        found = await self.knowledge_base.get_entity(targets, label="Primitive")
        records = [entity.get_json() for entity in found if entity is not None]
        known = {record["name"] for record in records}
        fresh = [r for r in records if r["status"] != PrimitiveStatus.LOCKED]
        if fresh:
            await self.knowledge_base.update_entities([
                Primitive(**{**record, "status": PrimitiveStatus.LOCKED})
                for record in fresh
            ])
        return {
            "targets": sorted(known),
            "locked": sorted(record["name"] for record in fresh),
            "unknown": [name for name in targets if name not in known],
        }

    async def delete_primitives(self, names, *, force=False):
        """Deletes primitives from the graph.

        Locked primitives and primitives with outside callers are refused unless
        ``force`` is true.

        Args:
            names (Iterable[str]): Primitive names to delete.
            force (bool): Whether to delete locked primitives and strand callers.

        Returns:
            list[dict]: Per-name deletion reports.
        """
        if not names:
            return []
        found = await self.knowledge_base.get_entity(list(names), label="Primitive")
        known = {name for name, entity in zip(names, found) if entity is not None}
        locked = {
            name for name, entity in zip(names, found)
            if entity is not None and entity.get("status") == PrimitiveStatus.LOCKED
        }
        dependents = {}
        for edge in await self.knowledge_base.cypher(
            "MATCH (s:Primitive)-[:DependsOn]->(o:Primitive) "
            "RETURN s.name AS caller, o.name AS callee"
        ):
            dependents.setdefault(edge["callee"], []).append(edge["caller"])
        reports = []
        for name in names:
            if name not in known:
                reports.append(
                    {"ok": False, "name": name, "error": f"Unknown primitive {name!r}."}
                )
                continue
            callers = sorted(set(dependents.get(name, [])) - set(names))
            if name in locked and not force:
                reports.append({
                    "ok": False,
                    "name": name,
                    "error": f"{name!r} is locked. Pass force=true to delete it anyway.",
                })
            elif callers and not force:
                reports.append({
                    "ok": False,
                    "name": name,
                    "error": (
                        f"{name!r} is called by {callers}. Rewrite them first, "
                        "or pass force=true."
                    ),
                })
            else:
                await self.knowledge_base.delete_entity(name, label="Primitive")
                reports.append({"ok": True, "name": name})
        return reports
    
################################################################################
## Seeded Primitives
################################################################################

@primitive(status="locked")
def render_grid(grid, x0=0, y0=0, x1=None, y1=None):
    """Render a grid region as compact hexadecimal cell IDs.

    Args:
        grid (array-like): Two-dimensional grid of colour IDs 0-15.
        x0 (int): Inclusive left column.
        y0 (int): Inclusive top row.
        x1 (int | None): Inclusive right column. Defaults to the last.
        y1 (int | None): Inclusive bottom row. Defaults to the last.

    Returns:
        str: Rows prefixed by row number, cells as ``0``-``9`` / ``a``-``f``.
    """
    import numpy as np
    grid = np.asarray(grid)
    x1 = grid.shape[1] - 1 if x1 is None else min(x1, grid.shape[1] - 1)
    y1 = grid.shape[0] - 1 if y1 is None else min(y1, grid.shape[0] - 1)
    x0, y0 = max(0, x0), max(0, y0)
    digits = "0123456789abcdef"
    return "\n".join(
        f"{y:02d} " + "".join(digits[int(v)] for v in grid[y, x0:x1 + 1])
        for y in range(y0, y1 + 1)
    )


@primitive(status="locked")
def diff_grid(grid_a, grid_b):
    """Return changed cells in the shared extent of two grids.

    Args:
        grid_a (array-like): First two-dimensional grid-like value, indexed as
            ``[y, x]``.
        grid_b (array-like): Second two-dimensional grid-like value, indexed as
            ``[y, x]``.

    Returns:
        list[tuple[int, int, int, int]]: Row-major ``(x, y, before, after)``
        tuples. Cells outside the smaller grid's extent are not compared.
    """
    import numpy as np
    a, b = np.asarray(grid_a), np.asarray(grid_b)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    return [(int(x), int(y), int(a[y, x]), int(b[y, x])) for y, x in np.argwhere(a != b)]


@primitive(status="locked")
def describe_grid(grid):
    """Summarize a grid's dimensions and colour frequencies.

    Args:
        grid (array-like): Two-dimensional grid-like value whose cells are
            colour IDs.

    Returns:
        str: Compact string containing ``<width>x<height>`` and one count per
        colour, ordered by colour ID; the colours ``background_colors``
        classes as background are marked ``(background)``.
    """
    import numpy as np
    grid = np.asarray(grid)
    values, counts = np.unique(grid, return_counts=True)
    background = set(background_colors(grid))
    return f"{grid.shape[1]}x{grid.shape[0]} grid, colours " + ", ".join(
        f"{int(v)} x{int(c)}" + (" (background)" if int(v) in background else "")
        for v, c in zip(values, counts)
    )


@primitive(status="locked")
def describe_change(before, after):
    """Summarize cell changes between two grids.

    Args:
        before (array-like): Grid state before a transition.
        after (array-like): Grid state after a transition.

    Returns:
        str: ``"no change"`` when the shared extent is equal; otherwise a
        string with the changed-cell count, bounding box, and up to six most
        frequent colour transitions.
    """
    import numpy as np
    a, b = np.asarray(before), np.asarray(after)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    ys, xs = np.nonzero(a != b)
    if not xs.size:
        return "no change"
    pairs, counts = np.unique(np.stack([a[ys, xs], b[ys, xs]], axis=1), axis=0,
                              return_counts=True)
    order = np.argsort(-counts, kind="stable")[:6]
    transitions = ", ".join(
        f"{int(pairs[i][0])}->{int(pairs[i][1])} x{int(counts[i])}" for i in order
    )
    return (
        f"{xs.size} cells changed in box ({xs.min()},{ys.min()})-({xs.max()},{ys.max()})"
        f"; colour {transitions}"
    )


@primitive(status="locked")
def explain_frames(frames, last=10, unchanged=True):
    """Render a compact transition history without printing full grids.

    Args:
        frames (list[dict]): Native ARC-AGI-3 ``FrameData`` observations.
        last (int): Number of most recent transitions to show. Pass ``0`` to
            show every transition.
        unchanged (bool): Whether to emit each unchanged transition separately.

    Returns:
        str: Newline-delimited summary beginning with the initial grid. When
        ``unchanged`` is false, unchanged transitions with no state or level
        change are folded into one final count.
    """
    shown = [frame for frame in frames if frame.get("frame")]
    if not shown:
        return "no frame with a grid yet"
    steps = list(zip(shown, shown[1:]))
    if last:
        steps = steps[-last:]
    lines = ["start: " + describe_grid((steps[0][0] if steps else shown[0])["frame"][-1])]
    skipped = 0
    for index, (previous, current) in enumerate(steps, len(shown) - len(steps)):
        action_input = current.get("action_input") or {}
        data = action_input.get("data") or {}
        action_id = int(action_input.get("id") or 0)
        action = "RESET" if action_id == 0 else f"ACTION{action_id}"
        if "x" in data:
            action += f"@{data['x']},{data['y']}"
        notes = []
        if current.get("state") != previous.get("state"):
            notes.append(f"state {previous.get('state')}->{current.get('state')}")
        if current.get("levels_completed") != previous.get("levels_completed"):
            notes.append(f"levels {previous.get('levels_completed')}->{current.get('levels_completed')}")
        change = describe_change(previous["frame"][-1], current["frame"][-1])
        if change == "no change" and not unchanged and not notes:
            skipped += 1
            continue
        lines.append(f"#{index} {action}: {change}" + "".join(f"; {n}" for n in notes))
    if skipped:
        lines.append(f"({skipped} step(s) changed nothing)")
    return "\n".join(lines)


@primitive(status="locked")
def background_color(grid, roi=None):
    """Return the most frequent colour in a grid or inclusive region.

    This is only the DOMINANT colour; use ``background_colors`` for the full
    set, since a board's background is often several colours.

    Args:
        grid (array-like): Two-dimensional grid-like value.
        roi (tuple[int, int, int, int] | None): Inclusive
            ``(x0, y0, x1, y1)``, clamped to the grid. Defaults to the whole
            grid.

    Returns:
        int: Most frequent colour ID; ``0`` for an empty grid or region.
    """
    import numpy as np
    grid = np.asarray(grid)
    if roi is not None and grid.ndim == 2:
        h, w = grid.shape
        x0, y0, x1, y1 = roi
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w - 1, int(x1)), min(h - 1, int(y1))
        if x1 < x0 or y1 < y0:
            return 0
        grid = grid[y0:y1 + 1, x0:x1 + 1]
    if grid.size == 0:
        return 0
    values, counts = np.unique(grid, return_counts=True)
    return int(values[np.argmax(counts)])


@primitive(status="locked")
def background_colors(grid, roi=None, min_share=0.2, edge_share=0.05):
    """Return every colour that behaves as background in a grid or region.

    A colour is background when it is the most frequent, when it covers
    ``min_share`` of the region, or when its largest connected area covers
    ``edge_share`` and touches two or more region edges.

    Args:
        grid (array-like): Two-dimensional grid-like value.
        roi (tuple[int, int, int, int] | None): Inclusive
            ``(x0, y0, x1, y1)``, clamped to the grid. Defaults to the whole
            grid.
        min_share (float): Share of the region above which a colour counts
            as background regardless of shape.
        edge_share (float): Share one connected area must cover, while
            touching two edges, to count as background.

    Returns:
        list[int]: Background colour IDs, most frequent first. Never empty
            for a non-empty region.
    """
    import numpy as np
    from scipy import ndimage
    grid = np.asarray(grid)
    if roi is not None and grid.ndim == 2:
        h, w = grid.shape
        x0, y0, x1, y1 = roi
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w - 1, int(x1)), min(h - 1, int(y1))
        if x1 < x0 or y1 < y0:
            return []
        grid = grid[y0:y1 + 1, x0:x1 + 1]
    if grid.size == 0:
        return []
    h, w = grid.shape
    values, counts = np.unique(grid, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    result = [int(values[order[0]])]
    for i in order[1:]:
        colour, share = int(values[i]), counts[i] / grid.size
        if share >= min_share:
            result.append(colour)
            continue
        if share < edge_share:
            continue
        labels, count = ndimage.label(grid == colour)
        if not count:
            continue
        sizes = ndimage.sum(np.ones_like(labels), labels, range(1, count + 1))
        biggest = int(np.argmax(sizes)) + 1
        if sizes[biggest - 1] / grid.size < edge_share:
            continue
        area = labels == biggest
        edges = int(area[0].any()) + int(area[-1].any()) + int(area[:, 0].any()) + int(area[:, -1].any())
        if edges >= 2:
            result.append(colour)
    return result


@primitive(status="locked")
def find_objects(grid, background=None, connectivity=4, colors=None, roi=None, color=None, merge=False):
    """Extract colour-connected components from a grid.

    Args:
        grid (array-like): Two-dimensional grid-like value.
        background (int | Iterable[int] | None): Colour(s) to exclude.
            Defaults to ``background_colors`` of the searched region, so a
            multi-colour background is excluded as a whole; pass one colour
            to keep the others as objects.
        connectivity (int): ``4`` for edge adjacency, ``8`` to include
            corners.
        colors (Iterable[int] | None): Colour IDs to retain before
            extraction.
        roi (tuple[int, int, int, int] | None): Inclusive
            ``(x0, y0, x1, y1)``; components are clipped to it. Defaults to
            the whole grid.
        color (int | None): Shorthand for ``colors=[color]``.
        merge (bool): ``True`` clusters touching non-background cells across
            colours, so a two-colour sprite is one object. Defaults to
            ``False``, one object per colour-connected component.

    Returns:
        list[dict]: Objects by decreasing size, each with ``color``,
            ``colors``, ``cells``, ``size``, inclusive ``bbox``, local
            ``mask``, ``centroid``, ``center`` and ``radius``, in full-grid
            coordinates even under ``roi``.
    """
    import numpy as np
    from scipy import ndimage
    grid = np.asarray(grid)
    if color is not None:
        colors = [int(color)] + [int(c) for c in (colors or [])]
    h, w = grid.shape
    ox, oy = 0, 0
    if roi is not None:
        x0, y0, x1, y1 = roi
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w - 1, int(x1)), min(h - 1, int(y1))
        if x1 < x0 or y1 < y0:
            return []
        grid = grid[y0:y1 + 1, x0:x1 + 1]
        ox, oy = x0, y0
    if background is None:
        background = background_colors(grid)
    background = {int(background)} if np.isscalar(background) else {int(c) for c in background}
    structure = np.ones((3, 3), dtype=bool) if connectivity == 8 else None
    keep = ~np.isin(grid, list(background))
    if colors is not None:
        keep &= np.isin(grid, [int(c) for c in colors])
    if merge:
        layers = [(None, keep)]
    else:
        layers = [(int(c), keep & (grid == c)) for c in np.unique(grid[keep])]
    objects = []
    for colour, layer in layers:
        labels, count = ndimage.label(layer, structure=structure)
        for label, box in enumerate(ndimage.find_objects(labels), 1):
            mask = labels[box] == label
            ys, xs = np.nonzero(mask)
            bbox = (box[1].start + ox, box[0].start + oy,
                    box[1].stop - 1 + ox, box[0].stop - 1 + oy)
            values, counts = np.unique(grid[box][mask], return_counts=True)
            objects.append({
                "color": int(values[np.argmax(counts)]) if colour is None else colour,
                "colors": [int(v) for v in values],
                "cells": [(int(x), int(y)) for y, x in zip(ys + bbox[1], xs + bbox[0])],
                "size": int(mask.sum()),
                "bbox": bbox,
                "mask": mask,
                "centroid": (float(xs.mean() + bbox[0]), float(ys.mean() + bbox[1])),
                "center": ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                "radius": float(np.hypot(mask.shape[1], mask.shape[0]) / 2),
            })
    return sorted(objects, key=lambda o: -o["size"])


@primitive(status="defined")
def is_won(grid):
    """Determine whether a grid shows the current level completed.

    Completion is what the frames signal with a rise in
    ``levels_completed``, or a ``"WIN"`` state on the last level.

    Args:
        grid (np.ndarray): Two-dimensional NumPy grid, recorded or predicted.

    Returns:
        bool: ``True`` exactly for level-completing grids.

    Raises:
        NotImplementedError: Until a game-specific rule is written and
            verified against recorded winning and non-winning frames.
    """
    raise NotImplementedError(
        "is_won(grid) is not written yet."
    )


@primitive(status="defined")
def is_game_over(grid):
    """Determine whether a grid is a losing state.

    A loss is what the frames signal with a ``"GAME_OVER"`` state. An edge
    strip advancing on most steps may be a timer; include it when it
    separates losing grids.

    Args:
        grid (np.ndarray): Two-dimensional NumPy grid, recorded or predicted.

    Returns:
        bool: ``True`` exactly for losing grids.

    Raises:
        NotImplementedError: Until a game-specific rule is written and
            verified against recorded losing and non-losing frames.
    """
    raise NotImplementedError(
        "is_game_over(grid) is not written yet."
    )


@primitive(status="locked")
def world_model_action0(grid):
    """Predict the grid after RESET: the current level's start grid.

    RESET restarts the current level for one action and shows
    ``inputs["level_start"]``, so this rule never needs writing. A RESET with
    nothing played since the level started, or after a WIN, restarts the
    whole game and is not modelled here.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid (ignored).

    Returns:
        np.ndarray: The level's start grid.
    """
    import numpy as np
    return np.asarray(inputs["level_start"])


@primitive(status="defined")
def world_model_action1(grid):
    """Predict the grid after ACTION1.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION1 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action1(grid) is not written yet."
    )


@primitive(status="defined")
def world_model_action2(grid):
    """Predict the grid after ACTION2.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION2 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action2(grid) is not written yet."
    )


@primitive(status="defined")
def world_model_action3(grid):
    """Predict the grid after ACTION3.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION3 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action3(grid) is not written yet."
    )


@primitive(status="defined")
def world_model_action4(grid):
    """Predict the grid after ACTION4.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION4 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action4(grid) is not written yet."
    )


@primitive(status="defined")
def world_model_action5(grid):
    """Predict the grid after ACTION5.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION5 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action5(grid) is not written yet."
    )


@primitive(status="defined")
def world_model_action6(grid, x, y):
    """Predict the grid after ACTION6, the click, at one grid coordinate.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.
        x (int): Zero-based clicked column.
        y (int): Zero-based clicked row.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION6 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action6(grid, x, y) is not written yet."
    )


@primitive(status="defined")
def world_model_action7(grid):
    """Predict the grid after ACTION7.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.

    Returns:
        np.ndarray: Complete next grid, including timer or step-budget cells.

    Raises:
        NotImplementedError: Until ACTION7 has a game-specific rule verified
            against every relevant recorded transition.
    """
    import numpy as np
    raise NotImplementedError(
        "world_model_action7(grid) is not written yet."
    )


@primitive(status="locked")
def world_model(grid, action, x=None, y=None):
    """Apply one action by id and classify the resulting state.

    Args:
        grid (np.ndarray): Current two-dimensional NumPy grid.
        action (int): Action id 1-7; ACTION6 is the click.
        x (int | None): Click column, for action 6 only.
        y (int | None): Click row, for action 6 only.

    Returns:
        dict: ``grid`` (complete predicted grid) and ``state``: ``"WIN"``,
            ``"GAME_OVER"``, ``"NOT_FINISHED"``, or ``"UNKNOWN"`` when
            neither predicate is written yet and neither fired.

    Raises:
        ValueError: Unknown action, missing click coordinates, or
            coordinates given for a non-click action.
        NotImplementedError: The action's rule is not written yet.
    """
    action = int(action)
    if action == 6:
        if x is None or y is None:
            raise ValueError("ACTION6 (click) needs both x and y")
    elif x is not None or y is not None:
        raise ValueError(f"x/y only apply to ACTION6, not to ACTION{action}")
    if action == 0:
        next_grid = world_model_action0(grid)
    elif action == 1:
        next_grid = world_model_action1(grid)
    elif action == 2:
        next_grid = world_model_action2(grid)
    elif action == 3:
        next_grid = world_model_action3(grid)
    elif action == 4:
        next_grid = world_model_action4(grid)
    elif action == 5:
        next_grid = world_model_action5(grid)
    elif action == 6:
        next_grid = world_model_action6(grid, x, y)
    elif action == 7:
        next_grid = world_model_action7(grid)
    else:
        raise ValueError(f"unknown action id {action!r}")
    won = over = None
    try:
        won = bool(is_won(next_grid))
    except NotImplementedError:
        pass
    try:
        over = bool(is_game_over(next_grid))
    except NotImplementedError:
        pass
    if won:
        state = "WIN"
    elif over:
        state = "GAME_OVER"
    elif won is None or over is None:
        state = "UNKNOWN"
    else:
        state = "NOT_FINISHED"
    return {"grid": next_grid, "state": state}


@primitive(status="locked")
def verify_world_model(frames=None, latest_frame=None):
    """Check the world model and the predicates against every recorded frame.

    Transitions are replayed with ``world_model`` from their predecessor;
    ``is_won`` and ``is_game_over`` are evaluated on the recorded grids
    themselves, so they are judged even where an action rule is missing. A
    frame counts as won when ``levels_completed`` rises or its state is
    ``"WIN"``, lost when its state is ``"GAME_OVER"``. A level-clearing frame
    is judged on its first sub-frame. Reset actions are skipped, and a rule
    raising ``NotImplementedError`` is reported as unknown, not as a failure.

    Args:
        frames (list[dict]): Frames, oldest first. Defaults to
            ``inputs["frames"]``.
        latest_frame (dict | None): Appended when not already last.

    Returns:
        dict: ``checked`` / ``passed`` / ``failed`` transition counts;
            ``failures`` (per failing step: action, up to 20 wrong cells,
            optional state pair); ``predicate_failures`` (per disagreeing
            frame: ``step``, ``predicate``, ``predicted``, ``actual``);
            ``predicate_reliability`` per predicate with ``checked``,
            ``fired``, ``positives`` (frames the game itself called a win or a
            loss), ``false_positives`` (fired where the game did not agree)
            and ``false_negatives`` (missed a real one); ``unknown``
            (unimplemented rules to their messages); ``ignored_cells`` with
            ``strip`` (a border timer band) and ``systematic`` (cells wrong
            by a constant), neither counted as failures; ``uncertainty``,
            per-action error rates ``plan`` discounts rollouts by, plus
            ``is_won`` and ``is_game_over`` scored the same way over the class
            they claim, so a predicate no frame could test sits at 0.5 rather
            than looking proven by a pile of negatives.
    """
    import numpy as np
    if frames is None:
        frames = inputs["frames"]
    frames = list(frames)
    if latest_frame is not None and (not frames or frames[-1] is not latest_frame):
        frames.append(latest_frame)
    actions = range(1, 8)
    shown = [frame for frame in frames if frame.get("frame")]
    checked, passed, failures, unknown = 0, 0, [], {}
    counts = {action: [0, 0] for action in actions}

    def truth(previous, current):
        levels = current.get("levels_completed") or 0
        before = (previous.get("levels_completed") or 0) if previous is not None else levels
        won = current.get("state") == "WIN" or levels > before
        over = current.get("state") == "GAME_OVER"
        return "WIN" if won else "GAME_OVER" if over else "NOT_FINISHED"

    predicate_failures = []
    reliability = {name: {"checked": 0, "fired": 0, "positives": 0,
                          "false_positives": 0, "false_negatives": 0}
                   for name in ("is_won", "is_game_over")}
    for index, current in enumerate(shown):
        previous = shown[index - 1] if index else None
        actual = truth(previous, current)
        grid = current["frame"][0 if actual == "WIN" else -1]
        grid = np.asarray(grid, dtype=np.int64)
        for name, predicate, positive in (
            ("is_won", is_won, "WIN"),
            ("is_game_over", is_game_over, "GAME_OVER"),
        ):
            if name in unknown:
                continue
            try:
                predicted = bool(predicate(grid))
            except NotImplementedError as exc:
                unknown[name] = str(exc)
                continue
            truth_here = actual == positive
            reliability[name]["checked"] += 1
            reliability[name]["fired"] += int(predicted)
            reliability[name]["positives"] += int(truth_here)
            if predicted != truth_here:
                reliability[name]["false_positives" if predicted else "false_negatives"] += 1
                predicate_failures.append({
                    "step": index,
                    "predicate": name,
                    "predicted": predicted,
                    "actual": truth_here,
                })

    changes = []
    for previous, current in zip(shown, shown[1:]):
        a = np.asarray(previous["frame"][-1], dtype=np.int64)
        b = np.asarray(current["frame"][0 if truth(previous, current) == "WIN" else -1], dtype=np.int64)
        if a.shape == b.shape:
            changes.append(a != b)
    strip = set()
    if len(changes) >= 3:
        stack = np.stack(changes)
        h, w, band = stack.shape[1], stack.shape[2], 3
        row_rate, col_rate = stack.any(axis=2).mean(axis=0), stack.any(axis=1).mean(axis=0)
        for r in [*range(min(band, h)), *range(max(0, h - band), h)]:
            if row_rate[r] >= 0.5:
                strip |= {(int(x), int(r)) for x in np.nonzero(stack[:, r, :].any(axis=0))[0]}
        for c in [*range(min(band, w)), *range(max(0, w - band), w)]:
            if col_rate[c] >= 0.5:
                strip |= {(int(c), int(y)) for y in np.nonzero(stack[:, :, c].any(axis=0))[0]}

    raw = []
    for index, (previous, current) in enumerate(zip(shown, shown[1:])):
        action_input = current.get("action_input") or {}
        action = int(action_input.get("id") or 0)
        if action not in counts:
            continue
        data = action_input.get("data") or {}
        before = np.asarray(previous["frame"][-1], dtype=np.int64)
        try:
            predicted = world_model(before, action, data.get("x"), data.get("y"))
        except NotImplementedError as exc:
            unknown.setdefault(action, str(exc))
            continue
        actual_state = truth(previous, current)
        after = current["frame"][0 if actual_state == "WIN" else -1]
        wrong = diff_grid(predicted["grid"], after)
        wrong_state = None
        if predicted["state"] != "UNKNOWN" and predicted["state"] != actual_state:
            wrong_state = (predicted["state"], actual_state)
        raw.append((index, action, wrong, wrong_state, predicted["grid"], after))

    failing = [set((x, y) for x, y, _, _ in wrong) for _, _, wrong, _, _, _ in raw if wrong]
    systematic = set()
    if len(failing) >= 2:
        tally = {}
        for cells in failing:
            for cell in cells:
                tally[cell] = tally.get(cell, 0) + 1
        systematic = {cell for cell, n in tally.items() if n >= 0.8 * len(failing)}
        if len(systematic) > 64:
            systematic = set()
    ignored = systematic | strip

    for index, action, wrong, wrong_state, predicted_grid, actual_grid in raw:
        checked += 1
        counts[action][0] += 1
        wrong = [cell for cell in wrong if (cell[0], cell[1]) not in ignored]
        if not wrong and wrong_state is None:
            passed += 1
            continue
        counts[action][1] += 1
        failure = {
            "step": index,
            "action": action,
            "wrong_cells": wrong[:20],
            "wrong_state": wrong_state,
        }
        failures.append(failure)
    prior = (checked - passed + 1) / (checked + 2)
    offered = {a for frame in frames for a in (frame.get("available_actions") or []) if a in counts}
    offered = offered or set(actions)
    return {
        "checked": checked,
        "passed": passed,
        "failed": checked - passed,
        "failures": failures,
        "ignored_cells": {
            "strip": sorted(strip),
            "systematic": sorted(systematic),
        },
        "predicate_failures": predicate_failures,
        "predicate_reliability": reliability,
        "unknown": unknown,
        "uncertainty": {
            **{
                action: 1.0 if action in unknown else (failed + 2 * prior) / (tested + 2)
                for action, (tested, failed) in counts.items()
                if action in offered
            },
            # A predicate is judged on the class it claims -- the frames it
            # fired on, plus the ones the game called and it missed -- never on
            # every frame: a record with no win in it is almost all negatives,
            # and over those a rule that never fires scores like the truth.
            # Laplace with a 0.5 prior, so an untested predicate lands on the
            # coin flip instead of on a pile of vacuous passes.
            **{
                name: 1.0 if name in unknown else
                (r["false_positives"] + r["false_negatives"] + 1)
                / (r["fired"] + r["false_negatives"] + 2)
                for name, r in reliability.items()
            },
        },
    }


@primitive(status="locked")
def simulate_plan(actions, latest_frame=None):
    """Play a plan in the world model and say whether it clears the level.

    Run it before submitting. The simulation stops at the first predicted
    WIN, GAME_OVER, no-op (the harness drops a plan at an action that leaves
    the frame unchanged) or unknown rule.

    Args:
        actions (list[dict] | dict): ``[{"id": <0-7>, "data": {...}}, ...]``
            or the dict ``plan`` returns.
        latest_frame (dict | None): Frame to start from. Defaults to
            ``inputs["latest_frame"]``.

    Returns:
        dict: ``win``, ``win_at`` (1-based actions to the win, or None),
            ``steps``, ``final_state``, ``problem`` (None or the reason it
            stopped), ``trajectory`` (per action: ``action``,
            ``changed_cells``, ``change``, ``state``) and ``final_grid``.
    """
    import numpy as np
    if isinstance(actions, dict):
        actions = actions.get("actions") or []
    if latest_frame is None:
        latest_frame = inputs["latest_frame"]
    grid = np.asarray(latest_frame["frame"][-1], dtype=np.int64)
    trajectory, problem, state, win_at = [], None, "NOT_FINISHED", None
    for index, planned in enumerate(actions, 1):
        action = int(planned.get("id", 0))
        data = planned.get("data") or {}
        try:
            out = world_model(grid, action, data.get("x"), data.get("y"))
        except NotImplementedError:
            problem = f"unknown rule for action {action}"
            break
        after = np.asarray(out["grid"], dtype=np.int64)
        changed = int((after != grid).sum()) if after.shape == grid.shape else -1
        state = out["state"]
        change = describe_change(grid, after)
        trajectory.append({"action": action if action != 6 else f"6@{data.get('x')},{data.get('y')}",
                           "changed_cells": changed, "change": change, "state": state})
        grid = after
        if state == "WIN":
            win_at = index
            break
        if state == "GAME_OVER":
            problem = f"GAME_OVER at action {index}"
            break
        if changed == 0:
            problem = f"no-op at action {index}: the harness drops the plan there"
            break
    return {
        "win": win_at is not None,
        "win_at": win_at,
        "steps": len(trajectory),
        "final_state": state,
        "problem": problem,
        "trajectory": trajectory,
        "final_grid": grid,
    }


@primitive(status="locked")
def plan_click_targets(grid):
    """List the ACTION6 click candidates ``plan`` expands from a grid.

    Object centroids and corners first, then a thinned sample of every
    non-background cell, then the centre, at most 128 points, in a
    deterministic order.

    Args:
        grid (np.ndarray): Two-dimensional NumPy grid.

    Returns:
        list[tuple[int, int, int]]: ``(6, x, y)`` move tuples.
    """
    import numpy as np
    h, w = grid.shape
    background = background_colors(grid)
    points = []
    try:
        objects = find_objects(grid, background=background, connectivity=8)
    except Exception:
        objects = []
    for obj in sorted(objects, key=lambda o: (o.get("color", 0), -o.get("size", 0))):
        x0, y0, x1, y1 = obj["bbox"]
        candidates = [
            obj.get("centroid", obj.get("center", ((x0 + x1) / 2, (y0 + y1) / 2))),
            ((x0 + x1) / 2, (y0 + y1) / 2),
            (x0, y0), (x1, y0), (x0, y1), (x1, y1),
        ]
        for x, y in candidates:
            point = (int(round(x)), int(round(y)))
            if 0 <= point[0] < w and 0 <= point[1] < h and point not in points:
                points.append(point)
    fallback = [(int(x), int(y)) for y, x in np.argwhere(~np.isin(grid, background))]
    if len(fallback) > 63:
        fallback = fallback[::max(1, len(fallback) // 63)][:63]
    for point in [*fallback, (w // 2, h // 2)]:
        if point not in points:
            points.append(point)
    return [(6, x, y) for x, y in points[:128]]


@primitive(status="locked")
def plan_probe(grid, available):
    """Build the fallback one-action plan for an exhausted search.

    Args:
        grid (np.ndarray): Grid the probe is played from.
        available (list[int]): Offered action ids, in order.

    Returns:
        dict: ``{"actions": [...]}`` holding the first offered action (a
            centre click for ACTION6), or no actions when none is offered.
    """
    if not available:
        return {"actions": []}
    action = available[0]
    data = {"x": int(grid.shape[1] // 2), "y": int(grid.shape[0] // 2)} if action == 6 else {}
    return {"actions": [{"id": action, "data": data}]}


@primitive(status="locked")
def plan(frames=None, latest_frame=None, time_budget=20.0, max_expansions=4000, horizon=60, probes=5):
    """Find the shortest action sequence the world model predicts to win.

    Breadth-first expansion from ``latest_frame`` over every offered action
    plus RESET, applied with ``world_model``; identical predicted grids merge
    into one node and ``"GAME_OVER"`` is a dead end. Dijkstra then solves it,
    an edge costing ``1`` plus the action's error rate from
    ``verify_world_model``, so the better-verified of two equal plans wins.

    The target is the cheapest predicted ``"WIN"``, on a leash set by
    ``uncertainty["is_won"]``: the horizon discounted by how much the record
    backs the objective, so a confirmed one is worth tens of actions, an
    untested one about eight, and one that fires where nothing cleared about
    one. Past the leash the plan probes instead, chaining up to ``probes`` hops
    through the nearest never-observed states. Same inputs, same plan.

    Args:
        frames (list[dict]): Frames, oldest first. Defaults to
            ``inputs["frames"]``.
        latest_frame (dict): Frame to plan from. Defaults to
            ``inputs["latest_frame"]``.
        time_budget (float): Wall-clock seconds for the expansion. Defaults
            to 20.0.
        max_expansions (int): Maximum world-model rollouts. Defaults to 4000.
        horizon (int): Maximum plan length. Defaults to 60.
        probes (int): Unobserved states a probe plan chains through, itself
            cut at 10 actions. Defaults to 5.

    Returns:
        dict: ``{"actions": [...], "uncertainty": <0-1>}``. Each action is
            shaped like a frame's ``action_input``: ``id`` (1-7) and ``data``
            (``x``/``y`` for ACTION6, else empty). ``uncertainty`` is the
            plan's own error rate: one minus the chance every step and every
            rule it leans on is right, so a plan walking to a predicted win
            carries ``is_won``'s uncertainty too. One unverified action when
            nothing reachable improves on the start; none when none is
            offered.
    """
    import time
    from collections import deque
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    if frames is None:
        frames = inputs["frames"]
    if latest_frame is None:
        latest_frame = inputs["latest_frame"]
    deadline = time.monotonic() + float(time_budget)
    grid = np.asarray(latest_frame["frame"][-1], dtype=np.int64)
    available = [0] + [a for a in (latest_frame.get("available_actions") or range(1, 8)) if 1 <= a <= 7]
    simple = [(a, None, None) for a in available if a != 6]
    report = verify_world_model(frames)
    uncertainty = report["uncertainty"]
    # How far plan will walk for a win it is not sure is a win: the horizon,
    # discounted hard by the objective's uncertainty. An is_won confirmed on
    # real wins (0.25) is worth about 26 actions of the default horizon, an
    # untested one (0.5: it never fired, or no level was ever cleared on the
    # record) about 8, one that keeps firing where nothing cleared (0.93) about
    # 1. The leash is never zero: a predicted win one action away is the
    # cheapest test of the objective there is, and causing a win is the only
    # thing that ever moves its uncertainty.
    won_uncertainty = float(report.get("uncertainty", {}).get("is_won", 0.5))
    over_uncertainty = float(report.get("uncertainty", {}).get("is_game_over", 0.5))
    win_leash = 1.0 + (float(horizon) - 1.0) * (1.0 - won_uncertainty) ** 3
    deaths_pruned = 0
    strip = set(map(tuple, report.get("ignored_cells", {}).get("strip", [])))
    keep = np.ones(grid.shape, dtype=bool)
    for sx, sy in strip:
        if 0 <= sy < keep.shape[0] and 0 <= sx < keep.shape[1]:
            keep[sy, sx] = False

    def key_of(g):
        return np.where(keep, g, -1).tobytes()

    seen = {
        key_of(np.asarray(f["frame"][-1], dtype=np.int64))
        for f in frames if f.get("frame")
    }

    grids = [grid]
    states = ["NOT_FINISHED"]
    depth = [0]
    keys = {key_of(grid): 0}
    edges = {}
    win_nodes = []
    win_depth = None
    expansions = 0
    exhausted = False
    frontier = deque([0])
    while frontier and not exhausted:
        u = frontier.popleft()
        d = depth[u]
        if win_depth is not None and d >= win_depth:
            break
        if d >= horizon:
            continue
        g = grids[u]
        moves = list(simple)
        if 6 in available:
            moves.extend(m for m in plan_click_targets(g) if (m[1], m[2]) not in strip)
        for action, x, y in moves:
            if expansions >= max_expansions or time.monotonic() >= deadline:
                exhausted = True
                break
            expansions += 1
            try:
                predicted = world_model(g, action, x, y)
            except NotImplementedError:
                continue
            after = np.asarray(predicted["grid"], dtype=np.int64)
            state = predicted["state"]
            k = key_of(after)
            v = keys.get(k)
            if v is None:
                v = len(grids)
                keys[k] = v
                grids.append(after)
                states.append(state)
                depth.append(d + 1)
                if state == "WIN":
                    win_nodes.append(v)
                    if win_depth is None:
                        win_depth = d + 1
                elif state != "GAME_OVER":
                    frontier.append(v)
                else:
                    deaths_pruned += 1
            if v == u:
                continue
            cost = 1.0 + float(uncertainty.get(action, 0.0 if action == 0 else 0.5))
            if (u, v) not in edges or cost < edges[(u, v)][0]:
                edges[(u, v)] = (cost, action, x, y)

    def with_uncertainty(steps, aims_at_win=False):
        """The plan's own error rate: one minus the chance every step and
        every rule it leans on is right. The action rates are the same ones
        the edges were costed with; `is_game_over` only counts when a
        predicted death actually pruned a branch, and `is_won` only when the
        plan is walking to a predicted win."""
        risk = 1.0
        for step in steps:
            action = step["id"]
            risk *= 1.0 - float(uncertainty.get(action, 0.0 if action == 0 else 0.5))
        if steps and deaths_pruned:
            risk *= 1.0 - over_uncertainty
        if aims_at_win:
            risk *= 1.0 - won_uncertainty
        return {"actions": steps, "uncertainty": round(1.0 - risk, 3)}

    if not edges:
        return with_uncertainty(plan_probe(grid, available)["actions"])

    n = len(grids)
    rows, cols, costs = zip(*[(u, v, c) for (u, v), (c, _, _, _) in edges.items()])
    graph = csr_matrix((costs, (rows, cols)), shape=(n, n))
    dist, pred = dijkstra(graph, directed=True, indices=0, return_predecessors=True)
    reachable = [v for v in range(1, n) if np.isfinite(dist[v])]

    def path_to(source, target, dist, pred):
        steps = []
        v = int(target)
        while v != source:
            u = int(pred[v])
            _, action, x, y = edges[(u, v)]
            data = {"x": int(x), "y": int(y)} if action == 6 else {}
            steps.append({"id": int(action), "data": data})
            v = u
        steps.reverse()
        return steps

    if win_nodes:
        target = min(win_nodes, key=lambda v: (dist[v], v))
        if dist[target] <= win_leash:
            return with_uncertainty(path_to(0, target, dist, pred), aims_at_win=True)

    novel = {
        v for v in reachable
        if states[v] != "GAME_OVER" and key_of(grids[v]) not in seen
    }
    if not novel:
        return with_uncertainty(plan_probe(grid, available)["actions"])

    def pick(candidates):
        return min(candidates, key=lambda v: (dist[v], v))

    path, source = [], 0
    probe_horizon = min(int(horizon), 10)
    for _ in range(max(1, int(probes))):
        candidates = [v for v in novel if np.isfinite(dist[v]) and v != source]
        if not candidates:
            break
        target = pick(candidates)
        path.extend(path_to(source, target, dist, pred))
        novel.discard(target)
        source = target
        if len(path) >= probe_horizon or not novel:
            break
        dist, pred = dijkstra(graph, directed=True, indices=source, return_predecessors=True)
    return with_uncertainty(path[:probe_horizon])

################################################################################
## Compositional Language Model
################################################################################

def build_native_tools(primitive_library, sandbox=None):
    """Builds CLM native tools for library lookup and memory access.

    ``search_primitives`` and ``read_primitives`` let the LM inspect the
    primitive library before writing code. ``read_memory`` and ``update_memory``
    expose ``/MEMORY.md`` when a sandbox is available. Primitive writes are not
    native tools; top-level definitions are stored as a side effect of
    ``run_python_code``.

    Args:
        primitive_library (DependencyGraph): Primitive graph inspected by the
            native tools.
        sandbox (object | None): Sandbox exposing file operations for memory
            tools. When omitted, memory tools are not added.
    Returns:
        list[synalinks.Tool]: Native tools for the CLM.
    """

    async def search_primitives(pattern: str, limit: int):
        """Searches the primitive library by name and docstring.

        Call this before writing code so existing primitives can be reused.
        Results contain names and docstrings only; call ``read_primitives`` to
        inspect source before depending on a result.

        Args:
            pattern (str): Case-insensitive regular expression matched against
                primitive names and docstrings. Pass an empty string to list
                everything.
            limit (int): Maximum number of primitives to return.

        Returns:
            dict: Search results, result count, and a short log message.
        """
        try:
            records = await primitive_library.search_primitives(
                pattern=pattern, limit=limit
            )
        except ValueError as exc:
            return {"primitives": [], "count": 0, "log": str(exc)}
        return {
            "primitives": records,
            "count": len(records),
            "log": f"{len(records)} primitive(s) returned.",
        }

    async def read_primitives(names: list[str]):
        """Reads primitive source as one dependency-ordered Python program.

        Args:
            names (list[str]): Primitive names to read. Pass an empty list to
                read the whole library.

        Returns:
            dict: The assembled program under ``"program"``, the included
            primitive names by status under ``"verified"`` and ``"locked"``,
            and requested names the library lacks under ``"unknown"``.
        """
        return await primitive_library.read_primitives(names)

    async def read_memory():
        """Reads the objective ledger: is_won / is_game_over candidates and their state.

        Returns:
            dict[str, str]: Dictionary containing ``/MEMORY.md`` text under
            ``"content"``.
        """
        result = await sandbox.read_file(f"/{MEMORY_FILE}")
        content = result.get("content", "") if isinstance(result, dict) else str(result)
        return {"content": content}

    async def update_memory(content: str, old: Optional[str] = None, append: bool = False):
        """Updates the objective ledger (/MEMORY.md).

        The usual call adds one ledger line: ``update_memory("[ ] ...",
        old="## is_won", append=True)`` inserts it right under that heading
        and touches nothing else. Flipping a line's state is
        ``update_memory("[x] ...", old="[ ] ...")``. A call with neither
        ``old`` nor ``append`` replaces the whole file.

        Args:
            content (str): The line to add (``append``), the replacement for
                the matched substring (``old``), or the whole new file.
            old (str | None): Exact substring, appearing once. With
                ``append`` the line goes right after it; otherwise it is
                replaced by ``content``.
            append (bool): Insert ``content`` on a new line after ``old``,
                or at the end of the file when ``old`` is omitted, instead
                of replacing anything. Defaults to False.

        Returns:
            dict[str, int | str]: Number of characters written under
            ``"written"`` and update mode under ``"mode"``. Returns an
            ``"error"`` string when ``old`` is absent or ambiguous.
        """
        current = ""
        if sandbox is not None:
            result = await sandbox.read_file(f"/{MEMORY_FILE}")
            current = result.get("content", "") if isinstance(result, dict) else str(result)
        if old is None and append:
            updated = current.rstrip("\n") + "\n" + content.strip("\n") + "\n"
            mode = "append"
        elif old is None:
            updated = content
            mode = "replace"
        else:
            count = current.count(old)
            if count != 1:
                LOG.info("memory edit refused: old matched %d time(s)", count)
                return {"error": f"old string matched {count} time(s), expected 1"}
            if append:
                end = current.index(old) + len(old)
                line_end = current.find("\n", end)
                line_end = len(current) if line_end == -1 else line_end
                updated = current[:line_end] + "\n" + content.strip("\n") + current[line_end:]
                mode = "append"
            else:
                updated = current.replace(old, content, 1)
                mode = "edit"
        await sandbox.write_file(f"/{MEMORY_FILE}", updated)
        LOG.info("memory %s: %d chars (was %d)", mode, len(updated), len(current))
        return {"written": len(updated), "mode": mode}

    tools = [synalinks.Tool(search_primitives), synalinks.Tool(read_primitives)]
    if sandbox is not None:
        tools += [synalinks.Tool(read_memory), synalinks.Tool(update_memory)]
    return tools

@synalinks.saving.register_synalinks_serializable(package="clm")
class CompositionalLanguageModel(synalinks.RLM):
    """RLM variant whose Python tool grows and verifies a primitive library.

    Every top-level function definition in a successful ``run_python_code``
    snippet is offered to ``primitive_library``. Accepted definitions are stored
    as primitives and wired with dependency edges. Refused definitions are
    reported under ``library.not_stored``. After an error-free snippet, called
    primitives and their dependencies are promoted from ``defined`` to
    ``verified``.

    All inherited RLM constructor arguments keep their Synalinks meanings and
    defaults. This subclass prepends library inspection tools to
    ``native_tools`` and adds ``primitive_library``.

    Args:
        primitive_library (DependencyGraph | None): Library grown and verified
            by executed snippets. Defaults to a new ``DependencyGraph`` using
            ``DEFAULT_GRAPH_URI``.
    """

    def __init__(
        self,
        *,
        schema=None,
        data_model=None,
        language_model=None,
        sub_language_model=None,
        prompt_template=None,
        examples=None,
        instructions=None,
        final_instructions=None,
        temperature=None,
        max_tokens=None,
        top_p=None,
        top_k=None,
        use_inputs_schema=False,
        use_outputs_schema=False,
        reasoning_effort=None,
        use_chain_of_thought=False,
        tools=None,
        sandbox_tools=None,
        native_tools=None,
        autonomous=True,
        return_inputs_with_trajectory=True,
        max_iterations=20,
        streaming=False,
        timeout=60,
        recursive=True,
        max_llm_calls=50,
        max_output_chars=10_000,
        workdir=None,
        skills=None,
        sandbox=None,
        sandbox_type=None,
        max_subagent_depth=0,
        _subagent_depth=0,
        name=None,
        description=None,
        # What this subclass adds.
        primitive_library=None,
    ):
        """Initialize the compositional language model.

        Args:
            schema (object | None): Optional inherited RLM schema argument.
            data_model (type | None): Output data model for the RLM.
            language_model (object | None): Primary language model.
            sub_language_model (object | None): Optional recursive sub-model.
            prompt_template (str | None): Prompt template passed to the RLM.
            examples (object | None): Few-shot examples passed to the RLM.
            instructions (str | None): Main RLM instructions.
            final_instructions (str | None): Final-answer instructions.
            temperature (float | None): Sampling temperature.
            max_tokens (int | None): Maximum output tokens.
            top_p (float | None): Nucleus sampling parameter.
            top_k (int | None): Top-k sampling parameter.
            use_inputs_schema (bool): Whether to expose input schema.
            use_outputs_schema (bool): Whether to expose output schema.
            reasoning_effort (str | None): Provider reasoning-effort setting.
            use_chain_of_thought (bool): Whether to use chain-of-thought mode.
            tools (list | None): Sandbox tools passed to the RLM.
            sandbox_tools (list | None): Additional sandbox tools.
            native_tools (list | None): Additional native tools.
            autonomous (bool): Whether the RLM runs autonomously.
            return_inputs_with_trajectory (bool): Whether outputs include the
                tool-call trajectory.
            max_iterations (int): Maximum RLM loop iterations.
            streaming (bool): Whether streaming is enabled.
            timeout (int | float): Sandbox/tool timeout.
            recursive (bool): Whether recursive querying is enabled.
            max_llm_calls (int): Maximum language-model calls.
            max_output_chars (int): Maximum sandbox stdout characters returned.
            workdir (str | None): Sandbox working directory.
            skills (list | None): RLM skills.
            sandbox (object | None): Persistent sandbox instance.
            sandbox_type (str | None): Sandbox backend type.
            max_subagent_depth (int): Maximum subagent nesting depth.
            _subagent_depth (int): Current subagent nesting depth.
            name (str | None): Module name.
            description (str | None): Module description.
            primitive_library (DependencyGraph | None): Primitive library to
                grow and verify.
        """
        self.primitive_library = primitive_library or DependencyGraph()
        # `search_primitives` and `read_primitives` are what the LM consults
        # to decide what to write next, so they are native tool calls rather
        # than functions inside the sandbox. Ahead of the caller's own.
        native_tools = [
            *build_native_tools(self.primitive_library, sandbox),
            *(native_tools or []),
        ]
        super().__init__(
            schema=schema,
            data_model=data_model,
            language_model=language_model,
            sub_language_model=sub_language_model,
            prompt_template=prompt_template,
            examples=examples,
            instructions=instructions,
            final_instructions=final_instructions,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            use_inputs_schema=use_inputs_schema,
            use_outputs_schema=use_outputs_schema,
            reasoning_effort=reasoning_effort,
            use_chain_of_thought=use_chain_of_thought,
            tools=tools,
            sandbox_tools=sandbox_tools,
            native_tools=native_tools,
            autonomous=autonomous,
            return_inputs_with_trajectory=return_inputs_with_trajectory,
            max_iterations=max_iterations,
            streaming=streaming,
            timeout=timeout,
            recursive=recursive,
            max_llm_calls=max_llm_calls,
            max_output_chars=max_output_chars,
            workdir=workdir,
            skills=skills,
            sandbox=sandbox,
            sandbox_type=sandbox_type,
            max_subagent_depth=max_subagent_depth,
            _subagent_depth=_subagent_depth,
            name=name,
            description=description,
        )

    def _build_run_python_code_tool(self, sandbox):
        """Build the sandbox execution tool that also updates primitives.

        Args:
            sandbox (object): Persistent sandbox exposing ``run_python_code``.

        Returns:
            synalinks.Tool: Tool named ``run_python_code``.
        """
        primitive_library = self.primitive_library
        # The LM may emit several tool calls in one turn and synalinks runs
        # them concurrently. The sandbox persists its namespace in a single
        # state file with no locking, so two concurrent snippets can clobber
        # or wipe it. Serialize every snippet (and its library update).
        sandbox_lock = asyncio.Lock()

        snippet_count = [0]

        async def run_python_code(code: str) -> dict:
            """Executes a persistent sandbox snippet and updates the library.

            Snippets are serialized through a mutex so concurrent tool calls
            never race on the sandbox state file.

            Args:
                code (str): Python source to execute in the persistent sandbox.

            Returns:
                dict: Sandbox observation, with stored, refused, or verified
                primitives under ``"library"`` when applicable.
            """
            async with sandbox_lock:
                snippet_count[0] += 1
                started = time.monotonic()
                observation = await _run_python_code_unlocked(code)
                library = observation.get("library") or {}
                note = ""
                if observation.get("error"):
                    note = " error=" + str(observation["error"]).strip().splitlines()[-1][:120]
                for key in ("stored", "verified", "not_stored"):
                    if library.get(key):
                        names = library[key]
                        names = list(names) if not isinstance(names, dict) else list(names)
                        note += f" {key}={','.join(map(str, names))}"
                LOG.info(
                    "snippet #%d %.1fs lines=%d stdout=%dch%s",
                    snippet_count[0], time.monotonic() - started,
                    code.count("\n") + 1, len(observation.get("stdout") or ""), note,
                )
                return observation

        async def _run_python_code_unlocked(code: str) -> dict:
            """Executes a persistent sandbox snippet and updates the library.

            Args:
                code (str): Python source to execute in the persistent sandbox.

            Returns:
                dict: Sandbox observation, with stored, refused, or verified
                primitives under ``"library"`` when applicable.
            """
            result = await sandbox.run_python_code(code)
            stdout = (result.get("stdout") or "").rstrip()
            if self.max_output_chars is not None and len(stdout) > self.max_output_chars:
                omitted = len(stdout) - self.max_output_chars
                stdout = stdout[:self.max_output_chars] + (
                    f"\n… (truncated, {omitted} chars omitted)"
                )
            observation = {"stdout": stdout}
            stderr = (result.get("stderr") or "").rstrip()
            if stderr:
                observation["stderr"] = stderr
            if result.get("error"):
                observation["error"] = result["error"]
            if "error" in observation:
                observation["library"] = {"error": observation["error"]}
                return observation

            library = {}
            persisted = await primitive_library.update_primitives(code)
            if not persisted["ok"]:
                library["error"] = persisted["error"]
            else:
                if persisted["stored"]:
                    library["stored"] = persisted["stored"]
                if persisted["refused"]:
                    library["not_stored"] = persisted["refused"]
                    # The snippet already ran, so a refused redefinition of a
                    # locked primitive has shadowed it in the REPL. Put the
                    # library's version back.
                    locked = [
                        name for name, reason in persisted["refused"].items()
                        if reason.startswith("locked")
                    ]
                    if locked:
                        await sandbox.run((await primitive_library.read_primitives(locked))["program"])
            if "error" not in observation:
                touched = await primitive_library.verify_snippet(code)
                if touched["promoted"]:
                    library["verified"] = touched["promoted"]
            if library:
                observation["library"] = library
            return observation

        return synalinks.Tool(run_python_code, name="run_python_code")


class MyAgent(Agent):
    """ARC-AGI-3 agent that asks the CLM for plans and plays them."""

    # Upper bound on actions per game; the framework also enforces global limits.
    MAX_ACTIONS = int(os.getenv("MAX_ACTIONS", "200"))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Seed per game_id so replays from the same game are reproducible but
        # different games explore independently.
        seed = int(time.time() * 1_000_000) + hash(self.game_id) % 1_000_000
        random.seed(seed)
        model = os.getenv("HOSTED_VLLM_MODEL", "hosted_vllm/Qwen/Qwen3-8B")
        api_base = os.getenv("HOSTED_VLLM_API_BASE", "http://localhost:8000/v1")
        LOG.info("init game=%s model=%s max_actions=%d", self.game_id, model, self.MAX_ACTIONS)
        # Name every Synalinks module after the game so the debug blocks of
        # several games (parallel runs, or one log with many games) can be
        # told apart: `Module Name: clm_ls20`, `tool_calls_generator_clm_ls20`...
        tag = re.sub(r"\W+", "_", str(self.game_id)).strip("_").lower()
        self.language_model = synalinks.LanguageModel(model=model, api_base=api_base, name=f"lm_{tag}")
        self.plan: List[dict] = []
        self.last_frame = None
        self.levels = 0
        self.actions_at: dict[int, tuple[int, dict]] = {}
        self.loop = asyncio.new_event_loop()

        async def build():
            # Notebook/runtime state is intentionally ephemeral: Ladybug and
            # Mirage both run in-memory here, with no per-game files.
            self.primitive_library = DependencyGraph(
                graph_uri=DEFAULT_GRAPH_URI, wipe_on_start=True
            )
            seeded = await self.primitive_library.seed_library()
            if not seeded["ok"]:
                warnings.warn(f"library not seeded: {seeded['error']}")
            await self.primitive_library.delete_primitives(
                ["plan_move_candidates", "plan_score_value"], force=True
            )
            self.sandbox = synalinks.MirageSandbox(timeout=TIMEOUT)
            await self.sandbox.write_file(f"/{MEMORY_FILE}", MEMORY_TEMPLATE)
            source = (await self.primitive_library.read_primitives([]))["program"]
            if source:
                loaded = await self.sandbox.run(source)
                if loaded.error:
                    warnings.warn(f"library not preloaded: {loaded.error}")
            instructions = (
                INSTRUCTIONS_TEMPLATE
                .replace("{max_iterations}", str(MAX_ITERATIONS))
            )
            inputs = synalinks.Input(data_model=GameFrames)
            outputs = await CompositionalLanguageModel(
                primitive_library=self.primitive_library,
                        data_model=ActionPlan,
                language_model=self.language_model,
                instructions=instructions,
                final_instructions=FINAL_INSTRUCTIONS,
                sandbox=self.sandbox,
                max_iterations=MAX_ITERATIONS,
                timeout=TIMEOUT,
                recursive=False,
                return_inputs_with_trajectory=False,
                reasoning_effort="medium",
                name=f"clm_{tag}",
            )(inputs)
            return synalinks.Program(
                inputs=inputs,
                outputs=outputs,
                name=f"investigator_{tag}",
                description="Investigate the frames, update the world model, and return the action plan.",
            )

        started = time.monotonic()
        self.investigator = self.loop.run_until_complete(build())
        self.investigations = 0
        LOG.info("ready in %.1fs", time.monotonic() - started)

    @property
    def name(self) -> str:
        return f"{super().name}.{self.MAX_ACTIONS}"

    def memtrace(self, step: int) -> None:
        """MEMTRACE=1: log the host's top allocation sites and their growth
        since the previous investigation, to find what a 2h run retains."""
        import tracemalloc
        if not tracemalloc.is_tracing():
            tracemalloc.start(8)
            self._memtrace_prev = None
            return
        snap = tracemalloc.take_snapshot()
        rss = int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) // 1024
        total = sum(st.size for st in snap.statistics("filename")) // (1024 * 1024)
        # glibc's own accounting: what is allocated and in use (native, beyond
        # tracemalloc's reach) versus free but not yet returned.
        arena = inuse = free = mmapped = -1
        if _LIBC is not None:
            try:
                class _MallInfo2(_ctypes.Structure):
                    _fields_ = [(n, _ctypes.c_size_t) for n in (
                        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
                        "fsmblks", "uordblks", "fordblks", "keepcost")]
                _LIBC.mallinfo2.restype = _MallInfo2
                mi = _LIBC.mallinfo2()
                arena, inuse, free, mmapped = (
                    mi.arena >> 20, mi.uordblks >> 20, mi.fordblks >> 20, mi.hblkhd >> 20)
            except Exception:
                pass
        LOG.info("memtrace step=%d rss=%dMB traced=%dMB glibc arena=%dMB inuse=%dMB free=%dMB mmapped=%dMB",
                 step, rss, total, arena, inuse, free, mmapped)
        key = "lineno"
        stats = snap.compare_to(self._memtrace_prev, key) if self._memtrace_prev else snap.statistics(key)
        for st in stats[:8]:
            frame = st.traceback[0]
            LOG.info("memtrace   %+.1fMB (%.1fMB, %d blocks) %s:%d", getattr(st, "size_diff", st.size) / 1e6,
                     st.size / 1e6, st.count, frame.filename[-70:], frame.lineno)
        self._memtrace_prev = snap

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        # Stop once we win. Don't stop on GAME_OVER — we want to RESET and retry.
        return latest_frame.state is GameState.WIN

    def level_start(self, frames: list[FrameData], latest_frame: FrameData) -> list:
        """Grid the current level started on: the frame produced by the last
        RESET, or the last sub-frame of the frame where levels went up."""
        history = list(frames) if frames and frames[-1] is latest_frame else [*frames, latest_frame]
        start = history[0].frame[-1] if history and history[0].frame else []
        for i in range(len(history) - 1, 0, -1):
            if not history[i].frame:
                continue
            if self.actions_at.get(i, (0, {}))[0] == 0 or (
                history[i].levels_completed != history[i - 1].levels_completed
            ):
                start = history[i].frame[-1]
                break
        return start

    def game_frames(self, frames: list[FrameData], latest_frame: FrameData) -> GameFrames:
        """The investigator's input: the history with each frame's producing
        action patched in, the offered actions and the level's start grid."""
        def produced_by(index: int) -> ActionInput:
            action, data = self.actions_at.get(index, (0, {}))
            return ActionInput(
                id=GameAction.RESET if action == 0 else GameAction[f"ACTION{action}"],
                data=dict(data or {}),
            )
        return GameFrames(
            frames=[frame.model_copy(update={"action_input": produced_by(i)})
                    for i, frame in enumerate(frames)],
            latest_frame=latest_frame.model_copy(update={"action_input": produced_by(len(frames) - 1)}),
            available_actions=[
                action for action in ACTIONS
                if not latest_frame.available_actions
                or action in latest_frame.available_actions
            ],
            level_start=self.level_start(frames, latest_frame),
        )

    async def investigate(self, frames: list[FrameData], latest_frame: FrameData) -> List[dict]:
        """Run the investigator once and return its plan as legal moves."""
        result = await self.investigator(self.game_frames(frames, latest_frame))
        payload = result.get_json() if result is not None and hasattr(result, "get_json") else (
            dict(result) if result is not None else {}
        )
        moves = []
        for planned in payload.get("actions") or []:
            try:
                action_id = int(planned["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if action_id != 0 and (action_id not in ACTIONS or (
                latest_frame.available_actions
                and action_id not in latest_frame.available_actions
            )):
                continue
            moves.append({"id": action_id, "data": dict(planned.get("data") or {})})
        return moves

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        # First call or after a death → reset the level.
        step = len(frames)
        state = getattr(latest_frame.state, "name", latest_frame.state)
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            LOG.info("step=%d state=%s levels=%d -> RESET", step, state, latest_frame.levels_completed)
            self.plan.clear()
            self.last_frame = None
            action = GameAction.RESET
            action.reasoning = "reset: starting the level"
            self.actions_at[len(frames)] = (int(action.value), {})
            return action

        # Discard stale plans when a level advances or the last action did not
        # change the frame.
        if latest_frame.frame and latest_frame.levels_completed != self.levels:
            LOG.info("LEVEL step=%d levels %d -> %d (plan had %d left)",
                     step, self.levels, latest_frame.levels_completed, len(self.plan))
            self.plan.clear()
        elif self.plan and latest_frame.frame == self.last_frame:
            LOG.info("step=%d frame unchanged by last action, dropping %d planned", step, len(self.plan))
            self.plan.clear()
        self.last_frame = latest_frame.frame
        self.levels = latest_frame.levels_completed

        if not self.plan:
            self.investigations += 1
            malloc_trim()
            if MEMTRACE:
                self.memtrace(step)
            LOG.info("investigate #%d start step=%d frames=%d subframes=%d state=%s levels=%d available=%s",
                     self.investigations, step, len(frames), len(latest_frame.frame or []),
                     state, latest_frame.levels_completed, latest_frame.available_actions)
            started = time.monotonic()
            try:
                self.plan = self.loop.run_until_complete(self.investigate(frames, latest_frame))
            except Exception as exc:
                LOG.info("investigate #%d FAILED after %.0fs: %s: %s",
                         self.investigations, time.monotonic() - started, type(exc).__name__, exc)
                raise
            LOG.info("investigate #%d done %.0fs plan=%s", self.investigations, time.monotonic() - started,
                     [f"{m['id']}" + (f"@{m['data'].get('x')},{m['data'].get('y')}" if m.get("data") else "")
                      for m in self.plan])

        if not self.plan:
            # Empty plan: play one random offered action; the plan stays empty
            # so the next turn investigates again on the new frame.
            offered = [a for a in ACTIONS if not latest_frame.available_actions
                       or a in latest_frame.available_actions] or list(ACTIONS)
            action = GameAction.from_id(int(random.choice(offered)))
            if action.is_complex():
                action.set_data({"x": random.randrange(64), "y": random.randrange(64)})
            action.reasoning = "CLM returned no legal move: random action"
            LOG.info("step=%d no legal move -> random %s", step, action.name)
        else:
            move = self.plan.pop(0)
            action = GameAction.from_id(int(move["id"]))
            if action.is_complex():
                data = move.get("data") or {}
                action.set_data({
                    "x": min(63, max(0, int(data.get("x", 0)))),
                    "y": min(63, max(0, int(data.get("y", 0)))),
                })

        data = action.action_data.model_dump() if action.is_complex() else {}
        self.actions_at[len(frames)] = (
            int(action.value),
            dict(filter(lambda item: item[0] in ("x", "y"), data.items())),
        )
        LOG.info("step=%d play %s%s plan_left=%d state=%s levels=%d",
                 step, action.name,
                 f"@{data.get('x')},{data.get('y')}" if data else "",
                 len(self.plan), state, latest_frame.levels_completed)
        return action
