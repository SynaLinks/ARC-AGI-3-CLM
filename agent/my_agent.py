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

MEMORY_TEMPLATE = """# Memory

A briefing for the next session, which wakes up with this file and the
library but none of this session's reasoning. Keep it a briefing, never a
journal: short lines, and delete what proved wrong instead of leaving it.
Positions are written `(x=<col>, y=<row>)` and boxes `x<c0>-<c1>, y<r0>-<r1>`,
matching `grid[y, x]` and `render_grid(grid, x0, y0, x1, y1)`.

## Levels description
<!-- Which levels have been completed at least once, and a concise 
description of each of them -->

## Working model
<!-- the controls, the mechanics, the objective — each marked `checked`
     (verified against the frames) or `assumed`; which world_model_* rules
     and predicates are written and pass verify_world_model -->

## Working memory
<!-- this level: where the avatar/pieces are, what was tried, and one
     "ruled out: <specific falsified probe>" line per falsified probe -->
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

## Your memory: MEMORY.md

You maintain a memory across attempts in `/MEMORY.md`. Each run starts with
no recollection of the previous ones: everything you learned survives only
through this file and the primitive library. It is a briefing for your next
self, not a journal, and it has three sections:

- **Levels description**: Which levels have been completed at least once,
  and a concise description of each.
- **Working model**: Your current best understanding of the game\
  the controls, the mechanics, and the objective each
  marked `verified` (verified against the frames using `verify_world_model`) 
  or `assumed`;
- **Working memory**: Your current attempt — the level, the avatar's position, 
  your plan and next step, what you have tried, and what this level's evidence \
  has ruled out, this is destined to your future self on next run.

Read it first on every run with `read_memory()` tool, and update it with
`update_memory(...)` tool, whenever you check or falsify something, update it
before you submit. Keep it short, mark facts rather than narrating attempts, delete
what proved wrong instead of leaving it. When a level is completed, keep the
model and clear the working memory for the next level.

Update memory at the moment you learn something, not at the end of the turn:
the run can be cut off at any point, and every fact that is only in your
reasoning is lost. In particular, do the `update_memory` call BEFORE any
further analysis or snippet when:
- `levels_completed` went up since the previous frames: record in **Levels
  description** what was done to clear the level (the final position or
  action that triggered it) and the objective it reveals, promote the
  objective to `checked` in **Working model**, delete every hypothesis it
  falsified, and clear **Working memory** for the new level.
- a probe falsified a hypothesis: replace the hypothesis line with a
  "ruled out: ..." line right away.
- a probe written as the next step has been played and answered: replace
  the "NEXT: ..." line with its outcome and the new next step. A working
  memory whose next step is already done sends the next turn back through
  the same analysis.
- a `world_model_*` rule or predicate starts (or stops) passing
  `verify_world_model`.
A memory that still lists a falsified objective as the plan is worse than an
empty one: your next self will follow it.

## Tools

- search_primitives: search for python primitives stored in your long-term memory
- read_primitives: read python primitives (including its dependencies)
- read_memory: read `/MEMORY.md`
- update_memory: replace `/MEMORY.md`, or one exact substring of it with `old`
- run_python_code: run a snippet in the persistent sandbox; only printed output comes back

A TOOL IS NOT A SANDBOX PRIMITIVE, NEVER CALL THEM FROM A PYTHON SNIPPET.
You can perform multiple search at once and read the memory in the same turn.

## Primitives

Python functions ONLY defined in the sandbox; call them from snippets using `run_python_code`:

- render_grid, diff_grid, describe_grid, find_objects, background_colors: inspect a grid or a region of it
- explain_frames: summarize the recorded steps
- describe_scene, track_objects, scene, scene_diff, name_objects: the abstract world model next to the pixel one. Print `describe_scene()` to look at a state (never print the raw `scene` dict: its cells and masks are thousands of numbers); use `scene`'s tensors in code. Name the objects once (`name_objects({{"block": 2, "cavity": 7}})`, name -> track id, keep the mapping in MEMORY.md) and every relational text uses your names. `track_objects()` gives the history's objects stable ids (colour units clustered into objects, split where they moved independently); `scene(grid, tracker)` returns those objects and one boolean matrix per core relation (contact, overlap, inside, above/below/left/right, aligned_row/col, same_color, same_shape, and the rotation/flip turning one object into another) in object-id order; `scene_diff(before, after, tracker)` says which objects moved and which relations appeared or vanished
- world_model: apply an action id to a grid with your `world_model_action*` rules
- verify_world_model: verify every recorded step against your rules and every recorded grid against `is_won`/`is_game_over`, return failures (each with `relations`: which object is misplaced, which contact or alignment the rules got wrong); timer strips and cells wrong by a constant on every step are reported as `ignored_cells`, not failures: do not spend turns modelling them
- plan: deterministic shortest-path search over the world model (BFS over predicted grids, solved with Dijkstra); with no predicted win it probes toward states that create a new relation between objects (a first contact, an alignment, a shape match)
- simulate_plan: play a plan in the world model and tell whether it clears the level (`win`, `win_at`, `steps`, first `problem`); run it on every plan before you submit it
- submit: hand in the action plan and end the run

Every top-level function you define in a snippet using `run_python_code` becomes a primitive too.
Give each one a Google-style docstring (summary line, `Args:`, `Returns:`):
`search_primitives` matches on it, so an undocumented primitive is lost to
your next run.

## Core knowledge: objects and relations

Next to the pixel grid you have an abstract world model built on core
knowledge: objects, and the relations between them.

- **Objects.** `track_objects()` reads the whole history and gives every
  object a stable id: colour-connected units, clustered into one object when
  they touch and never moved independently (a two-colour sprite is one
  object; a block and the wall it touches are two). An object has `colors`,
  `bbox`, `mask`, `centroid`, `shape_key` (its shape up to rotation and
  flip: two objects with the same key are the same shape), `orientation`
  and the attribute `movable` (it moved at least once in the history):
  the movable objects are what you control or push, the static
  non-background ones are the level's targets, walls, references and HUD.
- **Names.** Ids are `#2`, `#7`; you think in "block", "cavity", "slot_3".
  Call `name_objects({{"block": 2, "cavity": 7}})` once (name -> id) and
  every text below uses your names; keep the mapping in `MEMORY.md`.
- **Looking.** `print(describe_scene())` lists the objects of the current
  frame and the relations that hold: `contact`, `overlap`, `inside`,
  `above`/`below`/`left`/`right`, `aligned_row`/`aligned_col`,
  `same_color`, `same_shape`, and the rotation or flip that turns one
  object into another (`rot90`, `flip_h`, ...). Never print the raw
  `scene()` dict; use its boolean matrices (`scene(grid, tracker)["relations"]["contact"][i, j]`)
  in code.
- **Changes.** `scene_diff(before, after)["text"]` says what a step did in
  these terms: `moved block by (0,5); now contact(block, cavity)`,
  `recolored tile_3 [9]->[8]`, `resized bar 40->38 cells`. It is also what
  `verify_world_model` puts in each failure's `relations` and what
  `simulate_plan` prints per step: read it to see WHICH object your rule
  got wrong, not only which cells.
- **How to use it.** State a mechanic in relation terms first ("A4 moves
  block right by 5 until contact(block, wall)"), then write the pixel rule
  `world_model_action4` and verify it. State the objective as a relation
  too ("win = inside(block, cavity)", "all slots same_shape as their
  target"), write `is_won` from that, and let `plan` search for it; a probe
  plan from `plan` already heads for states that create a new relation.

## Hints

- Never act blindly. Every action must carry a stated hypothesis and a prediction of its result; if \
you cannot predict what an action will do, work it out in python first, or take exactly one deliberate \
probe. Firing a burst of actions to see what happens is not exploration an \
action taken without a prediction is a wasted action and a failure of process.
- Do all spatial work in python using `run_python_code` to parse boards, inspect changes, locate objects, \
and count cells. Never eyeball full 64x64 boards; boards at full scale are easy to misread.
- Form explicit hypotheses about what each action does and what the goal is; test the cheapest discriminating 
check next prefer a computation to a live action submitted whenever one can separate your hypotheses. 
When evidence contradicts a hypothesis, drop it — do not lock in early.
- Hypotheses are cheap to test against history and expensive to test with actions. Before building a \
plan on a hypothesis, verify it with `verify_world_model`: check that it reproduces every relevant recorded frame.
- Reaching what looks like the goal without winning means the win depends on something \
`is_won` ignores. Before probing again, use `diff_grid` on the recorded frames around the near-miss: \
the regions that differ are the candidates for that hidden variable; add the relevant one to `is_won`.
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
- The history starts with an EXPLORATION play: a few hundred curiosity-driven actions played without you, with level resets (`id` 0) whenever the game was lost, sometimes clearing levels by chance; then a FULL RESET (two `id` 0 in a row, `levels_completed` back to 0) started the play you are in now, the scored one, from level 1. Every recorded transition is evidence: verify your rules against all of them, and if the exploration cleared a level, its win frame is the ground truth for `is_won`.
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
        grid (array-like): Two-dimensional grid-like value whose cells are
            colour IDs 0-15.
        x0 (int): Inclusive left column of the region.
        y0 (int): Inclusive top row of the region.
        x1 (int | None): Inclusive right column. Defaults to the grid's last
            column.
        y1 (int | None): Inclusive bottom row. Defaults to the grid's last row.

    Returns:
        str: Newline-delimited rows prefixed by row numbers. Cell values are
        rendered as hexadecimal characters ``0``-``9`` and ``a``-``f``.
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

    This is only the DOMINANT background colour; a board's background is
    often several colours (a checkerboard, a floor plus a frame, a sky over
    ground). Use ``background_colors`` for the full set.

    Args:
        grid (array-like): Two-dimensional grid-like value.
        roi (tuple[int, int, int, int] | None): Inclusive region of interest
            ``(x0, y0, x1, y1)``, the same convention as ``render_grid`` and
            ``find_objects``. Clamped to the grid. Defaults to the whole grid.

    Returns:
        int: Most frequent colour ID. Ties follow NumPy's ascending value
            order. Returns ``0`` for an empty grid or an empty region.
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

    A background is often several colours: a checkerboard, a floor plus a
    frame or a border, a sky over ground, a panel drawn in another shade. A
    colour is background when it is the most frequent one, when it covers at
    least ``min_share`` of the region, or when its largest connected area
    covers at least ``edge_share`` of the region and touches two or more of
    the region's edges (a frame, a strip, a half of the board).

    Args:
        grid (array-like): Two-dimensional grid-like value.
        roi (tuple[int, int, int, int] | None): Inclusive region of interest
            ``(x0, y0, x1, y1)``, the same convention as ``render_grid`` and
            ``find_objects``. Clamped to the grid. Defaults to the whole grid.
        min_share (float): Fraction of the region's cells above which a
            colour counts as background regardless of shape.
        edge_share (float): Fraction of the region's cells a single
            connected area of a colour must cover, together with touching
            at least two edges, to count as background.

    Returns:
        list[int]: Background colour IDs, most frequent first. Never empty
            for a non-empty region: the dominant colour is always included.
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


D4_NAMES = ("id", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose")


@primitive(status="locked")
def d4_apply(mask, name):
    """Apply one of the 8 rotations/flips to a 2-D array.

    Args:
        mask (array-like): Two-dimensional array.
        name (str): ``id``, ``rot90``, ``rot180``, ``rot270`` (counter-
            clockwise, as ``np.rot90``), ``flip_h``, ``flip_v``,
            ``transpose`` or ``anti_transpose``.

    Returns:
        np.ndarray: The transformed array.
    """
    import numpy as np
    m = np.asarray(mask)
    return {
        "id": m, "rot90": np.rot90(m, 1), "rot180": np.rot90(m, 2), "rot270": np.rot90(m, 3),
        "flip_h": np.fliplr(m), "flip_v": np.flipud(m), "transpose": m.T,
        "anti_transpose": np.rot90(m, 2).T,
    }[name]


@primitive(status="locked")
def d4_table():
    """Composition table of the 8 rotations/flips.

    Returns:
        tuple: ``(names, compose, inverse)``: ``names`` the 8 transform
            names in index order, ``compose[a, b]`` the index of "apply
            ``b`` then ``a``", ``inverse[a]`` the index of the inverse of
            ``a``. Computed on a small asymmetric array, so it is exact.
    """
    import numpy as np
    names = ("id", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose")
    probe = np.arange(6).reshape(2, 3)
    images = [d4_apply(probe, n) for n in names]
    def index_of(arr):
        for i, im in enumerate(images):
            if im.shape == arr.shape and np.array_equal(im, arr):
                return i
        raise ValueError("not a D4 image")
    compose = np.array([[index_of(d4_apply(d4_apply(probe, names[b]), names[a])) for b in range(8)] for a in range(8)])
    inverse = np.array([int(np.nonzero(compose[a] == 0)[0][0]) for a in range(8)])
    return names, compose, inverse


@primitive(status="locked")
def shape_signature(mask):
    """Name a boolean mask's shape up to rotation and flip.

    Args:
        mask (array-like): Two-dimensional boolean mask (an object's
            ``mask``).

    Returns:
        tuple[str, str]: ``(shape_key, orientation)``: ``shape_key`` is
            ``"<h>x<w>:<8 hex digits>"``, a hash of the lexicographically smallest of the 8
            rotations/flips (two masks with the same key are the same shape,
            possibly turned or mirrored), ``orientation`` the transform that
            turns that canonical shape into ``mask``. Symmetric shapes have
            several valid orientations; the first in D4 order is returned.
    """
    import numpy as np
    m = np.asarray(mask, dtype=bool)
    names, compose, inverse = d4_table()
    best = None
    for i, name in enumerate(names):
        v = d4_apply(m, name)               # v = name(m)  =>  m = inverse(name)(v)
        key = (v.shape, np.packbits(v).tobytes())
        if best is None or key < best[0]:
            best = (key, i)
    import hashlib
    (h, w), canon = best[0]
    return f"{h}x{w}:{hashlib.blake2b(canon, digest_size=4).hexdigest()}", names[inverse[best[1]]]


@primitive(status="locked")
def track_objects(frames=None, latest_frame=None, background=None, connectivity=8, roi=None, max_jump=24.0):
    """Give the objects of a history stable identities across frames.

    Units are colour-connected components (``find_objects``), which never
    fuse when things touch. Frame after frame, each unit is matched to a
    live track of the same colour and shape by nearest centroid (a linear
    assignment); an unmatched unit opens a new track, an unmatched track is
    closed. Colour boundaries separate objects unless there is positive
    evidence that units belong together: units that touch and MOVE BY THE
    SAME OFFSET at the same step are one object (a two-colour sprite), and
    so are a unit and the unit whose box contains it when they touch and
    were never seen moving apart (a glyph on its tile, a badge). Side by
    side neighbours that never moved together stay separate (panel tiles,
    bars, a block and its wall). Each track's ``group`` is the id of its
    object (the smallest track id in it); group ids are the row and column
    order of every relation tensor built by ``scene``, so scenes of
    different grids can be compared.

    Args:
        frames (list[dict] | None): Frame history, oldest first; defaults
            to ``inputs["frames"]`` plus ``inputs["latest_frame"]``.
        latest_frame (dict | None): Appended when not already last.
        background (int | Iterable[int] | None): As in ``find_objects``.
        connectivity (int): As in ``find_objects``; default 8.
        roi (tuple | None): As in ``find_objects``.
        max_jump (float): Largest centroid move (cells) still accepted as
            the same object between consecutive frames.

    Returns:
        dict: ``tracks``: list indexed by track id of ``{"id", "colors",
            "shape_key", "size", "centroid", "bbox" (last seen),
            "first_step", "last_step", "alive", "moved", "movable" (same),
            "group"}`` (``moved``: ever changed position
            between frames; ``group``: the object id, see above);
            ``per_step``: one ``{track_id: {"bbox", "centroid", "size"}}``
            per frame (compact: printing the result is safe); ``params``:
            the detection arguments, reused by ``scene``.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if frames is None:
        frames = inputs["frames"]
        if latest_frame is None:
            latest_frame = inputs.get("latest_frame")
    frames = list(frames)
    if latest_frame is not None and (not frames or frames[-1] is not latest_frame):
        frames.append(latest_frame)
    grids = [np.asarray(f["frame"][-1]) for f in frames if f.get("frame")]
    if background is None and grids:
        background = background_colors(grids[0])
    params = {"background": background, "connectivity": connectivity, "roi": roi}
    from scipy import ndimage
    tracks, per_step, parent = [], [], []
    conflict = np.zeros((0, 0), dtype=bool)   # units seen moving independently
    touched = np.zeros((0, 0), dtype=bool)    # units seen touching
    comoved = np.zeros((0, 0), dtype=bool)    # touching units seen moving by the same offset
    contained = np.zeros((0, 0), dtype=bool)  # touching units, one inside the other's box

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for step, grid in enumerate(grids):
        objects = find_objects(grid, **params)
        assigned = assign_tracks(objects, tracks, max_jump)
        placed, shifts = {}, {}
        for obj, tid in zip(objects, assigned):
            if tid is None:
                tid = len(tracks)
                tracks.append({"id": tid, "colors": obj["colors"], "shape_key": obj["shape_key"],
                               "size": obj["size"], "centroid": obj["centroid"], "bbox": obj["bbox"],
                               "first_step": step, "last_step": step, "alive": True,
                               "moved": False, "movable": False, "group": tid})
                parent.append(tid)
            else:
                t = tracks[tid]
                d = (round(obj["centroid"][0] - t["centroid"][0], 2), round(obj["centroid"][1] - t["centroid"][1], 2))
                if d != (0.0, 0.0):
                    t["moved"] = t["movable"] = True
                    shifts[tid] = d
                t.update(centroid=obj["centroid"], size=obj["size"], bbox=obj["bbox"], shape_key=obj["shape_key"],
                         colors=obj["colors"], last_step=step, alive=True)
            placed[tid] = obj
        for t in tracks:
            if t["id"] not in placed:
                t["alive"] = False
        # which units touch in this frame, and which moved differently
        ids = sorted(placed)
        if len(ids) > 1:
            h, w = grid.shape
            masks = np.zeros((len(ids), h, w), dtype=bool)
            for k, tid in enumerate(ids):
                bx0, by0, bx1, by1 = placed[tid]["bbox"]
                masks[k, by0:by1 + 1, bx0:bx1 + 1] = placed[tid]["mask"]
            touch = (ndimage.binary_dilation(masks, structure=np.ones((1, 3, 3), dtype=bool)).reshape(len(ids), -1)
                     @ masks.reshape(len(ids), -1).T) > 0
            prev_alive = np.array([tracks[tid]["first_step"] < step for tid in ids])
            move = np.array([shifts.get(tid, (0.0, 0.0)) for tid in ids], dtype=float)
            both_prev = prev_alive[:, None] & prev_alive[None, :]
            differ = (np.abs(move[:, None, :] - move[None, :, :]).sum(axis=2) > 0) & both_prev
            moving = np.array([tid in shifts for tid in ids])
            comove = ~differ & both_prev & moving[:, None] & moving[None, :]
            box = np.array([placed[tid]["bbox"] for tid in ids], dtype=int)
            x0, y0, x1, y1 = box.T
            contains = ((x0[:, None] <= x0[None, :]) & (x1[:, None] >= x1[None, :]) &
                        (y0[:, None] <= y1[None, :]) & (y1[:, None] >= y1[None, :]) &
                        (y0[:, None] <= y0[None, :]))
            contains = contains | contains.T
            big = len(tracks)
            if conflict.shape[0] < big:
                for _ in range(1):
                    grown = np.zeros((big, big), dtype=bool); grown[:conflict.shape[0], :conflict.shape[1]] = conflict; conflict = grown
                    grown = np.zeros((big, big), dtype=bool); grown[:touched.shape[0], :touched.shape[1]] = touched; touched = grown
                    grown = np.zeros((big, big), dtype=bool); grown[:comoved.shape[0], :comoved.shape[1]] = comoved; comoved = grown
                    grown = np.zeros((big, big), dtype=bool); grown[:contained.shape[0], :contained.shape[1]] = contained; contained = grown
            idx = np.array(ids)
            conflict[np.ix_(idx, idx)] |= differ
            touched[np.ix_(idx, idx)] |= touch
            comoved[np.ix_(idx, idx)] |= comove & touch
            contained[np.ix_(idx, idx)] |= contains & touch
        per_step.append({tid: {"bbox": u["bbox"], "centroid": u["centroid"], "size": u["size"]} for tid, u in placed.items()})
    n = len(tracks)
    if conflict.shape[0] < n:
        grown = np.zeros((n, n), dtype=bool); grown[:conflict.shape[0], :conflict.shape[1]] = conflict; conflict = grown
        grown = np.zeros((n, n), dtype=bool); grown[:touched.shape[0], :touched.shape[1]] = touched; touched = grown
        grown = np.zeros((n, n), dtype=bool); grown[:comoved.shape[0], :comoved.shape[1]] = comoved; comoved = grown
        grown = np.zeros((n, n), dtype=bool); grown[:contained.shape[0], :contained.shape[1]] = contained; contained = grown
    together = (comoved | contained) & ~conflict
    for a, b in zip(*np.nonzero(np.triu(together, 1))):
        ra, rb = root(int(a)), root(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for t in tracks:
        t["group"] = root(t["id"])
    return {"tracks": tracks, "per_step": per_step, "params": params}


@primitive(status="locked")
def assign_tracks(objects, tracks, max_jump=24.0):
    """Match detected units to live tracks, one-to-one, by proximity; a
    changed shape, size or colour (a bar that shrinks, a sprite half hidden,
    a tile that toggles colour) costs a little but keeps the identity. Used
    by ``track_objects`` and ``scene``.

    Args:
        objects (list[dict]): ``find_objects(..., merge=True)`` output.
        tracks (list[dict]): ``track_objects``'s ``tracks``.
        max_jump (float): Largest accepted centroid distance.

    Returns:
        list[int | None]: For each object its track id, or None.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    live = [t for t in tracks if t["alive"]]
    if not objects or not live:
        return [None] * len(objects)
    oc = np.array([o["centroid"] for o in objects], dtype=float)
    tc = np.array([t["centroid"] for t in live], dtype=float)
    dist = np.hypot(oc[:, None, 0] - tc[None, :, 0], oc[:, None, 1] - tc[None, :, 1])
    same_color = np.array([[o["colors"] == t["colors"] for t in live] for o in objects])
    same_shape = np.array([[o["shape_key"] == t["shape_key"] for t in live] for o in objects])
    osz = np.array([o["size"] for o in objects], dtype=float)
    tsz = np.array([t["size"] for t in live], dtype=float)
    size_cost = 4.0 * np.abs(np.log((osz[:, None] + 1) / (tsz[None, :] + 1)))
    # a recoloured object (a tile toggling colour) keeps its identity at a price
    cost = dist + np.where(same_shape, 0.0, 6.0) + size_cost + np.where(same_color, 0.0, 10.0)
    rows, cols = linear_sum_assignment(cost)
    out = [None] * len(objects)
    for r, c in zip(rows, cols):
        if cost[r, c] <= max_jump + 12.0:
            out[r] = live[c]["id"]
    return out


@primitive(status="locked")
def scene(grid, tracker=None, background=None, connectivity=8, roi=None):
    """Objects of a grid, placed in a tracker's id space, and their relations.

    The abstract state next to the pixel one: which object is where, and
    the core relations between them as one boolean matrix each, rows and
    columns in object-id order so scenes of different grids (recorded or
    predicted) line up cell for cell. Objects are the tracker's groups:
    touching colour units that were never seen moving independently (a
    two-colour sprite is one object, a car and the wall it touches are two).

    Args:
        grid (array-like | dict): A grid, or a frame dict (its last grid).
        tracker (dict | None): ``track_objects`` output; None runs it on
            ``inputs`` (the recorded history).
        background, connectivity, roi: As in ``find_objects``; default to
            the tracker's.

    Returns:
        dict: ``ids`` (object ids present; units of no known track get new
            ids after the tracker's), ``names`` ``{id: label}`` (the name
            from ``name_objects`` or ``#id``), ``objects`` ``{id: object}`` with
            ``colors``, ``cells``, ``size``, ``bbox``, ``mask`` (full-grid
            boolean), ``centroid``, ``shape_key``, ``orientation``, ``units``
            (track ids); ``relations`` ``{name: bool array (N, N)}``, row =
            subject: ``contact`` (touching, 8-neighbourhood, not
            overlapping), ``overlap``, ``inside`` (i's box within j's),
            ``above``/``below``/``left``/``right`` (boxes disjoint along that
            axis), ``aligned_row``/``aligned_col`` (box ranges overlap on y /
            on x), ``same_color``, ``same_shape``, and, where ``same_shape``:
            ``same_orientation``, ``rot90``, ``rot180``, ``rot270``,
            ``flip_h``, ``flip_v``, ``transpose``, ``anti_transpose`` (the
            transform turning i into j; symmetric shapes report the first
            valid one); ``attributes`` ``{name: array (N,)}``:
            ``orientation`` (D4 name), ``horizontal``, ``vertical``,
            ``square`` (box aspect), ``movable`` (any unit of the object
            ever moved in the history).
    """
    import numpy as np
    from scipy import ndimage
    if isinstance(grid, dict):
        grid = grid["frame"][-1]
    grid = np.asarray(grid)
    if tracker is None:
        tracker = track_objects(background=background, connectivity=connectivity, roi=roi)
    params = dict(tracker.get("params") or {})
    if background is not None:
        params["background"] = background
    units = find_objects(grid, **params)
    tracks = tracker["tracks"]
    assigned = assign_tracks(units, [dict(t, alive=True) for t in tracks], max_jump=1e9)
    by_id = {t["id"]: t for t in tracks}
    next_id = len(tracks)
    members = {}
    for unit, tid in zip(units, assigned):
        if tid is None:
            tid, next_id = next_id, next_id + 1
            gid = tid
        else:
            gid = by_id[tid]["group"]
        members.setdefault(gid, []).append((tid, unit))
    ids = sorted(members)
    h, w = grid.shape
    n = len(ids)
    if n == 0:
        return {"ids": ids, "objects": {}, "relations": {}, "attributes": {}}
    masks = np.zeros((n, h, w), dtype=bool)
    objects = {}
    for k, gid in enumerate(ids):
        for tid, unit in members[gid]:
            bx0, by0, bx1, by1 = unit["bbox"]
            masks[k, by0:by1 + 1, bx0:bx1 + 1] |= unit["mask"]
        ys, xs = np.nonzero(masks[k])
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        local = masks[k, bbox[1]:bbox[3] + 1, bbox[0]:bbox[2] + 1]
        shape_key, orientation = shape_signature(local)
        objects[gid] = {
            "colors": sorted({c for _, u in members[gid] for c in u["colors"]}),
            "cells": [(int(x), int(y)) for y, x in zip(ys, xs)],
            "size": int(masks[k].sum()),
            "bbox": bbox,
            "mask": masks[k],
            "centroid": (float(xs.mean()), float(ys.mean())),
            "shape_key": shape_key,
            "orientation": orientation,
            "units": [tid for tid, _ in members[gid]],
        }
    objs = [objects[i] for i in ids]
    box = np.array([o["bbox"] for o in objs], dtype=int)
    x0, y0, x1, y1 = box.T
    flat = masks.reshape(n, -1)
    overlap = (flat @ flat.T) > 0
    dilated = ndimage.binary_dilation(masks, structure=np.ones((1, 3, 3), dtype=bool)).reshape(n, -1)
    touch = (dilated @ flat.T) > 0
    eye = np.eye(n, dtype=bool)
    rel = {}
    rel["overlap"] = overlap & ~eye
    rel["contact"] = touch & ~overlap & ~eye
    rel["inside"] = ((x0[:, None] >= x0[None, :]) & (x1[:, None] <= x1[None, :]) &
                     (y0[:, None] >= y0[None, :]) & (y1[:, None] <= y1[None, :]) & ~eye)
    rel["left"] = x1[:, None] < x0[None, :]
    rel["right"] = x0[:, None] > x1[None, :]
    rel["above"] = y1[:, None] < y0[None, :]
    rel["below"] = y0[:, None] > y1[None, :]
    rel["aligned_row"] = (y0[:, None] <= y1[None, :]) & (y0[None, :] <= y1[:, None]) & ~eye
    rel["aligned_col"] = (x0[:, None] <= x1[None, :]) & (x0[None, :] <= x1[:, None]) & ~eye
    colours = np.array([",".join(map(str, o["colors"])) for o in objs])
    shapes = np.array([o["shape_key"] for o in objs])
    rel["same_color"] = (colours[:, None] == colours[None, :]) & ~eye
    same_shape = (shapes[:, None] == shapes[None, :]) & ~eye
    rel["same_shape"] = same_shape
    names, compose, inverse = d4_table()
    orient = np.array([names.index(o["orientation"]) for o in objs])
    relative = compose[orient[None, :], inverse[orient][:, None]]        # j = T_j . T_i^-1 (i)
    for k, name in enumerate(names):
        rel["same_orientation" if name == "id" else name] = same_shape & (relative == k)
    width, height = x1 - x0 + 1, y1 - y0 + 1
    attributes = {
        "orientation": np.array([o["orientation"] for o in objs]),
        "horizontal": width > height,
        "vertical": height > width,
        "square": width == height,
        "movable": np.array([any(by_id.get(t, {}).get("moved", False) for t in o["units"]) for o in objs]),
    }
    return {"ids": ids, "names": {i: object_label(i) for i in ids}, "objects": objects,
            "relations": rel, "attributes": attributes}


@primitive(status="locked")
def name_objects(names=None):
    """Give tracked objects names; every relational text then uses them.

    The tracker identifies objects by id (``#2``); you think in "block",
    "cavity", "slot_3". Record the mapping once and ``scene``,
    ``scene_diff``, ``verify_world_model`` failures and ``simulate_plan``
    steps print ``block`` instead of ``#2``. The mapping lives in the
    sandbox and persists across snippets of this run; write it into
    ``/MEMORY.md`` too, so the next run can restore it.

    Args:
        names (dict | None): ``{"name": track_id, ...}`` to add or update
            (a name given to a new id moves; ``None`` value removes the
            name). ``None`` only returns the current mapping.

    Returns:
        dict: The current mapping ``{"name": track_id}``.
    """
    registry = globals().setdefault("OBJECT_NAMES", {})
    for name, tid in (names or {}).items():
        if tid is None:
            registry.pop(str(name), None)
        else:
            registry[str(name)] = int(tid)
    return dict(registry)


@primitive(status="locked")
def object_label(track_id):
    """The name given to a track id by ``name_objects``, else ``#<id>``.

    Args:
        track_id (int): Track id.

    Returns:
        str: The label used in relational texts.
    """
    registry = globals().get("OBJECT_NAMES") or {}
    for name, tid in registry.items():
        if tid == int(track_id):
            return name
    return f"#{int(track_id)}"


@primitive(status="locked")
def scene_diff(before, after, tracker=None, background=None, connectivity=8, roi=None):
    """What changed between two grids, in objects and relations.

    Args:
        before (array-like | dict): Grid or frame before a transition.
        after (array-like | dict): Grid or frame after it.
        tracker, background, connectivity, roi: As in ``scene``.

    Returns:
        dict: ``moved`` ``{id: (dx, dy)}`` (centroid shift of objects in
            both scenes), ``resized`` ``{id: (cells_before, cells_after)}``
            (a bar or budget that grows or shrinks), ``reshaped`` (same
            size, different shape), ``recolored`` ``{id: (colors_before,
            colors_after)}`` (a tile that toggles), ``appeared`` and
            ``vanished`` (ids),
            ``relations_added`` and ``relations_removed`` as
            ``[(relation, i, j), ...]`` over the objects present in both,
            and ``text``, one line summarising all of it (``"no change"``
            when nothing differs).
    """
    import numpy as np
    if tracker is None:
        tracker = track_objects(background=background, connectivity=connectivity, roi=roi)
    a = scene(before, tracker, background, connectivity, roi)
    b = scene(after, tracker, background, connectivity, roi)
    ids_a, ids_b = set(a["ids"]), set(b["ids"])
    common = sorted(ids_a & ids_b)
    moved, resized, reshaped, recolored = {}, {}, [], {}
    for i in common:
        oa, ob = a["objects"][i], b["objects"][i]
        d = (int(round(ob["centroid"][0] - oa["centroid"][0])), int(round(ob["centroid"][1] - oa["centroid"][1])))
        if oa["colors"] != ob["colors"]:
            recolored[i] = (oa["colors"], ob["colors"])
        if oa["size"] != ob["size"]:
            resized[i] = (oa["size"], ob["size"])
        elif oa["shape_key"] != ob["shape_key"]:
            reshaped.append(i)
        elif d != (0, 0):
            moved[i] = d
    ia = np.array([a["ids"].index(i) for i in common], dtype=int)
    ib = np.array([b["ids"].index(i) for i in common], dtype=int)
    added, removed = [], []
    for name in a["relations"]:
        ra = a["relations"][name][np.ix_(ia, ia)]
        rb = b["relations"][name][np.ix_(ib, ib)]
        for r, c in zip(*np.nonzero(rb & ~ra)):
            added.append((name, common[r], common[c]))
        for r, c in zip(*np.nonzero(ra & ~rb)):
            removed.append((name, common[r], common[c]))
    L = object_label
    parts = []
    if moved:
        parts.append("moved " + ", ".join(f"{L(i)} by ({dx},{dy})" for i, (dx, dy) in moved.items()))
    if recolored:
        parts.append("recolored " + ", ".join(f"{L(i)} {a_}->{b_}" for i, (a_, b_) in recolored.items()))
    if resized:
        parts.append("resized " + ", ".join(f"{L(i)} {a_}->{b_} cells" for i, (a_, b_) in resized.items()))
    if reshaped:
        parts.append("reshaped " + ", ".join(L(i) for i in reshaped))
    if ids_b - ids_a:
        parts.append("appeared " + ", ".join(L(i) for i in sorted(ids_b - ids_a)))
    if ids_a - ids_b:
        parts.append("vanished " + ", ".join(L(i) for i in sorted(ids_a - ids_b)))
    if added:
        parts.append("now " + ", ".join(f"{n}({L(i)},{L(j)})" for n, i, j in added[:8]) + (" ..." if len(added) > 8 else ""))
    if removed:
        parts.append("no longer " + ", ".join(f"{n}({L(i)},{L(j)})" for n, i, j in removed[:8]) + (" ..." if len(removed) > 8 else ""))
    return {"moved": moved, "resized": resized, "reshaped": reshaped, "recolored": recolored,
            "appeared": sorted(ids_b - ids_a), "vanished": sorted(ids_a - ids_b),
            "relations_added": added, "relations_removed": removed,
            "text": "; ".join(parts) if parts else "no change"}


@primitive(status="locked")
def find_objects(grid, background=None, connectivity=4, colors=None, roi=None, color=None, merge=False):
    """Extract colour-connected components from a grid.

    Args:
        grid (array-like): Two-dimensional grid-like value.
        background (int | Iterable[int] | None): Colour, or several
            colours, to exclude. If omitted, uses ``background_colors`` of
            the region being searched, so a multi-colour background (a
            checkerboard, a floor plus a frame, a sky over ground) is
            excluded as a whole. Pass a single colour to keep the other
            background colours as objects.
        connectivity (int): ``4`` for edge adjacency or ``8`` for edge and
            corner adjacency.
        colors (Iterable[int] | None): Optional colour IDs to retain before
            component extraction.
        roi (tuple[int, int, int, int] | None): Inclusive region of interest
            ``(x0, y0, x1, y1)``, the same convention as ``render_grid``.
            Detection runs on that crop only; components touching the ROI
            edge are clipped to it. Defaults to the whole grid.
        color (int | None): Shorthand for ``colors=[color]``: keep only
            components of this one colour.
        merge (bool): ``True`` clusters touching non-background cells
            regardless of colour, so a two-colour sprite or a glyph on its
            tile is one object (``color`` is then its dominant colour and
            ``colors`` lists all of them). ``False`` (default) keeps one
            object per colour-connected component.

    Returns:
        list[dict]: Object dictionaries ordered by decreasing size. Each
            dictionary has ``color``, ``cells``, ``size``, inclusive ``bbox``,
            local boolean ``mask``, ``centroid``, ``center``, ``radius``,
            all in full-grid coordinates even when ``roi`` is given, plus
            ``colors`` (sorted colour list), ``shape_key`` (the mask's
            shape up to rotation and flip, see ``shape_signature``) and
            ``orientation`` (the D4 transform from that canonical shape to
            this one).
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
            shape_key, orientation = shape_signature(mask)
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
                "shape_key": shape_key,
                "orientation": orientation,
            })
    return sorted(objects, key=lambda o: -o["size"])


@primitive(status="defined")
def is_won(grid):
    """Determine whether a grid shows the current level completed.

    Level completion is what the recorded frames signal with an increased
    ``levels_completed`` (or a ``"WIN"`` state on the last level).

    Args:
        grid (np.ndarray): Two-dimensional NumPy grid, recorded or predicted.

    Returns:
        bool: ``True`` exactly for level-completing grids, ``False`` otherwise.

    Raises:
        NotImplementedError: Until a game-specific rule has been inferred and
            verified against recorded winning and non-winning frames.
    """
    raise NotImplementedError(
        "is_won(grid) is not written yet."
    )


@primitive(status="defined")
def is_game_over(grid):
    """Determine whether a grid is a losing state.

    A losing state is what the recorded frames signal with a ``"GAME_OVER"``
    state.

    Args:
        grid (np.ndarray): Two-dimensional NumPy grid, recorded or predicted.

    Returns:
        bool: ``True`` exactly for losing grids and ``False`` otherwise.

    Raises:
        NotImplementedError: Until a game-specific rule has been inferred and
            verified against recorded losing and non-losing frames.

    Notes:
        An edge strip that advances on most steps may encode a timer or step
        budget. Include it when it distinguishes losing grids.
    """
    raise NotImplementedError(
        "is_game_over(grid) is not written yet."
    )


@primitive(status="locked")
def world_model_action0(grid):
    """Predict the grid after RESET: the current level's start grid.

    A RESET restarts the current level and costs one action; what it shows
    is ``inputs["level_start"]``, which the harness keeps up to date, so this
    rule never needs writing. A RESET played when nothing has been played
    since the level started, or after a WIN, restarts the whole game
    instead (back to level 1) and is not modelled here.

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
        action (int): Action id 1-7, as in a frame's ``action_input["id"]``;
            ACTION6 is the click.
        x (int | None): Click column. Required only for action 6.
        y (int | None): Click row. Required only for action 6.

    Returns:
        dict: Dictionary with the complete predicted ``grid`` and a ``state``
        of ``"WIN"`` (the level is completed), ``"GAME_OVER"``,
        ``"NOT_FINISHED"``, or ``"UNKNOWN"`` when ``is_won`` or
        ``is_game_over`` is not written yet and neither fired.

    Raises:
        ValueError: If the action is unknown, click coordinates are missing,
            or coordinates are supplied for a non-click action.
        NotImplementedError: If the selected action rule has not yet been
            implemented.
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
def verify_world_model(frames=None, latest_frame=None, relations=True):
    """Check the current world model against every recorded transition.

    ``verify_world_model()`` checks ``inputs["frames"]``;
    ``verify_world_model(frames, latest_frame)`` takes the same arguments
    as ``plan`` (``latest_frame`` is appended when it is not already last).
    With ``relations`` (default) each failure also carries ``relations``:
    what differs between the predicted and the actual grid in object terms
    (``scene_diff``: which object is misplaced, which contact or alignment
    the rules got wrong), for the first ten failures.

    Two independent checks run over the frames with a non-empty grid:

    - Transitions: each recorded step is replayed with ``world_model`` from
      its predecessor, and the predicted grid and state are compared with
      the recorded frame.
    - Predicates: ``is_won`` and ``is_game_over`` are evaluated on every
      recorded grid itself, so they are checked even where the action rule
      is missing or wrong. A frame counts as won when its
      ``levels_completed`` exceeds the previous frame's or its state is
      ``"WIN"``; as lost when its state is ``"GAME_OVER"``.

    Args:
        frames (list[dict]): Ordered frame observations. Each non-empty grid
            after the first is compared with its predecessor using the later
            frame's action and optional click coordinates.

    Returns:
        dict: Verification report containing:

        - ``checked``, ``passed``, and ``failed`` transition counts.
        - ``failures`` with each failing step's action, up to 20 wrong cells,
          and an optional ``(predicted_state, actual_state)`` pair.
        - ``predicate_failures`` with each frame where ``is_won`` or
          ``is_game_over`` disagrees with the truth: ``step`` (index into
          the non-empty frames), ``predicate``, ``predicted``, ``actual``.
        - ``unknown`` mapping unimplemented action ids, and the names
          ``"is_won"`` / ``"is_game_over"`` when those are unimplemented,
          to their exception messages.
        - ``ignored_cells``: ``strip``, the cells of a border band (3 rows
          or columns from an edge) that change on at least half of the
          recorded steps, i.e. a timer or step budget; ``systematic``, up
          to 64 cells wrong in at least 80% of the failing steps, i.e. a
          decoration or HUD detail the rules get wrong by a constant.
          Neither counts as a failure: the rules are judged on gameplay
          cells only. Fix a systematic set once, or leave it.
        - ``uncertainty`` mapping offered action ids to smoothed estimated
          error rates ``plan`` discounts rollouts by.

    Notes:
        Reset actions are ignored. A rule that raises ``NotImplementedError``
        is reported as unknown rather than counted as a failed prediction.
        A level-clearing frame is checked on its first sub-frame, the grid
        on which the level was completed; its last sub-frame is already the
        next level's start.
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
    counts = {action: [0, 0] for action in actions}  # checked, failed

    def truth(previous, current):
        levels = current.get("levels_completed") or 0
        before = (previous.get("levels_completed") or 0) if previous is not None else levels
        won = current.get("state") == "WIN" or levels > before
        over = current.get("state") == "GAME_OVER"
        return "WIN" if won else "GAME_OVER" if over else "NOT_FINISHED"

    # Predicates, on the recorded grids themselves.
    # A level-clearing frame carries several sub-frames and its last one is
    # already the next level's start, so both checks below look at its first
    # sub-frame, the grid on which the level was completed.
    predicate_failures = []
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
            if predicted != (actual == positive):
                predicate_failures.append({
                    "step": index,
                    "predicate": name,
                    "predicted": predicted,
                    "actual": actual == positive,
                })

    # HUD cells: a timer or step-budget strip along the border changes on
    # most recorded steps whatever the action; the rules are not judged on it.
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

    # Transitions, replayed with the action rules.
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

    # Systematic cells: the same few cells wrong in nearly every failing
    # step (a decoration or HUD detail the rules get wrong by a constant).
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

    tracker = None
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
        if relations and wrong and len(failures) < 10:
            try:
                if tracker is None:
                    tracker = track_objects(shown)
                failure["relations"] = scene_diff(predicted_grid, actual_grid, tracker)["text"]
            except Exception as exc:
                failure["relations"] = f"scene_diff failed: {type(exc).__name__}: {exc}"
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
        "unknown": unknown,
        "uncertainty": {
            action: 1.0 if action in unknown else (failed + 2 * prior) / (tested + 2)
            for action, (tested, failed) in counts.items()
            if action in offered
        },
    }


@primitive(status="locked")
def simulate_plan(actions, latest_frame=None):
    """Play a plan in the world model and say whether it clears the level.

    Use it before submitting: on a plan from ``plan`` to see how many steps
    it needs and that it ends in a predicted WIN, and on a hand-written
    sequence to check it is worth bursting. The simulation stops at the
    first predicted WIN, GAME_OVER, no-op (the harness drops the rest of a
    plan at an action that leaves the frame unchanged) or unknown rule.

    Args:
        actions (list[dict] | dict): The plan, ``[{"id": <0-7>, "data":
            {...}}, ...]`` or the dict ``plan`` returns.
        latest_frame (dict | None): Frame to start from; defaults to
            ``inputs["latest_frame"]``.

    Returns:
        dict: ``win`` (bool, the model predicts the level cleared),
            ``win_at`` (1-based number of actions to the win, or None),
            ``steps`` (actions simulated), ``final_state`` (``"WIN"``,
            ``"GAME_OVER"``, ``"NOT_FINISHED"`` or ``"UNKNOWN"``),
            ``problem`` (None, or ``"no-op at action i"``, ``"unknown rule
            for action a"``, ``"GAME_OVER at action i"``), ``trajectory``
            (per action: ``action``, ``changed_cells``, ``change`` from
            ``describe_change``, ``state``) and ``final_grid``.
    """
    import numpy as np
    if isinstance(actions, dict):
        actions = actions.get("actions") or []
    if latest_frame is None:
        latest_frame = inputs["latest_frame"]
    grid = np.asarray(latest_frame["frame"][-1], dtype=np.int64)
    trajectory, problem, state, win_at = [], None, "NOT_FINISHED", None
    try:
        tracker = track_objects()
    except Exception:
        tracker = None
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
        if tracker is not None and changed:
            try:
                change = scene_diff(grid, after, tracker)["text"] + f" ({changed} cells)"
            except Exception:
                pass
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
def describe_scene(grid=None, tracker=None, relations=("contact", "inside", "overlap", "same_shape", "same_color"), background=None):
    """The abstract state as a short text: objects and the relations that hold.

    Print this, never the raw ``scene`` dict (its ``cells`` and masks are
    thousands of numbers). One line per object, then the true relations of
    the kinds asked for, using the names from ``name_objects``.

    Args:
        grid (array-like | dict | None): Grid or frame; defaults to
            ``inputs["latest_frame"]``.
        tracker (dict | None): As in ``scene``.
        relations (tuple[str]): Relation names to list (see ``scene``);
            ``()`` lists none, ``None`` lists every kind.
        background (int | Iterable[int] | None): As in ``find_objects``.

    Returns:
        str: Lines ``<label>: colours [..] box (x0,y0)-(x1,y1) size N
            <movable|static> <orientation>`` followed by ``relation(a, b)``
            lines (symmetric relations once).
    """
    import numpy as np
    if grid is None:
        grid = inputs["latest_frame"]
    sc = scene(grid, tracker, background=background)
    ids, names, objs, A = sc["ids"], sc["names"], sc["objects"], sc["attributes"]
    lines = []
    for k, i in enumerate(ids):
        o = objs[i]
        x0, y0, x1, y1 = o["bbox"]
        lines.append(f"{names[i]}: colours {o['colors']} box ({x0},{y0})-({x1},{y1}) size {o['size']} "
                     f"{'movable' if A['movable'][k] else 'static'} {A['orientation'][k]}")
    kinds = list(sc["relations"]) if relations is None else [r for r in relations if r in sc["relations"]]
    symmetric = {"contact", "overlap", "same_shape", "same_color", "same_orientation", "aligned_row", "aligned_col", "rot180"}
    for name in kinds:
        m = sc["relations"][name]
        pairs = np.argwhere(np.triu(m, 1) if name in symmetric else m)
        for a, b in pairs[:40]:
            lines.append(f"{name}({names[ids[a]]}, {names[ids[b]]})")
        if len(pairs) > 40:
            lines.append(f"... {len(pairs) - 40} more {name}")
    return "\n".join(lines)


@primitive(status="locked")
def scene_signature(grid, tracker=None):
    """Two hashable signatures of a grid's abstract state, for novelty tests.

    Args:
        grid (array-like): Grid to summarise.
        tracker (dict | None): ``track_objects`` output (see ``scene``).

    Returns:
        tuple[bytes, bytes]: ``(relations, boxes)``: the object ids present
            plus every relation matrix of ``scene`` packed to bits, and the
            same ids plus every object's bounding box. Two grids with equal
            ``relations`` show the same objects in the same relations; equal
            ``boxes`` means the same objects in the same places.
    """
    import numpy as np
    sc = scene(grid, tracker)
    ids = np.array(sc["ids"], dtype=np.int64).tobytes()
    rel = b"".join(np.packbits(sc["relations"][k]).tobytes() for k in sorted(sc["relations"]))
    boxes = np.array([sc["objects"][i]["bbox"] for i in sc["ids"]], dtype=np.int64).tobytes()
    return ids + rel, ids + boxes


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

    Deterministic graph search, no heuristics. The states reachable from
    ``latest_frame`` are expanded breadth first: every offered action id,
    plus RESET (id 0, back to ``inputs["level_start"]`` at cost 1), is
    applied with ``world_model``, and identical predicted grids become one
    node.
    
    ``"GAME_OVER"`` states are kept as dead ends and never expanded. The
    explored graph is then solved with ``scipy.sparse.csgraph.dijkstra``:
    an edge costs ``1`` plus the per-action error rate measured by
    ``verify_world_model``, so among equally short plans the one that relies
    on better-verified actions is preferred.

    Target, in order: the cheapest predicted ``"WIN"`` state; otherwise a
    chain of probes through states never observed in ``frames``, preferring
    at each hop a state that creates a NEW RELATION between objects
    (``scene``: a first contact, an alignment, a match of shapes) over one
    that merely moves something to a new place over one that only differs
    in pixels, so probes head for the states where objectives live; up to
    ``probes`` hops, so one plan gathers several pieces of new evidence. The result only
    depends on ``frames`` and the world model: same inputs, same plan.

    Expansion stops at ``horizon`` depth, after ``max_expansions`` rollouts,
    after ``time_budget`` seconds of wall clock, or once the depth holding the
    first predicted win is fully expanded, whichever comes first.

    Args:
        frames (list[dict]): Complete observed frame history, oldest first;
            defaults to ``inputs["frames"]``.
        latest_frame (dict): Frame observation to plan from; defaults to
            ``inputs["latest_frame"]``.
        time_budget (float, optional): Wall-clock seconds allowed for the
            expansion. Defaults to 20.0.
        max_expansions (int, optional): Maximum number of world-model
            rollouts. Defaults to 4000.
        horizon (int, optional): Maximum plan length. Defaults to 60.
        probes (int, optional): When no win is predicted, how many
            unobserved states the probe plan chains through. Defaults to 5;
            a probe plan is also cut at 10 actions, so a wrong model costs
            at most that many.

    Returns:
        dict: An action plan ``{"actions": [...]}``. Each action has the
            shape of a frame's ``action_input``: ``id`` (1-7) and ``data``
            (``x``/``y`` for ACTION6, else empty). Contains one unverified
            action when nothing reachable improves on the start, and no
            actions when none is offered.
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
    # RESET (0) is always available: it restarts the level on inputs["level_start"].
    available = [0] + [a for a in (latest_frame.get("available_actions") or range(1, 8)) if 1 <= a <= 7]
    simple = [(a, None, None) for a in available if a != 6]
    report = verify_world_model(frames, relations=False)
    uncertainty = report["uncertainty"]
    # A timer or budget strip ticks on every step: two grids that differ only
    # there are the same state, else every probe looks like new evidence and
    # the search wanders along the strip (vc33 lost 40 clicks to it).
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

    # -- expand: breadth-first over state keys ---------------------------------
    grids = [grid]
    states = ["NOT_FINISHED"]
    depth = [0]
    keys = {key_of(grid): 0}
    edges = {}          # (u, v) -> (cost, action, x, y); cheapest edge per pair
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
            if v == u:
                continue  # no-op action: nothing to travel along
            cost = 1.0 + float(uncertainty.get(action, 0.0 if action == 0 else 0.5))
            if (u, v) not in edges or cost < edges[(u, v)][0]:
                edges[(u, v)] = (cost, action, x, y)

    if not edges:
        return plan_probe(grid, available)

    # -- solve: cheapest path from the start to the chosen target --------------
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
        return {"actions": path_to(0, target, dist, pred)}

    # No predicted win: chain probes through unobserved states, relations first.
    novel = {
        v for v in reachable
        if states[v] != "GAME_OVER" and key_of(grids[v]) not in seen
    }
    if not novel:
        return plan_probe(grid, available)

    # Relation-space signatures of the recorded history and of candidates
    # (evaluated lazily, nearest first, at most `budget` scenes per hop).
    tracker, seen_rel, seen_box, sig_cache = None, set(), set(), {}
    try:
        tracker = track_objects(frames)
        for f in frames:
            if f.get("frame"):
                r, b = scene_signature(f["frame"][-1], tracker)
                seen_rel.add(r)
                seen_box.add(b)
    except Exception:
        tracker = None

    def signature(v):
        if v not in sig_cache:
            sig_cache[v] = scene_signature(grids[v], tracker)
        return sig_cache[v]

    def pick(candidates, budget=40):
        ordered = sorted(candidates, key=lambda v: (dist[v], v))
        if tracker is None:
            return ordered[0]
        best_box = None
        for v in ordered[:budget]:
            r, b = signature(v)
            if r not in seen_rel:
                return v
            if best_box is None and b not in seen_box:
                best_box = v
        return best_box if best_box is not None else ordered[0]

    path, source = [], 0
    probe_horizon = min(int(horizon), 10)
    for _ in range(max(1, int(probes))):
        candidates = [v for v in novel if np.isfinite(dist[v]) and v != source]
        if not candidates:
            break
        target = pick(candidates)
        path.extend(path_to(source, target, dist, pred))
        novel.discard(target)
        if tracker is not None:
            r, b = signature(target)
            seen_rel.add(r)
            seen_box.add(b)
        source = target
        if len(path) >= probe_horizon or not novel:
            break
        dist, pred = dijkstra(graph, directed=True, indices=source, return_predecessors=True)
    return {"actions": path[:probe_horizon]}

################################################################################
## Compositional Language Model
################################################################################

def build_native_tools(primitive_library, sandbox=None, memory_path=None):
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
        memory_path (Path | None): Host-side path to ``MEMORY.md``. When
            provided, memory writes are mirrored there for inspection and
            reuse by future agent processes.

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
        """Reads the game briefing file.

        Returns:
            dict[str, str]: Dictionary containing ``/MEMORY.md`` text under
            ``"content"``.
        """
        if memory_path is not None and Path(memory_path).exists():
            return {"content": Path(memory_path).read_text(encoding="utf-8")}
        result = await sandbox.read_file(f"/{MEMORY_FILE}")
        content = result.get("content", "") if isinstance(result, dict) else str(result)
        return {"content": content}

    async def update_memory(content: str, old: Optional[str] = None):
        """Updates the game briefing file.

        Args:
            content (str): Replacement contents for ``/MEMORY.md`` when
                ``old`` is omitted, or replacement text for the matched
                substring when ``old`` is provided.
            old (str | None): Optional exact substring to replace. When set,
                it must appear exactly once in the current memory.

        Returns:
            dict[str, int | str]: Number of characters written under
            ``"written"`` and update mode under ``"mode"``. Returns an
            ``"error"`` string when ``old`` is absent or ambiguous.
        """
        current = ""
        if memory_path is not None and Path(memory_path).exists():
            current = Path(memory_path).read_text(encoding="utf-8")
        elif sandbox is not None:
            result = await sandbox.read_file(f"/{MEMORY_FILE}")
            current = result.get("content", "") if isinstance(result, dict) else str(result)
        if old is None:
            updated = content
            mode = "replace"
        else:
            count = current.count(old)
            if count != 1:
                LOG.info("memory edit refused: old matched %d time(s)", count)
                return {"error": f"old string matched {count} time(s), expected 1"}
            updated = current.replace(old, content, 1)
            mode = "edit"
        await sandbox.write_file(f"/{MEMORY_FILE}", updated)
        if memory_path is not None:
            Path(memory_path).parent.mkdir(parents=True, exist_ok=True)
            Path(memory_path).write_text(updated, encoding="utf-8")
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
    ``native_tools`` and adds ``primitive_library`` and ``memory_path``.

    Args:
        primitive_library (DependencyGraph | None): Library grown and verified
            by executed snippets. Defaults to a new ``DependencyGraph`` using
            ``DEFAULT_GRAPH_URI``.
        memory_path (Path | str | None): Host-side ``MEMORY.md`` path mirrored
            by memory tools for inspection and future runs.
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
        memory_path=None,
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
            memory_path (Path | str | None): Host-side memory file path.
        """
        self.primitive_library = primitive_library or DependencyGraph()
        self.memory_path = Path(memory_path) if memory_path is not None else None
        # `search_primitives` and `read_primitives` are what the LM consults
        # to decide what to write next, so they are native tool calls rather
        # than functions inside the sandbox. Ahead of the caller's own.
        native_tools = [
            *build_native_tools(
                self.primitive_library,
                sandbox,
                memory_path=self.memory_path,
            ),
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
    # Explore-then-replay: play 1 is an LLM-free curiosity exploration (all
    # frames kept), then a full reset opens play 2, the scored one, where the
    # usual investigate/plan loop runs with REPLAY_ACTIONS actions.
    EXPLORE_ACTIONS = int(os.getenv("EXPLORE_ACTIONS", "200"))
    EXPLORE_SECONDS = float(os.getenv("EXPLORE_SECONDS", "600"))
    REPLAY_ACTIONS = 80
    MAX_ACTIONS = EXPLORE_ACTIONS + 20 + REPLAY_ACTIONS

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
        self.phase = "explore" if self.EXPLORE_ACTIONS > 0 else "replay"
        self.explore_t0: float | None = None
        self.explore_actions = 0
        self.replay_start_step: int | None = None
        self.seen_rel: set = set()
        self.seen_box: set = set()
        self.explore_stats: dict = {}
        self.explore_last_key = None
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
                memory_path=None,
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

    def signature(self, grid) -> tuple:
        """Id-free abstract signature of a grid: the set of core relations
        between (colours, shape) descriptors, and the set of object placements."""
        g = np.asarray(grid)
        tracker = {"tracks": [], "per_step": [], "params": {"background": None, "connectivity": 8, "roi": None}}
        sc = scene(g, tracker)
        desc = {i: (tuple(o["colors"]), o["shape_key"]) for i, o in sc["objects"].items()}
        rel = set()
        for name in ("contact", "inside", "overlap", "same_shape", "aligned_row", "aligned_col"):
            m = sc["relations"].get(name)
            if m is None:
                continue
            for a, b in zip(*np.nonzero(m)):
                rel.add((name, desc[sc["ids"][a]], desc[sc["ids"][b]]))
        boxes = frozenset((desc[i], tuple(o["bbox"])) for i, o in sc["objects"].items())
        return frozenset(rel), boxes

    def since_start(self, frames: list[FrameData]) -> int:
        """Actions played since the last RESET (0 = fresh level start)."""
        n = 0
        for i in range(len(frames) - 1, -1, -1):
            if self.actions_at.get(i, (0, {}))[0] == 0:
                break
            n += 1
        return n

    def explore_step(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        """Play 1: curiosity-driven exploration without the LLM. Actions are
        chosen by a bandit over action kinds (a move id, or a click on an
        object of a given colour/shape) rewarded by the novelty of the
        resulting abstract state; on budget, a full reset opens play 2."""
        step = len(frames)
        if self.explore_t0 is None:
            self.explore_t0 = time.monotonic()
            LOG.info("explore start step=%d budget=%d actions / %.0fs", step, self.EXPLORE_ACTIONS, self.EXPLORE_SECONDS)
        grid = np.asarray(latest_frame.frame[-1])
        try:
            rel, box = self.signature(grid)
        except Exception as exc:
            LOG.info("explore signature failed: %s: %s", type(exc).__name__, exc)
            rel, box = (frozenset({("grid", grid.tobytes())}), frozenset())
        novelty = 1.0 if rel not in self.seen_rel else (0.5 if box not in self.seen_box else 0.0)
        self.seen_rel.add(rel)
        self.seen_box.add(box)
        if self.explore_last_key is not None:
            st = self.explore_stats.setdefault(self.explore_last_key, [0, 0.0])
            st[0] += 1
            st[1] += novelty
        elapsed = time.monotonic() - self.explore_t0
        if self.explore_actions >= self.EXPLORE_ACTIONS or elapsed >= self.EXPLORE_SECONDS:
            since = self.since_start(frames)
            action = GameAction.RESET
            if since > 0:
                LOG.info("explore done step=%d actions=%d %.0fs relations=%d placements=%d -> RESET (level) then RESET (full)",
                         step, self.explore_actions, elapsed, len(self.seen_rel), len(self.seen_box))
                action.reasoning = "explore done: level reset before the full reset"
            else:
                LOG.info("FULL RESET step=%d -> play 2 (replay) starts; %d frames of history kept", step, len(frames) + 1)
                action.reasoning = "full reset: replay play"
                self.phase = "replay"
                self.replay_start_step = step + 1
                self.plan.clear()
            self.explore_last_key = None
            self.actions_at[len(frames)] = (0, {})
            return action
        available = [a for a in ACTIONS if not latest_frame.available_actions or a in latest_frame.available_actions] or list(ACTIONS)
        candidates = []
        for a in available:
            if a == 6:
                targets = [(x, y) for _, x, y in plan_click_targets(grid)]
                random.shuffle(targets)
                for x, y in targets[:12] + [(random.randrange(64), random.randrange(64)) for _ in range(3)]:
                    candidates.append((6, {"x": int(x), "y": int(y)}, ("click", int(grid[y, x]))))
            else:
                candidates.append((a, {}, ("move", a)))
        total = sum(n for n, _ in self.explore_stats.values()) + 1
        def ucb(key):
            n, sc = self.explore_stats.get(key, [0, 0.0])
            return (sc / n if n else 1.0) + 0.7 * float(np.sqrt(np.log(total + 1) / (n + 1))) + random.random() * 1e-3
        a, data, key = max(candidates, key=lambda c: ucb(c[2]))
        action = GameAction.from_id(a)
        if action.is_complex():
            action.set_data(data)
        action.reasoning = f"explore: {key}"
        self.explore_last_key = key
        self.explore_actions += 1
        self.actions_at[len(frames)] = (int(action.value), dict(data))
        if self.explore_actions % 10 == 1 or self.explore_actions == self.EXPLORE_ACTIONS:
            LOG.info("explore step=%d action #%d %s%s novelty_of_last=%.1f relations=%d placements=%d levels=%d",
                     step, self.explore_actions, action.name, f"@{data.get('x')},{data.get('y')}" if data else "",
                     novelty, len(self.seen_rel), len(self.seen_box), latest_frame.levels_completed)
        return action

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

        if self.phase == "explore" and latest_frame.frame:
            self.levels = latest_frame.levels_completed
            self.last_frame = latest_frame.frame
            return self.explore_step(frames, latest_frame)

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
