#!/usr/bin/env python3
"""Summarize an agent run from ``last_run.log``.

The log mixes three sources: ``play_local.py`` prints, ``[AGENT]`` progress
lines from ``agent/my_agent.py``, and Synalinks debug blocks (one per module
call, inputs and outputs). This script rebuilds the run from them::

    python analyze.py                 # summary of last_run.log
    python analyze.py run.log -t 40   # last 40 agent events
    python analyze.py run_*.log       # several parallel runs: one per-game table
    python analyze.py --errors        # every distinct sandbox error, with its snippet
    python analyze.py --reasoning     # last model reasoning excerpt
    python analyze.py --memory        # last MEMORY.md written by the model
    python analyze.py --json          # machine-readable summary
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

BLOCK_START = re.compile(r"^(?:\(DEBUG\) )?\[Synalinks\]\s*$")
AGENT_LINE = re.compile(r"^\[AGENT\] (\d\d:\d\d:\d\d) (.*)$")
STAMP_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \| (\w+) \| (.*)$")
GAME_LINE = re.compile(r"^=== \[(\d+)/(\d+)\] (\S+) ===$")
RESULT_LINE = re.compile(r"^\s+→ state=(\S+), levels_completed=(\d+)(.*)$")
SUMMARY_LINE = re.compile(r"^\s+(\S+)\s+levels=\s*(\d+)\s+actions=\s*(\d+)\s+state=(\S+)$")
SCORE_LINE = re.compile(r"^Aggregate scorecard score: (.*)$")
GAME_ID_FIELD = re.compile(r'"game_id": "([^"]+)"')
GUID_FIELD = re.compile(r'"guid": "([0-9a-fA-F-]{8,})"')
ROOT_URL = "https://three.arcprize.org"
KV = re.compile(r"(\w+)=(\[[^\]]*\]|\S+)")


# --------------------------------------------------------------------------- parsing

def parse_log(path):
    """Split a log into plain lines, agent events, and Synalinks blocks."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    plain, agent, blocks = [], [], []
    i, n, game = 0, len(lines), None
    while i < n:
        line = lines[i]
        g = GAME_LINE.match(line)
        if g:
            game = g.group(3)
        if BLOCK_START.match(line):
            j = i + 1
            while j < n and not BLOCK_START.match(lines[j]) and not AGENT_LINE.match(lines[j]) \
                    and not GAME_LINE.match(lines[j]) and not RESULT_LINE.match(lines[j]) \
                    and not lines[j].startswith("[HARNESS]"):
                j += 1
            blocks.append(parse_block(lines[i + 1:j]))
            i = j
            continue
        m = AGENT_LINE.match(line)
        if m:
            event = parse_agent(m.group(1), m.group(2))
            event["game"] = game
            agent.append(event)
        else:
            plain.append(line)
        i += 1
    return plain, agent, blocks


def parse_replays(path):
    """Per game section: the versioned game id and the last guid seen in its frames."""
    games, current = OrderedDict(), None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = GAME_LINE.match(line.rstrip("\n"))
            if m:
                current = m.group(3)
                games.setdefault(current, {"game": current, "game_id": None, "guid": None})
                continue
            if current is None:
                continue
            m = GAME_ID_FIELD.search(line)
            if m and m.group(1).startswith(current):
                games[current]["game_id"] = m.group(1)
            m = GUID_FIELD.search(line)
            if m:
                games[current]["guid"] = m.group(1)
    for g in games.values():
        gid = g["game_id"] or g["game"]
        g["replay_url"] = f"{ROOT_URL}/replay/{gid}/{g['guid']}" if g["guid"] else None
    return list(games.values())


def parse_block(lines):
    """Parse one Synalinks debug block into a dict."""
    block = {"kind": None, "payload": None, "raw": None}
    head, body_start = {}, None
    for k, line in enumerate(lines):
        m = re.match(r"^(Call ID|Parent call ID|Module|Module Name|Module Description): ?(.*)$", line)
        if m and body_start is None:
            head[m.group(1)] = m.group(2).strip()
            continue
        if line.startswith("Keyword Arguments:"):
            block["kind"], body_start = "input", k + 1
            break
        if line.startswith("Data Model JSON Schema:"):
            block["kind"], body_start = "schema", k + 1
            break
        if line.startswith("Data Model JSON:"):
            block["kind"], body_start = "output", k + 1
            break
    block.update({
        "call": head.get("Call ID"),
        "parent": head.get("Parent call ID"),
        "module": head.get("Module"),
        "name": head.get("Module Name"),
    })
    if body_start is not None and block["kind"] != "schema":
        raw = "\n".join(lines[body_start:]).strip()
        block["raw"] = raw
        block["payload"] = load_json(raw)
    return block


def load_json(raw):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    try:
        value, _ = json.JSONDecoder().raw_decode(raw)
        return value
    except json.JSONDecodeError:
        return None


def parse_agent(stamp, message):
    event = {"time": stamp, "message": message}
    event.update({k: v for k, v in KV.findall(message)})
    head = message.split()[0]
    if head == "snippet":
        event["kind"] = "snippet"
    elif head == "investigate":
        event["kind"] = "investigate_start" if " start " in message else (
            "investigate_fail" if "FAILED" in message else "investigate_done")
    elif head == "memory":
        event["kind"] = "memory"
    elif head == "LEVEL":
        event["kind"] = "level"
    elif " play " in message:
        event["kind"] = "play"
    elif "RESET" in message:
        event["kind"] = "reset"
    elif head in ("init", "ready"):
        event["kind"] = head
    else:
        event["kind"] = "other"
    return event


def to_seconds(stamp):
    t = datetime.strptime(stamp, "%H:%M:%S")
    return t.hour * 3600 + t.minute * 60 + t.second


def elapsed(events):
    if len(events) < 2:
        return 0
    delta = to_seconds(events[-1]["time"]) - to_seconds(events[0]["time"])
    return delta + 86400 if delta < 0 else delta


# --------------------------------------------------------------------------- analysis

def first_error_line(error):
    lines = [l for l in str(error).strip().splitlines() if l.strip()]
    return lines[-1][:160] if lines else str(error)[:160]


def normalize_error(line):
    """Collapse numbers so equal error shapes group together."""
    return re.sub(r"\d+", "N", line)


def analyze(plain, agent, blocks, replays=()):
    summary = OrderedDict()

    # Header from plain lines.
    stamps = [STAMP_LINE.match(l) for l in plain]
    stamps = [m for m in stamps if m]
    summary["command"] = next((l for l in plain if "play_local.py" in l and not l.startswith(" ")), None)
    summary["started"] = stamps[0].group(1) if stamps else None
    summary["games"] = [m.group(3) for m in map(GAME_LINE.match, plain) if m]
    summary["scorecard"] = next((m.group(3).split()[-1] for m in stamps if "Created new scorecard" in m.group(3)), None)
    summary["results"] = [
        {"state": m.group(1), "levels": int(m.group(2)), "rest": m.group(3).strip(" ,")}
        for m in map(RESULT_LINE.match, plain) if m
    ]
    summary["final_summary"] = [
        {"game": m.group(1), "levels": int(m.group(2)), "actions": int(m.group(3)), "state": m.group(4)}
        for m in map(SUMMARY_LINE.match, plain) if m
    ]
    summary["score"] = next((m.group(1) for m in map(SCORE_LINE.match, plain) if m), None)
    summary["scorecard_url"] = f"{ROOT_URL}/scorecards/{summary['scorecard']}" if summary["scorecard"] else None
    summary["replays"] = list(replays)
    summary["interrupted"] = any("KeyboardInterrupt" in l for l in plain)
    summary["timed_out"] = any(l.startswith("[HARNESS] timeout") for l in plain)
    summary["exit_code"] = next((int(m.group(1)) for m in
                                 (re.match(r"^\[HARNESS\] exit code (\d+)", l) for l in plain) if m), None)
    summary["crash"] = None
    for k, line in enumerate(plain):
        if line.startswith("Traceback (most recent call last):"):
            tail = [l for l in plain[k + 1:k + 400] if l and not l.startswith(" ")]
            summary["crash"] = tail[0] if tail else "Traceback"
    if summary["interrupted"] and summary["crash"] and "KeyboardInterrupt" in summary["crash"]:
        summary["crash"] = None

    # Agent events.
    kinds = Counter(e["kind"] for e in agent)
    plays = [e for e in agent if e["kind"] == "play"]
    summary["agent"] = {
        "events": len(agent),
        "elapsed_s": elapsed(agent),
        "first": agent[0]["time"] if agent else None,
        "last": agent[-1]["time"] if agent else None,
        "actions_played": len(plays),
        "actions_by_id": dict(Counter(e["message"].split(" play ")[1].split()[0].split("@")[0] for e in plays)),
        "resets": kinds.get("reset", 0),
        "levels_completed": [e["message"] for e in agent if e["kind"] == "level"],
        "investigations": kinds.get("investigate_done", 0),
        "investigations_failed": kinds.get("investigate_fail", 0),
        "investigation_seconds": [
            int(float(m.group(1))) for m in
            (re.search(r"done (\d+)s", e["message"]) for e in agent if e["kind"] == "investigate_done") if m
        ],
        "snippets": kinds.get("snippet", 0),
        "snippet_errors": sum(1 for e in agent if e["kind"] == "snippet" and " error=" in e["message"]),
        "snippet_seconds": sum(float(m.group(1)) for m in
                               (re.search(r"snippet #\d+ ([\d.]+)s", e["message"]) for e in agent) if m),
        "memory_updates": kinds.get("memory", 0),
        "primitives_stored": sorted({n for e in agent for m in [re.search(r"stored=(\S+)", e["message"])]
                                     if m for n in m.group(1).split(",")}),
        "primitives_verified": sorted({n for e in agent for m in [re.search(r" verified=(\S+)", e["message"])]
                                       if m for n in m.group(1).split(",")}),
        "last_state": next((e.get("state") for e in reversed(agent) if e.get("state")), None),
        "last_levels": next((e.get("levels") for e in reversed(agent) if e.get("levels")), None),
    }
    per_game = OrderedDict()
    for g in summary["games"]:
        per_game[g] = {"game": g, "actions": 0, "levels": 0, "max_level": 0, "first_level": None,
                       "minutes": 0.0, "state": None, "investigations": 0, "snippets": 0, "errors": 0}
    for e in agent:
        row = per_game.get(e.get("game"))
        if row is None:
            continue
        if e.get("state"):
            row["state"] = e["state"]
        if e["kind"] == "play":
            row["actions"] += 1
        elif e["kind"] == "level":
            m = re.search(r"levels (\d+) -> (\d+)", e["message"])
            if m:
                # the highest level the game ever reached, resets included
                row["max_level"] = max(row["max_level"], int(m.group(2)))
            if m and int(m.group(2)) < int(m.group(1)):
                continue  # a reset, not a clear
            row["levels"] += 1
            if row["first_level"] is None:
                row["first_level"] = row["actions"]
        elif e["kind"] == "investigate_done":
            row["investigations"] += 1
        elif e["kind"] == "snippet":
            row["snippets"] += 1
            row["errors"] += " error=" in e["message"]
    for g, row in per_game.items():
        evs = [e for e in agent if e.get("game") == g]
        row["minutes"] = round(elapsed(evs) / 60, 1)
    finished = {r["game"] for r in summary["final_summary"]}
    for r in summary["final_summary"]:
        row = per_game.get(r["game"])
        if row:
            row["state"], row["levels"] = r["state"], r["levels"]
            row["max_level"] = max(row["max_level"], r["levels"])
            row["actions"] = r["actions"]
    for g, row in per_game.items():
        evs = [e for e in agent if e.get("game") == g]
        row["last_event"] = evs[-1]["time"] if evs else None
        if g in finished:
            row["status"] = "done"
        elif summary["crash"]:
            row["status"] = "crash"
        elif summary["timed_out"] or summary["interrupted"]:
            row["status"] = "killed"
        elif summary["exit_code"] is not None:
            row["status"] = f"exit {summary['exit_code']}"
        else:
            row["status"] = "running"
    summary["per_game"] = list(per_game.values())
    summary["total_levels"] = sum(r["levels"] for r in per_game.values())
    summary["first_levels"] = "/".join("-" if r["first_level"] is None else str(r["first_level"])
                                       for r in per_game.values())
    summary["levels_per_game"] = "/".join(str(r["levels"]) for r in per_game.values())
    summary["max_level_per_game"] = "/".join(str(r["max_level"]) for r in per_game.values())
    last_play = plays[-1]["time"] if plays else None
    if last_play and agent:
        summary["agent"]["seconds_since_last_action"] = (to_seconds(agent[-1]["time"]) - to_seconds(last_play)) % 86400

    # Synalinks blocks.
    inputs = [b for b in blocks if b["kind"] == "input"]
    outputs = [b for b in blocks if b["kind"] == "output"]
    by_call = {}
    for b in outputs:
        by_call.setdefault(b["call"], b)
    summary["modules"] = dict(Counter(b["name"] for b in inputs if b["name"]))

    # Sandbox errors, deduplicated by call id, grouped by normalized message.
    errors, examples = Counter(), {}
    for b in inputs:
        if b["name"] != "run_python_code":
            continue
        out = by_call.get(b["call"])
        payload = out["payload"] if out else None
        if isinstance(payload, list) and payload:
            payload = payload[0]
        if isinstance(payload, dict) and payload.get("error"):
            line = first_error_line(payload["error"])
            key = normalize_error(line)
            errors[key] += 1
            examples.setdefault(key, {"error": line, "code": (b["payload"] or {}).get("code", "")})
    summary["sandbox_errors"] = [
        {"count": c, "error": examples[k]["error"], "code": examples[k]["code"]}
        for k, c in errors.most_common()
    ]

    # Submitted plans.
    submits = []
    for b in inputs:
        if b["name"] == "submit" and isinstance(b["payload"], dict):
            result = b["payload"].get("result") or {}
            actions = result.get("actions") if isinstance(result, dict) else None
            submits.append([
                f"{a.get('id')}" + (f"@{a['data'].get('x')},{a['data'].get('y')}" if a.get("data") else "")
                for a in (actions or []) if isinstance(a, dict)
            ])
    summary["submits"] = submits

    # Memory updates from the tool inputs (content is what the model wrote).
    memories = [b["payload"] for b in inputs if b["name"] == "update_memory" and isinstance(b["payload"], dict)]
    summary["last_memory"] = memories[-1] if memories else None
    # Rebuild the file: the last read_memory output, then every update after it
    # replayed (append inserts after `old`, or at the end; `old` alone edits;
    # neither replaces the file).
    text, start = None, -1
    for i, b in enumerate(blocks):
        if b["name"] == "read_memory" and b["kind"] == "output":
            payload = b["payload"][0] if isinstance(b["payload"], list) and b["payload"] else b["payload"]
            if isinstance(payload, dict) and "content" in payload:
                text, start = payload["content"], i
    if text is not None:
        for b in blocks[start + 1:]:
            if b["name"] != "update_memory" or b["kind"] != "input" or not isinstance(b["payload"], dict):
                continue
            content, old, append = b["payload"].get("content", ""), b["payload"].get("old"), b["payload"].get("append")
            if old is None and append:
                text = text.rstrip("\n") + "\n" + content.strip("\n") + "\n"
            elif old is None:
                text = content
            elif text.count(old) == 1:
                if append:
                    end = text.index(old) + len(old)
                    line_end = text.find("\n", end)
                    line_end = len(text) if line_end == -1 else line_end
                    text = text[:line_end] + "\n" + content.strip("\n") + text[line_end:]
                else:
                    text = text.replace(old, content, 1)
    summary["memory_file"] = text

    # Model outputs: reasoning + content sizes.
    reasoning = []
    for b in outputs:
        if b["module"] != "LanguageModel":
            continue
        payload = b["payload"]
        if isinstance(payload, list) and payload:
            payload = payload[0]
        if isinstance(payload, dict):
            for v in walk_values(payload):
                if isinstance(v, dict) and v.get("reasoning_content"):
                    reasoning.append(v["reasoning_content"])
    summary["llm_calls"] = len({b["call"] for b in blocks if b["module"] == "LanguageModel" and b["call"]})
    summary["reasoning_chars"] = sum(len(r) for r in reasoning)
    summary["last_reasoning"] = reasoning[-1] if reasoning else None
    return summary


def walk_values(value):
    if isinstance(value, dict):
        yield value
        for v in value.values():
            yield from walk_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk_values(v)


# --------------------------------------------------------------------------- report

def fmt_seconds(s):
    s = int(s or 0)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def print_table(rows, total_minutes, note=""):
    print(f"{'game':8} {'levels':>6} {'max':>4} {'first level':>11} {'actions':>7} {'minutes':>7} {'invest':>6} "
          f"{'snippets':>8} {'errors':>6}  {'state':13} status")
    for r in rows:
        status = r["status"] + (f" (last event {r['last_event']})" if r["status"] == "running" and r["last_event"] else "")
        print(f"{r['game']:8} {r['levels']:6} {r.get('max_level', 0):4} {('-' if r['first_level'] is None else r['first_level']):>11} "
              f"{r['actions']:7} {r['minutes']:7.1f} {r['investigations']:6} {r['snippets']:8} "
              f"{r['errors']:6}  {(r['state'] or '?'):13} {status}")
    first = "/".join("-" if r["first_level"] is None else str(r["first_level"]) for r in rows)
    per_game = "/".join(str(r["levels"]) for r in rows)
    max_per_game = "/".join(str(r.get("max_level", 0)) for r in rows)
    print(f"{'TOTAL':8} {sum(r['levels'] for r in rows):6} {sum(r.get('max_level', 0) for r in rows):4} "
          f"{first:>11} {sum(r['actions'] for r in rows):7} {total_minutes:7.1f}{note}")
    games = "/".join(r["game"] for r in rows)
    print(f"{'':8} {per_game:>6}  levels per game ({games}), results.tsv column 3")
    print(f"{'':8} {max_per_game:>6}  max level per game ({games}), results.tsv column 4")


def print_report(summary, agent, args):
    a = summary["agent"]
    print(f"run     : {summary['command'] or '?'}")
    print(f"started : {summary['started'] or '?'}   games: {', '.join(summary['games']) or '?'}")
    print(f"scorecard: {summary['scorecard_url'] or '-'}")
    for r in summary["replays"]:
        print(f"replay  : {r['game_id'] or r['game']}  {r['replay_url'] or '(no guid yet)'}")
    if summary["crash"]:
        print(f"CRASH   : {summary['crash']}")
    if summary["interrupted"]:
        print("NOTE    : run was interrupted (KeyboardInterrupt)")
    if summary["timed_out"]:
        print("NOTE    : run was killed by the wall-clock budget (timeout)")
    for r in summary["final_summary"]:
        print(f"RESULT  : {r['game']} levels={r['levels']} actions={r['actions']} state={r['state']}")
    if summary["score"]:
        print(f"score   : {summary['score']}")

    if summary["per_game"]:
        print()
        print_table(summary["per_game"], sum(r["minutes"] for r in summary["per_game"]))
    print()
    print(f"agent   : {a['events']} events over {fmt_seconds(a['elapsed_s'])} "
          f"({a['first']} → {a['last']}), last state={a['last_state']} levels={a['last_levels']}")
    print(f"actions : {a['actions_played']} played {a['actions_by_id']}  resets={a['resets']}"
          + (f"  idle since last action: {fmt_seconds(a['seconds_since_last_action'])}"
             if "seconds_since_last_action" in a else ""))
    for line in a["levels_completed"]:
        print(f"LEVEL   : {line}")
    inv = a["investigation_seconds"]
    print(f"invest. : {a['investigations']} done"
          + (f" ({a['investigations_failed']} failed)" if a["investigations_failed"] else "")
          + (f", {fmt_seconds(sum(inv))} total, avg {fmt_seconds(sum(inv) / len(inv))}, "
             f"max {fmt_seconds(max(inv))}" if inv else ""))
    print(f"snippets: {a['snippets']} ({a['snippet_errors']} errored), "
          f"{fmt_seconds(a['snippet_seconds'])} in sandbox")
    print(f"memory  : {a['memory_updates']} updates")
    print(f"library : stored={a['primitives_stored'] or '-'}  verified={a['primitives_verified'] or '-'}")
    print(f"modules : {summary['modules']}  llm_calls={summary['llm_calls']} "
          f"reasoning={summary['reasoning_chars'] // 1000}k chars")

    if summary["submits"]:
        print()
        print("submits :")
        for k, plan in enumerate(summary["submits"], 1):
            print(f"  #{k}: {' '.join(plan) or '(empty)'}")

    if summary["sandbox_errors"]:
        print()
        print("sandbox errors (distinct, by frequency):")
        for e in summary["sandbox_errors"][: (None if args.errors else 8)]:
            print(f"  {e['count']:3}x {e['error']}")
            if args.errors:
                for line in e["code"].strip().splitlines():
                    print(f"        | {line}")

    tail = agent[-args.tail:] if args.tail else []
    if tail:
        print()
        print(f"last {len(tail)} agent events:")
        for e in tail:
            print(f"  {e['time']} {e['message']}")

    if args.memory:
        print()
        if summary.get("memory_file"):
            print("MEMORY.md (last read_memory + later updates replayed):")
            print("  " + summary["memory_file"].replace("\n", "\n  "))
        print("last memory update:")
        m = summary["last_memory"]
        if not m:
            print("  (none)")
        else:
            if m.get("old"):
                print("  old: " + m["old"].replace("\n", "\n       "))
            print("  new: " + m["content"].replace("\n", "\n       "))

    if args.reasoning:
        print()
        print("last reasoning:")
        r = summary["last_reasoning"] or "(none)"
        print("  " + r[-args.reasoning_chars:].replace("\n", "\n  "))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", default=["last_run.log"], metavar="log")
    parser.add_argument("-t", "--tail", type=int, default=12, help="agent events to show (0 for none)")
    parser.add_argument("--errors", action="store_true", help="show every distinct sandbox error with its snippet")
    parser.add_argument("--reasoning", action="store_true", help="show the last model reasoning excerpt")
    parser.add_argument("--reasoning-chars", type=int, default=2000)
    parser.add_argument("--memory", action="store_true", help="show the last MEMORY.md update")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args()
    for log in args.logs:
        if not Path(log).exists():
            sys.exit(f"no such log: {log}")
    summaries = []
    for log in args.logs:
        plain, agent, blocks = parse_log(log)
        summaries.append((log, analyze(plain, agent, blocks, parse_replays(log)), agent))
    if args.json:
        print(json.dumps([s for _, s, _ in summaries] if len(summaries) > 1 else summaries[0][1],
                         indent=2, default=str))
        return
    if len(summaries) == 1:
        print_report(summaries[0][1], summaries[0][2], args)
        return
    print_combined(summaries, args)


def print_combined(summaries, args):
    """Several logs (one game each, run in parallel): one table, then a short block per log."""
    rows = [r for _, s, _ in summaries for r in s["per_game"]]
    print_table(rows, max((r["minutes"] for r in rows), default=0), "  (minutes = longest game, they ran in parallel)")
    for log, s, agent in summaries:
        a = s["agent"]
        print()
        print(f"{log}: {', '.join(s['games']) or '?'}  {s['scorecard_url'] or ''}")
        for r in s["replays"]:
            if r["replay_url"]:
                print(f"  replay {r['replay_url']}")
        if s["crash"]:
            print(f"  CRASH: {s['crash']}")
        print(f"  {a['actions_played']} actions {a['actions_by_id']}, {a['investigations']} investigations, "
              f"{a['snippets']} snippets ({a['snippet_errors']} errored), {a['memory_updates']} memory updates, "
              f"last state={a['last_state']} levels={a['last_levels']}")
        for e in s["sandbox_errors"][:3]:
            print(f"  {e['count']:3}x {e['error']}")
        for e in (agent[-args.tail:] if args.tail else []):
            print(f"    {e['time']} {e['message']}")


if __name__ == "__main__":
    main()
