"""Splice the current `agent/my_agent.py` into `notebooks/submission.ipynb`.

The notebook follows the exact pattern used by Kaggle's official sample
("ARC3 Sample Submission - Stochastic Goose"):

  Cell 1: install the `arc-agi` wheel from the offline competition dataset.
  Cell 2: write `my_agent.py` to /kaggle/working/ — its body is THIS file.
  Cell 3: if running inside the Kaggle competition rerun, wait for the
          gateway sidecar, copy the framework into /kaggle/working/, register
          MyAgent, and run `python main.py --agent myagent`.
  Cell 4: otherwise (during commit / save-and-run-all), write a dummy
          submission.parquet so Kaggle accepts the commit.

You don't normally need to call this directly — `make submit` runs it for you.
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

# ─────────────────────────────────────────────────────────────────────────────
# CHANGE THIS ONE LINE TO PICK YOUR KAGGLE ACCELERATOR
# Options:
#   "cpu"      — no GPU. Good for the random starter or any non-ML agent.
#   "t4"       — Nvidia T4 ×2 (default; matches Kaggle's sample submission).
#   "p100"     — Nvidia P100 (single big-memory GPU).
#   "rtx6000"  — Nvidia RTX 6000 (g4-standard-48). ARC-AGI-3 exclusive,
#                burns GPU quota faster — use only when you're confident.
# ─────────────────────────────────────────────────────────────────────────────
ACCELERATOR = "rtx6000"

# Internal mapping; don't edit unless Kaggle adds new options.
_ACCELERATORS = {
    "cpu":     {"name": "none",            "gpu": False},
    "t4":      {"name": "nvidiaTeslaT4",   "gpu": True},
    "p100":    {"name": "nvidiaTeslaP100", "gpu": True},
    "rtx6000": {"name": "nvidiaRtx6000",   "gpu": True},
}

ROOT = Path(__file__).resolve().parents[1]
AGENT_SRC = ROOT / "agent" / "my_agent.py"
NOTEBOOK_PATH = ROOT / "notebooks" / "submission.ipynb"
METADATA_PATH = ROOT / "notebooks" / "kernel-metadata.json"


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {"trusted": True},
        "outputs": [],
        "execution_count": None,
        "source": source,
    }


def markdown_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def build() -> dict:
    if not AGENT_SRC.exists():
        raise SystemExit(f"Could not find {AGENT_SRC}")
    agent_body = AGENT_SRC.read_text()

    install_cell = code_cell(
        # Kaggle notebooks run offline: every package must come from an
        # attached input. arc-agi ships with the competition; synalinks and
        # vLLM (+ dependency closures) come from our own datasets (make wheels
        # / make wheels-vllm, then make push-wheels*; attached via
        # dataset_sources in kernel-metadata.json). Kaggle mounts datasets at
        # /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug>
        # depending on the notebook's input mix, so find wheel dirs by glob.
        "import glob, os\n"
        "links = sorted({os.path.dirname(w) for w in glob.glob('/kaggle/input/**/*.whl', recursive=True)})\n"
        "print('wheel dirs:', links)\n"
        "!pip install --no-index {' '.join('--find-links ' + l for l in links)} \\\n"
        "    arc-agi python-dotenv synalinks vllm==0.19.1"
    )

    # We write the agent to /tmp/ (not /kaggle/working/) so it does NOT appear
    # as a notebook output. Otherwise the "Submit to Competition" UI would
    # offer it as a candidate submission file alongside submission.parquet,
    # and an unlucky default selection rejects the submission.
    write_agent_cell = code_cell(
        "%%writefile /tmp/my_agent.py\n" + agent_body
    )

    # Launch vLLM in the background and point the agent at it. Runs in the
    # competition rerun and in interactive sessions; skipped on plain commit
    # ("Save & Run All") so the commit doesn't burn 10 min of GPU quota loading
    # weights it never uses.
    serve_cell = code_cell(
        dedent(
            """\
            import glob, os, subprocess, time, urllib.request

            RUN_TYPE = os.getenv('KAGGLE_KERNEL_RUN_TYPE', '')
            WANT_VLLM = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or RUN_TYPE == 'Interactive'

            # Kaggle mounts attached models under /kaggle/input/models/<owner>/<model>/...
            cfgs = sorted(glob.glob('/kaggle/input/models/**/config.json', recursive=True))
            MODEL_DIR = os.path.dirname(cfgs[0]) if cfgs else None
            SERVED_NAME = 'Qwen/Qwen3.8-27B'
            os.environ['HOSTED_VLLM_MODEL'] = 'hosted_vllm/' + SERVED_NAME
            os.environ['HOSTED_VLLM_API_BASE'] = 'http://localhost:8000/v1'
            os.environ['HOSTED_VLLM_API_KEY'] = 'local'

            if WANT_VLLM and MODEL_DIR:
                print('Serving', MODEL_DIR)
                # Flags follow the official recipe (recipes.vllm.ai/Qwen/Qwen3.8-27B):
                # FP8 checkpoint + fp8 KV cache, the model's native MTP draft head
                # for speculative decoding, qwen3 reasoning parser (mandatory: the
                # chat template opens every turn with <think>), qwen3_coder tool
                # parser. Single-stream agent => small max-num-seqs, prefix caching
                # so the long system prompt + frame history is not re-prefilled.
                cmd = ['python', '-m', 'vllm.entrypoints.openai.api_server',
                    '--model', MODEL_DIR,
                    '--served-model-name', SERVED_NAME,
                    '--port', '8000',
                    '--tensor-parallel-size', '1',
                    '--kv-cache-dtype', 'fp8',
                    '--gpu-memory-utilization', '0.90',
                    '--max-model-len', '65536',
                    '--max-num-seqs', '8',
                    '--enable-prefix-caching',
                    '--reasoning-parser', 'qwen3',
                    '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder',
                    '--speculative-config', '{"method": "mtp", "num_speculative_tokens": 3}',
                    '--limit-mm-per-prompt', '{"image": 0, "video": 0}',
                ]
                log = open('/kaggle/working/vllm.log', 'w')
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                t0 = time.time()
                while time.time() - t0 < 1200:
                    if proc.poll() is not None:
                        print(open('/kaggle/working/vllm.log').read()[-4000:])
                        raise SystemExit('vLLM exited with code %s' % proc.returncode)
                    try:
                        urllib.request.urlopen('http://localhost:8000/health', timeout=2)
                        print('vLLM ready in %.0fs' % (time.time() - t0)); break
                    except Exception:
                        time.sleep(5)
                else:
                    raise SystemExit('vLLM did not become ready in 20 min; see /kaggle/working/vllm.log')
            elif WANT_VLLM:
                print('No model attached under /kaggle/input/models — add the Qwen model as an Input.')
            else:
                print('Commit mode: skipping vLLM launch.')
            """
        )
    )

    run_cell_source = dedent(
        """\
        import os

        if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
            # Wait for the gateway sidecar to be ready.
            !curl --fail --retry 999 --retry-all-errors --retry-delay 5 \\
                  --retry-max-time 600 http://gateway:8001/api/games

            # Copy the framework into a writable location.
            !cp -r /kaggle/input/competitions/arc-prize-2026-arc-agi-3/ARC-AGI-3-Agents \\
                   /kaggle/working/ARC-AGI-3-Agents

            # Drop our agent in as a framework template.
            !cp /tmp/my_agent.py \\
                /kaggle/working/ARC-AGI-3-Agents/agents/templates/my_agent.py

            # Register MyAgent in the framework's agent registry. We rewrite
            # __init__.py because the upstream version eagerly imports
            # templates with deps we don't ship (langgraph, smolagents, etc.).
            with open('/kaggle/working/ARC-AGI-3-Agents/agents/__init__.py', 'w') as f:
                f.write(\"\"\"from typing import Type
        from dotenv import load_dotenv
        from .agent import Agent, Playback
        from .swarm import Swarm
        from .templates.random_agent import Random
        from .templates.my_agent import MyAgent

        load_dotenv()

        AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
            'random': Random,
            'myagent': MyAgent,
        }
        \"\"\")

            # Point the framework at the gateway sidecar.
            with open('/kaggle/working/ARC-AGI-3-Agents/.env', 'w') as f:
                f.write(\"\"\"SCHEME=http
        HOST=gateway
        PORT=8001
        ARC_API_KEY=test-key-123
        ARC_BASE_URL=http://gateway:8001/
        OPERATION_MODE=online
        ENVIRONMENTS_DIR=
        RECORDINGS_DIR=/kaggle/working/server_recording
        \"\"\")

            # Run it. The gateway records every action and emits submission.parquet.
            !cd /kaggle/working/ARC-AGI-3-Agents && \\
                MPLBACKEND=agg \\
                python main.py --agent myagent
        """
    )
    run_cell = code_cell(run_cell_source)

    dummy_submission_cell = code_cell(
        dedent(
            """\
            import os
            if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
                # Save-and-run-all (commit) mode: emit a dummy submission so the
                # commit succeeds. The real submission.parquet is produced by the
                # gateway during competition rerun.
                import pandas as pd
                submission = pd.DataFrame(
                    data=[['1_0', '1', True, 1]],
                    columns=['row_id', 'game_id', 'end_of_game', 'score'])
                submission.to_parquet('/kaggle/working/submission.parquet', index=False)
                submission.head()
            """
        )
    )

    if ACCELERATOR not in _ACCELERATORS:
        raise SystemExit(
            f"Unknown ACCELERATOR={ACCELERATOR!r}. Pick one of: "
            f"{sorted(_ACCELERATORS)}"
        )
    accel = _ACCELERATORS[ACCELERATOR]

    notebook = {
        "metadata": {
            "kernelspec": {
                "language": "python",
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "mimetype": "text/x-python",
                "file_extension": ".py",
                "pygments_lexer": "ipython3",
            },
            "kaggle": {
                "accelerator": accel["name"],
                "isInternetEnabled": False,
                "isGpuEnabled": accel["gpu"],
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat_minor": 4,
        "nbformat": 4,
        "cells": [
            markdown_cell(
                "# ARC Prize 2026 — ARC-AGI-3 Submission\n\n"
                "Built from `agent/my_agent.py` via `scripts/build_notebook.py`. "
                "Do not edit cells directly — edit the source file and re-run "
                "`make submit`."
            ),
            install_cell,
            write_agent_cell,
            serve_cell,
            run_cell,
            dummy_submission_cell,
        ],
    }
    return notebook


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(build(), indent=1))
    print(f"[build_notebook] Wrote {NOTEBOOK_PATH.relative_to(ROOT)}  "
          f"(accelerator: {ACCELERATOR})")

    # Keep notebooks/kernel-metadata.json in sync so the user never has to
    # edit it just to flip CPU ↔ GPU.
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text())
        wanted = _ACCELERATORS[ACCELERATOR]["gpu"]
        if meta.get("enable_gpu") != wanted:
            meta["enable_gpu"] = wanted
            METADATA_PATH.write_text(json.dumps(meta, indent=2) + "\n")
            print(f"[build_notebook] Synced enable_gpu={wanted} in "
                  f"{METADATA_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
