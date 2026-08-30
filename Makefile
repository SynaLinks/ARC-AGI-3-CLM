# ARC Prize 2026 — ARC-AGI-3 local dev workflow.
#
# Five commands cover the whole loop:
#   make setup        # one-time: venv + arc-agi + clone framework
#   make play-local   # fast inner loop: run agent/my_agent.py on a real game
#   make pull-sample  # fetch the official Stochastic Goose sample for reference
#   make submit       # build notebook from agent/my_agent.py + push to Kaggle
#   make status       # tail the latest Kaggle run

PYTHON          ?= python3.12
VENV            := .venv
VENV_PY         := $(VENV)/bin/python
VENV_PIP        := $(VENV)/bin/pip
# Read the project-local token at recipe time and expose it as KAGGLE_API_TOKEN
# (the only env var the modern Kaggle CLI honours for token auth).
KAGGLE          := KAGGLE_API_TOKEN=$$(cat .kaggle/access_token) $(VENV)/bin/kaggle
FRAMEWORK_REPO  := https://github.com/arcprize/ARC-AGI-3-Agents.git
FRAMEWORK_DIR   := vendor/ARC-AGI-3-Agents
COMP_SLUG       := arc-prize-2026-arc-agi-3
WHEELS_DIR      := wheels
WHEELS_DATASET  := synalinks-wheels
KAGGLE_USER     := yoansallami
GAME            ?=
STEPS           ?= 200

.PHONY: help setup play-local play-parallel pull-sample notebook submit status verify-local clean _check-kaggle wheels push-wheels wheels-vllm push-wheels-vllm

_check-kaggle:
	@if [ ! -s .kaggle/access_token ]; then \
	    echo "ERROR: .kaggle/access_token is missing or empty."; \
	    echo "       Generate a token at https://www.kaggle.com/settings (API → Create New Token)"; \
	    echo "       and save it as a one-line file at: $(PWD)/.kaggle/access_token"; \
	    exit 1; \
	fi

help:
	@awk 'BEGIN{FS=":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  %-15s %s\n",$$1,$$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Vars: PYTHON=$(PYTHON)  GAME=$(GAME)  STEPS=$(STEPS)"

setup: ## One-time install: venv, arc-agi, kaggle CLI, clone framework
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install "arc-agi>=0.9.6" "kaggle>=2.2" python-dotenv pandas pyarrow
	@if [ ! -d "$(FRAMEWORK_DIR)/.git" ]; then \
	    mkdir -p vendor && git clone --depth 1 $(FRAMEWORK_REPO) $(FRAMEWORK_DIR); \
	else \
	    git -C $(FRAMEWORK_DIR) pull --ff-only; \
	fi
	@# Slim agents/__init__.py so we don't need langgraph/langsmith/smolagents/etc.
	@# (Same trick the official Stochastic Goose sample uses on Kaggle.)
	@$(VENV_PY) scripts/slim_framework.py
	@echo ""
	@echo "Setup complete. Try:  make play-local"

play-local: ## Run agent/my_agent.py against ALL games (or GAME=ls20 for a single one)
	$(VENV_PY) scripts/play_local.py $(if $(GAME),--game $(GAME)) --max-steps $(STEPS)

GAMES           ?= ls20 tr87 vc33 ft09
play-parallel: ## One process per game in GAMES, in parallel, logs in run_<game>.log
	@for g in $(GAMES); do \
	  echo "starting $$g -> run_$$g.log"; \
	  $(VENV_PY) scripts/play_local.py --game $$g --max-steps $(STEPS) > run_$$g.log 2>&1 & \
	done; wait; echo "all games finished"; \
	$(VENV_PY) analyze.py $(foreach g,$(GAMES),run_$(g).log) -t 0

verify-local: ## Quick smoke test: 50 steps on ls20 + vc33 only
	$(VENV_PY) scripts/play_local.py --game ls20,vc33 --max-steps 50

list-games: ## Show all available games
	$(VENV_PY) scripts/play_local.py --list

pull-sample: _check-kaggle ## Download the official Stochastic Goose sample notebook for reference
	mkdir -p reference/stochastic-goose
	$(KAGGLE) kernels pull inversion/arc3-sample-submission-stochastic-goose \
	    -p reference/stochastic-goose -m
	@echo "Open reference/stochastic-goose/*.ipynb for the canonical pattern."

wheels: ## Download synalinks + full dependency closure as wheels (for offline Kaggle)
	rm -rf $(WHEELS_DIR) && mkdir -p $(WHEELS_DIR)
	$(VENV_PIP) wheel synalinks -w $(WHEELS_DIR)
	@echo '{"title": "$(WHEELS_DATASET)", "id": "$(KAGGLE_USER)/$(WHEELS_DATASET)", "licenses": [{"name": "other"}]}' \
	    > $(WHEELS_DIR)/dataset-metadata.json
	@echo "$$(ls $(WHEELS_DIR)/*.whl | wc -l) wheels in $(WHEELS_DIR)/. Now run: make push-wheels"

# vLLM must match the torch on Kaggle's image (2.10.0+cu128 as of 2026-08):
# 0.19.1 is the last release built against torch 2.10. torch/nvidia/triton
# wheels are stripped because the image already ships them.
VLLM_VERSION    := 0.19.1
VLLM_WHEELS_DIR := wheels-vllm
VLLM_DATASET    := vllm-wheels

wheels-vllm: ## Download vLLM $(VLLM_VERSION) closure (minus torch/CUDA libs) for offline Kaggle
	rm -rf $(VLLM_WHEELS_DIR) && mkdir -p $(VLLM_WHEELS_DIR)
	$(VENV_PIP) download "vllm==$(VLLM_VERSION)" -d $(VLLM_WHEELS_DIR) --only-binary=:all:
	cd $(VLLM_WHEELS_DIR) && rm -f torch-* torchvision-* torchaudio-* nvidia_* triton-*
	@echo '{"title": "$(VLLM_DATASET)", "id": "$(KAGGLE_USER)/$(VLLM_DATASET)", "licenses": [{"name": "other"}]}' \
	    > $(VLLM_WHEELS_DIR)/dataset-metadata.json
	@echo "$$(ls $(VLLM_WHEELS_DIR)/*.whl | wc -l) wheels in $(VLLM_WHEELS_DIR)/. Now run: make push-wheels-vllm"

push-wheels-vllm: _check-kaggle ## Create/update the Kaggle dataset holding the vLLM wheels
	@test -f $(VLLM_WHEELS_DIR)/dataset-metadata.json || { echo "Run 'make wheels-vllm' first."; exit 1; }
	@if $(KAGGLE) datasets status $(KAGGLE_USER)/$(VLLM_DATASET) >/dev/null 2>&1; then \
	    $(KAGGLE) datasets version -p $(VLLM_WHEELS_DIR) -m "update $$(date +%F)" --dir-mode zip; \
	else \
	    $(KAGGLE) datasets create -p $(VLLM_WHEELS_DIR) --dir-mode zip; \
	fi
	@echo "Dataset: https://www.kaggle.com/datasets/$(KAGGLE_USER)/$(VLLM_DATASET)"

push-wheels: _check-kaggle ## Create/update the Kaggle dataset holding the wheels (attach it in kernel-metadata.json)
	@test -f $(WHEELS_DIR)/dataset-metadata.json || { echo "Run 'make wheels' first."; exit 1; }
	@if $(KAGGLE) datasets status $(KAGGLE_USER)/$(WHEELS_DATASET) >/dev/null 2>&1; then \
	    $(KAGGLE) datasets version -p $(WHEELS_DIR) -m "update $$(date +%F)" --dir-mode zip; \
	else \
	    $(KAGGLE) datasets create -p $(WHEELS_DIR) --dir-mode zip; \
	fi
	@echo "Dataset: https://www.kaggle.com/datasets/$(KAGGLE_USER)/$(WHEELS_DATASET)"

notebook: ## Splice agent/my_agent.py into notebooks/submission.ipynb
	$(VENV_PY) scripts/build_notebook.py

submit: notebook _check-kaggle ## Build notebook and push to Kaggle (one-line submission)
	@grep -q REPLACE_WITH_YOUR_USERNAME notebooks/kernel-metadata.json && { \
	    echo "ERROR: edit notebooks/kernel-metadata.json and replace REPLACE_WITH_YOUR_USERNAME"; \
	    exit 1; } || true
	$(KAGGLE) kernels push -p notebooks/
	@echo ""
	@echo "Pushed. Track it with:  make status"

status: _check-kaggle ## Show the status of your most recent Kaggle kernel run
	@KERNEL_ID=$$(python3 -c "import json; print(json.load(open('notebooks/kernel-metadata.json'))['id'])"); \
	$(KAGGLE) kernels status $$KERNEL_ID

clean: ## Remove generated artefacts (venv, downloaded games, vendored repos)
	rm -rf $(VENV) vendor environment_files recordings notebooks/submission.ipynb \
	       reference logs.log __pycache__ .pytest_cache
