.PHONY: paper figures manuscript clean setup figures-only

VENV_DIR ?= .venv
PYTHON ?= python3.9
UV ?= uv
FORCE_SETUP ?= 0
UV_PIP_FLAGS ?= --index-strategy unsafe-best-match

paper: setup figures manuscript

figures: setup
	./scripts/run_manuscript_pipeline.sh

figures-only: setup
	FIGURES_ONLY=1 ./scripts/run_manuscript_pipeline.sh

manuscript:
	./scripts/build_manuscript.sh

clean:
	rm -rf manuscript/build

setup:
	@set -e; \
	if [ -x "$(VENV_DIR)/bin/python" ] && [ "$(FORCE_SETUP)" = "0" ]; then \
		echo "[info] Using existing venv at $(VENV_DIR)"; \
	else \
		command -v "$(UV)" >/dev/null 2>&1 || { \
			echo "[error] uv not found; install uv or set FORCE_SETUP=0 and create a venv manually."; \
			exit 1; \
		}; \
		"$(UV)" venv "$(VENV_DIR)" --python "$(PYTHON)"; \
		"$(UV)" pip install -r requirements.txt --python "$(VENV_DIR)/bin/python" $(UV_PIP_FLAGS); \
	fi
