.PHONY: help install check test smoke demo download validation simulation bootstrap export figures paper build

PYTHON ?= python
OUT ?= artifacts/P_Validation
RESULTS ?= $(OUT)/validation
SIMULATION ?=
MANUSCRIPT ?= ../manuscript
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export CUDA_VISIBLE_DEVICES =

help:
	@echo "Targets: install check test smoke demo download validation simulation bootstrap export figures paper build"
	@echo "OUT=$(OUT); RESULTS=$(RESULTS); SIMULATION=$(SIMULATION); MANUSCRIPT=$(MANUSCRIPT)"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .

check:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m pytest -q

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) -m src simulate --config configs/simulation_smoke.yaml --mode measured --output "$(OUT)/smoke"

demo:
	$(PYTHON) -m src demo --output "$(OUT)/demo"

download:
	$(PYTHON) -m src download --config configs/public.yaml

validation:
	$(PYTHON) -m src run --config configs/public.yaml --data data/canonical --output "$(OUT)/validation"

simulation:
	$(PYTHON) -m src simulate --config configs/simulation.yaml --mode full --output "$(OUT)/simulation"

bootstrap:
	$(PYTHON) -m src bootstrap --config configs/public.yaml --data data/canonical --output "$(OUT)/bootstrap"

all: smoke download validation simulation bootstrap

export:
	$(PYTHON) scripts/export_results.py --results "$(RESULTS)" $(if $(SIMULATION),--simulation "$(SIMULATION)",) --output "$(OUT)/publication"

figures:
	$(PYTHON) -m src figures --results "$(RESULTS)" --output "$(OUT)/figures"

paper:
	$(MAKE) -C "$(MANUSCRIPT)" pdf

build:
	$(PYTHON) -m build --no-isolation
