PYTHON ?= python3
export PYTHONPATH := $(CURDIR)

.PHONY: test demo eval ablate

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) -m ple_harness.demo

eval:
	MODEL_BACKEND=scripted $(PYTHON) -m ple_harness.eval_runner --critic both --backend scripted --out runs/eval

ablate:
	MODEL_BACKEND=scripted $(PYTHON) -m ple_harness.eval_runner --ablate-checkers --backend scripted --out runs/ablation
