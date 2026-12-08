PY ?= python

.PHONY: all test experiments figures

all: test experiments figures

test:
	$(PY) -m pytest -q tests

experiments:        ## about 1 minute in total
	$(PY) scripts/1_value_iteration.py
	$(PY) scripts/2_q_learning.py
	$(PY) scripts/3_reinforce.py

figures:
	$(PY) scripts/4_figures.py
