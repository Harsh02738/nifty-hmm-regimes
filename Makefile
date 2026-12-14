PY=.venv/bin/python

setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

data:
	PYTHONPATH=src $(PY) -m regimes.data

run:            # trading application (rounds 1-2)
	PYTHONPATH=src $(PY) -m regimes.run
	PYTHONPATH=src $(PY) -m regimes.experiment2

forecast:       # volatility-forecast study (round 3)
	PYTHONPATH=src $(PY) -m regimes.experiment3

note:
	$(PY) report/build_note.py
