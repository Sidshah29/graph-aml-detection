.PHONY: install test lint smoke benchmark app ibm

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev,app,tune]"

test:
	pytest -p no:warnings

lint:
	ruff check src tests

smoke:
	amlgraph benchmark -c configs/smoke.yaml

benchmark:
	amlgraph benchmark -c configs/default.yaml

app:
	streamlit run app/streamlit_app.py -- --run artifacts/sim-20k

ibm:
	amlgraph download-ibm --dest data/raw
	amlgraph benchmark -c configs/ibm_hi_small.yaml
