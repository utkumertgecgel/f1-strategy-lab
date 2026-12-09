.PHONY: help install run test lint format data figures clean

help:
	@echo "install  - create a venv and install dependencies"
	@echo "run      - launch the Streamlit app"
	@echo "test     - run the offline test suite"
	@echo "lint     - check style with ruff"
	@echo "format   - auto-format with ruff"
	@echo "data     - cache the demo races from OpenF1"
	@echo "figures  - regenerate the README figures"
	@echo "clean    - remove caches and build artefacts"

install:
	python -m pip install -r requirements.txt

run:
	streamlit run app.py

test:
	pytest -q

lint:
	ruff check src scripts tests app.py

format:
	ruff format src scripts tests app.py
	ruff check --fix src scripts tests app.py

data:
	python -m scripts.prepare_data

figures:
	python -m scripts.make_figures

clean:
	rm -rf .pytest_cache .ruff_cache .test_cache .pytest_tmp data/processed
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
