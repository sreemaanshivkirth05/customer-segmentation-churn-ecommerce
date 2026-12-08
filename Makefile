.PHONY: help data pipeline backtest score dashboard experiment test lint notebooks fixture all clean

help:
	@echo "make all        - pipeline + experiment + dashboard"
	@echo "make data       - convert the source workbook to CSV"
	@echo "make pipeline   - build dataset, train models, segment, write metrics and figures"
	@echo "make backtest   - rolling-origin backtest and drift monitoring"
	@echo "make score      - operational call list (SNAPSHOT=YYYY-MM-DD)"
	@echo "make experiment - power analysis for the retention RCT"
	@echo "make dashboard  - regenerate dashboard/index.html"
	@echo "make test       - run the test suite"
	@echo "make lint       - ruff"
	@echo "make fixture    - regenerate the synthetic test fixture"
	@echo "make notebooks  - execute both notebooks in place"
	@echo "make clean      - remove generated outputs (not raw data)"

all: pipeline backtest experiment dashboard

data:
	python scripts/prepare_raw_csv.py

pipeline:
	python -m src.run_pipeline
	python -m src.summary_panel

backtest:
	python -m src.backtest
	python -m src.backtest --horizon 90 --suffix _90d

SNAPSHOT ?= 2011-06-09
score:
	python -m src.score --snapshot $(SNAPSHOT) --top 500

experiment:
	python -m src.experiment

dashboard:
	python -m src.build_dashboard

test:
	pytest -q

lint:
	ruff check src tests scripts

fixture:
	python scripts/make_fixture.py

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_validation.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/02_churn_modeling.ipynb

clean:
	rm -f data/processed/*.csv reports/*.csv reports/*.json reports/figures/*.png
	find . -name __pycache__ -type d -exec rm -rf {} +
