.PHONY: help data pipeline test notebooks clean

help:
	@echo "make data       - convert the source workbook to CSV"
	@echo "make pipeline   - build dataset, train models, write metrics and figures"
	@echo "make test       - run the test suite"
	@echo "make notebooks  - execute both notebooks in place"
	@echo "make clean      - remove generated outputs (not raw data)"

data:
	python scripts/prepare_raw_csv.py

pipeline:
	python -m src.run_pipeline

test:
	pytest -q

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_validation.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/02_churn_modeling.ipynb

clean:
	rm -f data/processed/*.csv reports/*.csv reports/metrics.json reports/figures/*.png
	find . -name __pycache__ -type d -exec rm -rf {} +
