.PHONY: install data pipeline pipeline-spark train all test lint dashboard docker notebooks-smoke mlflow clean \
	generator-analysis external experiments-forecasting experiments-anomaly

install:            ## install package + dependencies
	pip install -r requirements.txt && pip install -e .

data:               ## generate synthetic FOCUS-style billing data
	ccip generate

pipeline:           ## Bronze -> Silver -> Gold (pandas engine)
	ccip pipeline --engine pandas

pipeline-spark:     ## same pipeline on local PySpark (needs Java 17+)
	ccip pipeline --engine spark

train:              ## tuning, backtest, forecasts, anomalies, budget outlook
	ccip train

all: data pipeline train

test:
	pytest

lint:
	ruff check . && ruff format --check .

dashboard:
	streamlit run dashboard/app.py

docker:
	docker build -t ccip-dashboard . && docker run --rm -p 8501:8501 -v "$(PWD)/data/processed:/app/data/processed:ro" ccip-dashboard

notebooks-smoke:    ## execute the Databricks notebooks locally with a stubbed runtime
	python scripts/run_notebooks_locally.py

generator-analysis: ## statistics/plots of the synthetic scenarios
	python experiments/analyze_generator.py

external:           ## download public FOCUS data, validate pipeline, short-horizon forecasts
	python scripts/download_external.py --full
	python experiments/profile_focus_full.py data/external/focus_data_table.csv.gz
	python experiments/external_validation.py
	python experiments/external_forecasting.py

experiments-anomaly: ## threshold selection (selection seeds) + held-out evaluation
	python experiments/run_anomaly.py --seeds selection
	python experiments/run_anomaly.py --seeds evaluation

experiments-forecasting: ## held-out forecasting comparison (~35-45 min on 2 cores)
	python experiments/run_forecasting.py --seeds evaluation

mlflow:             ## browse experiment runs
	mlflow ui --backend-store-uri sqlite:///mlflow.db

clean:
	rm -rf data/raw/*.csv data/labels data/processed/*.parquet mlflow.db .local_databricks .cache
