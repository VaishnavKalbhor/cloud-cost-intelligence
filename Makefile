.PHONY: install data pipeline pipeline-spark train all test lint dashboard docker notebooks-smoke mlflow clean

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

mlflow:             ## browse experiment runs
	mlflow ui --backend-store-uri sqlite:///mlflow.db

clean:
	rm -rf data/raw/*.csv data/processed/*.parquet mlflow.db .local_databricks
