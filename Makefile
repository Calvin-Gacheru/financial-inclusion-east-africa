.PHONY: data train insights install test lint all clean serve docker gate repro mlflow-ui monitor

install:
	pip install -e ".[dev,mlops]"

data:
	python -m finclusion.data

train:
	python -m finclusion.train

insights:
	python -m finclusion.insights

all: data train insights

serve:
	uvicorn finclusion.api:app --reload --port 8000

docker:
	docker build -t financial-inclusion-east-africa .
	docker run --rm -p 8000:8000 financial-inclusion-east-africa

gate:
	python -m finclusion.quality_gate

repro:
	dvc repro

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

monitor:
	python -m finclusion.monitoring

test:
	pytest -q

lint:
	ruff check src tests

clean:
	rm -rf data models logs mlruns mlflow.db reports/*.json reports/*.png reports/*.html .pytest_cache
