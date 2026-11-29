# MP098 — common commands. Run `make help` to list them.
.DEFAULT_GOAL := help
PY ?= python
COMPOSE ?= docker compose -f deploy/docker-compose.yml

.PHONY: help install data pipeline repro test lint format artifacts smoke images compose-config clean

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## install the Python dependencies
	$(PY) -m pip install -r requirements.txt ruff

data:  ## pull the DVC-tracked raw CSVs
	dvc pull

pipeline:  ## run every DVC stage in dvc.yaml
	dvc repro

repro: pipeline  ## alias for `make pipeline`

test:  ## run the test suite with coverage
	$(PY) -m pytest -q --cov=app --cov-report=term-missing --cov-fail-under=75

lint:  ## ruff on the Python packages
	$(PY) -m ruff check src app tests deploy scripts

format:  ## ruff format
	$(PY) -m ruff format src app tests deploy scripts

artifacts:  ## check the model bundle and submission artefacts
	$(PY) scripts/ci/check_artifacts.py

smoke:  ## start the API image and smoke-test it (needs `make images`)
	docker run -d --rm --name mp098-api -p 8000:8000 mp098-api:1.0
	bash scripts/ci/smoke.sh http://127.0.0.1:8000 || (docker logs mp098-api; docker stop mp098-api; exit 1)
	docker stop mp098-api

images:  ## build both container images
	docker build -t mp098-api:1.0 .
	docker build -t mp098-web:1.0 web

compose-config:  ## validate the compose file
	GRAFANA_PASSWORD=ci $(COMPOSE) config -q

clean:  ## remove local caches
	rm -rf .pytest_cache .ruff_cache .coverage **/__pycache__
