.PHONY: installer entrainer tests api mlflow docker

installer:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

entrainer:
	PYTHONPATH=src .venv/bin/python -m prix_airbnb.entrainement

tests:
	.venv/bin/python -m pytest -q

api:
	PYTHONPATH=src .venv/bin/uvicorn prix_airbnb.api:app --reload

mlflow:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

docker:
	docker build -t prix-airbnb . && docker run --rm -p 8000:8000 prix-airbnb
