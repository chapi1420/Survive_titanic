.PHONY: install train test lint api notebook

install:        ## Install the package with dev tools
	pip install -e ".[dev,notebook]"

train:          ## Compare models, evaluate the best one, save it and the report
	python -m titanic.train

test:           ## Run the test suite
	pytest -q

lint:           ## Check code style
	ruff check src tests

api:            ## Start the prediction API on http://127.0.0.1:8000
	uvicorn titanic.api:app --reload

notebook:       ## Re-run the EDA notebook
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
