.PHONY: install data train train-fast test lint app notebooks screenshots demo-gif

install:
	pip install -r requirements-dev.txt

train:            ## generate data, train, evaluate, write metrics and figures
	python -m gst_fraud.pipeline

train-fast:       ## same, without the slow unseen-pattern experiment
	python -m gst_fraud.pipeline --skip-experiment

data: train

test:
	pytest -q

lint:
	ruff check src app tests scripts

app:
	streamlit run app/streamlit_app.py

notebooks:
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb 02_modeling.ipynb

screenshots:      ## needs the app running and `pip install playwright && playwright install chromium`
	python scripts/take_screenshots.py

demo-gif:         ## needs the app running
	python scripts/make_demo_gif.py
