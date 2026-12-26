.PHONY: install test health backfill-bulk backfill-live coverage clean-data train predict serve bot pipeline

install:
	pip install -r requirements.txt

test:
	PYTHONPATH=src python -m pytest -q

health:
	PYTHONPATH=src python -m mandi.health

backfill-bulk:
	PYTHONPATH=src python -m mandi.backfill --source history_bulk --start 2023-01-01

backfill-live:
	PYTHONPATH=src python -m mandi.backfill --source datagov_variety

coverage:
	PYTHONPATH=src python -m mandi.coverage

clean-data:
	PYTHONPATH=src python -m mandi.clean

train:
	PYTHONPATH=src python -m mandi.train

predict:
	PYTHONPATH=src python -m mandi.predict

serve:
	PYTHONPATH=src uvicorn mandi.api:create_app --factory --port 8000

bot:
	PYTHONPATH=src python -m mandi.bot

pipeline:
	PYTHONPATH=src python -m mandi.pipeline
