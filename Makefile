.PHONY: install test health backfill-bulk backfill-live coverage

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
