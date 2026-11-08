export PYTHONPATH := src
.PHONY: data train test serve loadtest docker
data:
	bash scripts/download_data.sh
train:
	python -m feedrec.pipeline --out results --artifacts artifacts
test:
	pytest -q
serve:
	ARTIFACTS=artifacts uvicorn feedrec.serve.app:app --host 0.0.0.0 --port 8000 --workers 2
loadtest:
	python scripts/loadtest.py --requests 2000 --concurrency 8
docker:
	docker build -t feed-recsys . && docker run -p 8000:8000 feed-recsys
