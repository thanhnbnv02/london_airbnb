# Cloud settings (GCP_PROJECT, GCP_REGION, DOCKER_REPO_NAME) and OPENROUTER_API_KEY come from
# .env, in Make syntax: no quotes. Exported, because Make keeps what it reads there to itself.
-include .env
export OPENROUTER_API_KEY

KINDS = dummy segment_median knn ridge random_forest lightgbm xgboost catboost
FOLDS = 0 1 2 3 4

.PHONY: test format model-table tune tune-all compare amenities train ranges \
	compare-explainers run-api build-docker-local docker-run setup-cloud create-secret \
	build-docker-cloud push-docker deploy-api web-data web-figures run-web test-web build-web-local \
	docker-run-web check-web build-web-cloud push-web deploy-web

test:
	uv run pytest -q

format:
	uv run black src api tests
	uv run isort src api tests

# Build data/processed/listings_model.parquet from data/raw/listings.csv.gz.
model-table:
	uv run london-airbnb

# Tune one model on one outer fold: make tune KIND=lightgbm FOLD=0
tune:
	uv run python -m london_airbnb.tune $(KIND) $(FOLD)

# Every model and fold, one at a time (8 GB of RAM). Finished units are skipped, so it can be
# stopped and restarted. A failed unit does not stop the others. caffeinate keeps the Mac awake.
tune-all:
	@failed=0; for kind in $(KINDS); do for fold in $(FOLDS); do \
		caffeinate -i uv run python -m london_airbnb.tune $$kind $$fold || failed=1; \
	done; done; exit $$failed

# Print every model's scores and write docs/model-comparison.md.
compare:
	uv run python -m london_airbnb.compare

# Propose the 30 Form Amenities for review: make amenities KIND=lightgbm
amenities:
	uv run python -m london_airbnb.select_amenities $(KIND)

# Train the winner and score the holdout, once: make train KIND=lightgbm
train:
	uv run python -m london_airbnb.train $(KIND)

# Measure the Market Range of the saved model on dev: make ranges KIND=lightgbm
ranges:
	uv run python -m london_airbnb.calibrate $(KIND)

# Compare the LLMs that could write explanations. Costs money, and needs OPENROUTER_API_KEY in
# .env or the shell. Write the prompt on the practice set first: make compare-explainers SET=practice
SET ?= test
compare-explainers:
	uv run python -m london_airbnb.compare_explainers $(SET) $(ARGS)

# ---- API ----
IMAGE_NAME ?= london-airbnb-api
CLOUD_RUN_SERVICE ?= london-airbnb-api
GAR_IMAGE = $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/$(DOCKER_REPO_NAME)/$(IMAGE_NAME)

run-api:
	uv run uvicorn api.fast:app --reload

build-docker-local:
	docker build -t "$(IMAGE_NAME)" .

# Without OPENROUTER_API_KEY in .env or the shell, explanations use the template.
docker-run:
	docker run --rm -p 127.0.0.1:8080:8080 -e OPENROUTER_API_KEY "$(IMAGE_NAME)"

# One-time: turn on the two Google Cloud services the deploy needs, then create the image repository.
setup-cloud:
	gcloud services enable artifactregistry.googleapis.com run.googleapis.com --project $(GCP_PROJECT)
	gcloud artifacts repositories create $(DOCKER_REPO_NAME) \
		--project $(GCP_PROJECT) --repository-format=docker --location=$(GCP_REGION)

# One-time: store OPENROUTER_API_KEY (from .env or your shell) in Secret Manager and let the
# default Compute Engine service account, which runs the API, read it.
create-secret:
	gcloud services enable secretmanager.googleapis.com --project $(GCP_PROJECT)
	printf %s "$$OPENROUTER_API_KEY" | gcloud secrets create openrouter-api-key \
		--project $(GCP_PROJECT) --data-file=-
	gcloud secrets add-iam-policy-binding openrouter-api-key --project $(GCP_PROJECT) \
		--member "serviceAccount:$$(gcloud projects describe $(GCP_PROJECT) --format='value(projectNumber)')-compute@developer.gserviceaccount.com" \
		--role roles/secretmanager.secretAccessor

# Cloud Run runs amd64; the Mac is arm64.
build-docker-cloud:
	docker build --platform linux/amd64 -t $(GAR_IMAGE):prod .

push-docker:
	docker push $(GAR_IMAGE):prod

# Public: anyone with the URL can call it. Max instances bounds Google's cost, and the spending
# limit on the OpenRouter key bounds the LLM's. Run create-secret once first.
deploy-api:
	gcloud run deploy $(CLOUD_RUN_SERVICE) --image $(GAR_IMAGE):prod \
		--project $(GCP_PROJECT) --region $(GCP_REGION) --memory 1Gi --allow-unauthenticated --max-instances 2 \
		--set-secrets OPENROUTER_API_KEY=openrouter-api-key:latest

# ---- Website (web/): nginx serves it and forwards /api to the API ----
WEB_IMAGE_NAME ?= london-airbnb-web
WEB_SERVICE ?= london-airbnb-web
GAR_WEB_IMAGE = $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/$(DOCKER_REPO_NAME)/$(WEB_IMAGE_NAME)
# Where docker-run-web forwards /api: the local API (make run-api) by default, or the cloud URL.
WEB_API_URL ?= http://host.docker.internal:8000
WEB_URL ?= http://localhost:8081

# Write the form's options, limits and labels from the Python code into web/src/generated/.
web-data:
	uv run python -m london_airbnb.web_data

# Recompute the numbers of "How it works" and "Our methodology", after retraining or new cleaning.
web-figures:
	uv run python -m london_airbnb.web_figures

# On :5173, with /api forwarded to run-api on :8000.
run-web:
	cd web && npm install && npm run dev

test-web:
	cd web && npm install && npm test

build-web-local:
	docker build -t "$(WEB_IMAGE_NAME)" web/

docker-run-web:
	docker run --rm -p 127.0.0.1:8081:8080 -e API_URL=$(WEB_API_URL) "$(WEB_IMAGE_NAME)"

# Check a running website: make check-web WEB_URL=http://localhost:8081. It prices one listing for real.
check-web:
	sh web/nginx/proxy_test.sh $(WEB_URL)

build-web-cloud:
	docker build --platform linux/amd64 -t $(GAR_WEB_IMAGE):prod web/

push-web:
	docker push $(GAR_WEB_IMAGE):prod

# Deploy the API first: the website says the AI provider doesn't keep the host's details, which is
# true only of an API that asks for zero retention. This looks up the API's URL and deploys only the website.
deploy-web:
	@api_url=$$(gcloud run services describe $(CLOUD_RUN_SERVICE) --project $(GCP_PROJECT) \
		--region $(GCP_REGION) --format='value(status.url)'); \
	test -n "$$api_url" || { echo "could not read the URL of $(CLOUD_RUN_SERVICE)"; exit 1; }; \
	echo "deploying $(WEB_SERVICE), forwarding /api to $$api_url"; \
	gcloud run deploy $(WEB_SERVICE) --image $(GAR_WEB_IMAGE):prod \
		--project $(GCP_PROJECT) --region $(GCP_REGION) --allow-unauthenticated \
		--memory 256Mi --max-instances 2 --set-env-vars API_URL=$$api_url
