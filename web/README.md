# Website

London STR Market Estimator: the form a host fills in and their market rate, How it works, and Our
methodology (Simple, or Nerd at `/methodology?view=nerd`).
Plain TypeScript built with Vite and served by nginx, without a UI framework. The decisions behind
it are in `docs/05-frontend-plan.md`.

## Run and test

```sh
make run-api    # the API on :8000
make run-web    # this website on :5173, with /api forwarded to :8000
make test-web   # vitest, against real API replies in src/__fixtures__/
make web-data   # after changing the form, the amenities or their wording in Python
make web-figures   # after retraining the model or changing the cleaning
```

The tests and their fixtures stay out of git, like `tests/` at the repo root. An image built from a
checkout without them is built untested.

## Deploy

Deploy the API before the website: the privacy text says AI providers don't keep the host's details,
which is true only of an API that asks for zero retention (D64).

```sh
make build-docker-cloud push-docker deploy-api
make build-web-cloud push-web deploy-web
make check-web WEB_URL=https://...   # the URL deploy-web prints
```

nginx forwards only `POST /api/predict`, `POST /api/postcode` and `GET /api/health`. Every other API path is a 404.
