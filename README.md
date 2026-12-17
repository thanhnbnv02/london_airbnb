# London STR Market Estimator

What do short-term rentals like yours ask per night in London? Describe a home in three short steps and get a weekday and a weekend market rate, the range that similar listings ask, the real Airbnb prices of the nearest comparable listings, and a short explanation of how the home compares.

**Live:** https://london-airbnb-web-kfq4sq4rsq-ew.a.run.app

![A result: £151 a night on a weekday, £156 at the weekend, with the range and an explanation](assets/result.png)

It is built for someone about to list a home, so it only asks what a new host knows: location, size, type and 30 amenities. It never uses reviews, ratings or booking history. A market rate is what comparable listings ask, not a promise of what a host would earn.

## What it does

1. **Estimates a rate.** A LightGBM model prices the home for a 2-night stay booked 14 days ahead, once with a weekday check-in and once at the weekend.
2. **Gives a range.** About 8 in 10 similar listings ask within it. When there are fewer than 5 comparable listings, or the home has 6 or more bedrooms, the page shows only the range and says why.
3. **Shows comparable listings.** The nearest 8 of the same room type and a similar size, at most one per host, with their real Airbnb prices.
4. **Explains the difference.** SHAP values measured against those comparables say which details go with a higher or a lower rate. An LLM writes the sentences, and code fills in every number, so the AI never writes a figure itself.

The site also has two pages written for the public. **How it works** follows one example listing from form to result. **Our methodology** comes in two versions: a simple one, and a detailed one at `/methodology?view=nerd`.

| How it works | Our methodology |
|---|---|
| ![The 8 comparable listings drawn at their distances around the example flat](assets/how-it-works.png) | ![Map of London coloured by the median price of one-bedroom homes](assets/methodology.png) |

## How well it works

The final model was scored once, on 11,463 listings from hosts it had never seen:

| | Within ±20% of the real price | Median error |
|---|---|---|
| LightGBM, 30 form amenities | **51.4%** (95% interval 49.8 to 52.9) | 19.3% (£30.8) |
| Median price by room type, borough and bedrooms | 40.7% | |

Eight models were compared with nested cross-validation, grouped by host: 39% of listings have a near-identical twin from the same host, so a random split would overstate every score. LightGBM, XGBoost and CatBoost tied, and the tie-break set in advance (lowest median error) picked LightGBM.

Prices are noisy. Pairs of listings with the same host, place and size are within 20% of each other only 74% of the time, so no model can get close to 100%. The model also misses what it can't see: when a home really asks £500 or more a night, the typical estimate is 29% too low.

## How it is built

```mermaid
flowchart LR
    browser[Browser] --> web["Website<br/>TypeScript, Vite, nginx<br/>Cloud Run"]
    web -- "POST /predict, POST /postcode" --> api["API<br/>FastAPI, LightGBM<br/>Cloud Run"]
    api --> postcodes[postcodes.io]
    api -- "phrases, never the postcode" --> llm["OpenRouter<br/>GPT-6.1 Terra"]
```

- **Data:** 91,954 London listings from [Inside Airbnb](https://insideairbnb.com/get-the-data/), September 2026. After cleaning, 56,876 remain. Prices that hosts set to block bookings are removed by comparing each price with its comparable listings, not with one London-wide limit.
- **API** (`api/fast.py`): `POST /predict` streams two server-sent events. The rates arrive first; the explanation follows within 10 seconds. If the LLM is slow, fails or breaks a rule twice, a template written by code takes its place.
- **Website** (`web/`): plain TypeScript without a framework, served by nginx, which forwards only the three API calls the page needs.
- **Privacy:** the site sets no cookies, and the browser contacts no other site. The API stores nothing a host enters. postcodes.io gets the postcode; the LLM gets short phrases about the home, never the postcode, and requests ask for providers that keep no data.

On the live site, measured over 3 requests from a laptop, the rates arrived after 0.5–0.7 s and the explanation after 2.1–2.3 s. One request that found the API scaled to zero took 19 s, so the page wakes the API as soon as it opens.

## Repository

| Path | What it holds |
|---|---|
| `src/london_airbnb/` | Cleaning, features, comparable listings, model comparison, training, the Market Range, explanations |
| `src/london_airbnb/kinds/` | The eight models compared |
| `api/fast.py` | The API |
| `models/lightgbm/` | The served model, its card (metrics and version) and its range multipliers |
| `web/` | The website; see `web/README.md` |
| `GLOSSARY.md` | The project's terms, such as Market Rate, Comparable Listing and Price Driver |

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and Node 26. Download `listings.csv.gz` and `neighbourhoods.geojson` for London from Inside Airbnb into `data/raw/`.

```sh
make model-table   # clean the raw listings into data/processed/listings_model.parquet
make run-api       # the API on :8000
make run-web       # the website on :5173, forwarding /api to :8000
```

The API refuses to start unless the model table is the one the saved model was trained on. A newer Inside Airbnb download therefore needs the whole pipeline: `make tune-all`, `make compare`, `make amenities`, `make train`, `make ranges`, then `make web-data` and `make web-figures`. Tuning every model takes several hours, and `make train` scores the holdout, so it refuses to run while a model card exists.

Explanations need an `OPENROUTER_API_KEY` in `.env` or the shell. Without one, the API starts and uses the template.

Every Make target has a comment in the `Makefile`. To deploy to Google Cloud Run, run `make build-docker-cloud push-docker deploy-api`, then `make build-web-cloud push-web deploy-web`.

## Credits

Listing data from [Inside Airbnb](https://insideairbnb.com/), London, September 2026, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Postcode lookups by [postcodes.io](https://postcodes.io/).

This is an independent project, not affiliated with Airbnb.
