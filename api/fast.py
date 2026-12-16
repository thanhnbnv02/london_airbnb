"""The Market Rate API.

Run: ``uv run uvicorn api.fast:app --reload`` (``make run-api``).
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError

from london_airbnb.geocoding import (
    GeocodingUnavailableError,
    OutsideLondonError,
    UnknownPostcodeError,
)
from london_airbnb.predict import (
    ListingInput,
    ListingRates,
    load_served_model,
    predict,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before taking requests, so an image with bad files fails to start."""
    app.state.served = load_served_model()
    with httpx.Client() as client:
        app.state.client = client
        yield


app = FastAPI(title="London Airbnb Market Rate", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


@app.post("/predict")
def predict_rates(listing: ListingInput, request: Request) -> ListingRates:
    """Return what comparable London listings ask per night, on weekdays and at weekends.

    A postcode that is unknown or outside London is a 422, in the same shape as
    any other invalid field. If the postcode lookup is down, it is a 503.
    """
    try:
        return predict(listing, request.app.state.served, request.app.state.client)
    except (UnknownPostcodeError, OutsideLondonError) as error:
        raise RequestValidationError(
            [
                {
                    "type": "postcode",
                    "loc": ("body", "postcode"),
                    "msg": str(error),
                    "input": listing.postcode,
                }
            ]
        ) from error
    except GeocodingUnavailableError as error:
        raise HTTPException(503, str(error)) from error
