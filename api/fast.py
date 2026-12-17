"""The Market Rate API.

Run: ``uv run uvicorn api.fast:app --reload`` (``make run-api``).
"""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.sse import EventSourceResponse, ServerSentEvent
from openai import AsyncOpenAI

from london_airbnb.explanation import OPENROUTER_BASE, explain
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

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before taking requests, so an image with bad files fails to start."""
    app.state.served = load_served_model()
    app.state.llm = _make_llm_client()
    with httpx.Client() as client:
        app.state.client = client
        yield


def _make_llm_client() -> AsyncOpenAI | None:
    """Return an OpenRouter client, or None without a key: the rates work without an LLM."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        logger.warning("OPENROUTER_API_KEY is not set: explanations use the template")
        return None
    # explain() retries within its own time limit.
    return AsyncOpenAI(base_url=OPENROUTER_BASE, api_key=api_key, max_retries=0)


app = FastAPI(title="London Airbnb Market Rate", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


def price_listing(listing: ListingInput, request: Request) -> ListingRates:
    """Price the listing before the response starts, so a failure still gets its own status.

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


@app.post("/predict", response_class=EventSourceResponse)
async def predict_rates(
    rates: Annotated[ListingRates, Depends(price_listing)], request: Request
) -> AsyncIterator[ServerSentEvent]:
    """Stream what comparable London listings ask per night, then why.

    Two server-sent events. ``rates`` comes at once, with the weekday and weekend
    rates, the price drivers and the comparable listings. ``explanation`` follows
    within about 10 seconds: ``text``, and ``source`` ("llm" or "template").
    """
    yield ServerSentEvent(event="rates", data=rates)
    yield ServerSentEvent(
        event="explanation", data=await explain(rates, request.app.state.llm)
    )
